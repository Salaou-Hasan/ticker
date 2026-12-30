import base64
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import config
import data_prep
import run_benchmark
import targeted_sft as targeted
from chat_inference import build_prompt_text
from conversations import SYSTEM_PROMPT, apply_system_prompt, encode_conversation
from tokenizer import ConversationalTokenizer
from verify_targeted_sft import verify_example


def test_sft_mix_v7_config_shares_and_budget_helpers():
    assert config.SFT_RECIPE == "sft_mix_v7"
    assert config.ULTRACHAT_TOKEN_BUDGET == 45_000_000
    names = tuple(name for name, _share, _limit in config.TARGETED_SFT_SOURCES)
    assert set(names) == set(targeted.CATEGORIES)
    assert len(names) == len(targeted.CATEGORIES)
    targeted_share = sum(share for _n, share, _l in config.TARGETED_SFT_SOURCES)
    assert abs(targeted_share - 0.77) < 1e-9
    total_share = targeted_share + config.SFT_BROAD_CHAT_SHARE
    assert abs(total_share - 1.0) < 1e-9
    assert config.SFT_BROAD_CHAT_SHARE == 0.23
    assert config.TARGETED_SFT_MAX_REPEAT == 6
    assert 0.0 < config.SFT_FAMILY_HOLDOUT_FRACTION < 0.2

    budget = data_prep._targeted_budget(
        40_000_000, config.TARGETED_SFT_SOURCES, config.SFT_BROAD_CHAT_SHARE
    )
    assert abs(budget - 40_000_000 * 0.77 / 0.23) < 1e-3
    assert data_prep._targeted_repeat_count(1_000_000, 4_000_000, 6) == 4
    assert data_prep._targeted_repeat_count(100_000, 4_000_000, 6) == 6
    assert data_prep._targeted_repeat_count(10_000_000, 1_000_000, 6) == 1
    assert data_prep._targeted_repeat_count(0, 1_000_000, 6) == 0


def test_targeted_generators_are_deterministic_and_verify():
    for category in targeted.CATEGORIES:
        items = list(targeted.iter_targeted(category, 12, seed=targeted.DEFAULT_SEED, with_meta=True))
        assert items, category
        for conv, meta in items:
            assert verify_example(category, conv, meta), (category, conv)
        first = targeted.generate_examples(category, 5, seed=targeted.DEFAULT_SEED)
        second = targeted.generate_examples(category, 5, seed=targeted.DEFAULT_SEED)
        assert first == second
        assert first == [conv for conv, _meta in items[:5]]


def test_targeted_decontamination_exact_and_five_gram():
    refs = targeted.build_benchmark_references(str(ROOT / "benchmarks" / "benchmark.jsonl"))
    assert refs["items"]
    exact = [
        {"role": "user", "content": "What is the largest planet in our solar system?"},
        {"role": "assistant", "content": "Jupiter is the largest planet."},
    ]
    assert targeted.contamination_reason(exact, refs) == "exact_prompt_match"
    wrapped = [
        {"role": "user", "content": "In a quiz, why does ice float on liquid water?"},
        {"role": "assistant", "content": "Ice is less dense than liquid water."},
    ]
    assert targeted.contamination_reason(wrapped, refs) == "prompt_5gram_overlap"
    clean = [
        {"role": "user", "content": "Describe a calm animal resting near a quiet pond."},
        {"role": "assistant", "content": "A calm animal rests near the water."},
    ]
    assert targeted.contamination_reason(clean, refs) is None


def test_targeted_generated_sources_filter_clean():
    refs = targeted.build_benchmark_references(str(ROOT / "benchmarks" / "benchmark.jsonl"))
    for category in ("uncertainty_hallucination", "multi_turn_memory", "scientific_reasoning", "mathematics"):
        clean = list(targeted.filter_contaminated(
            targeted.iter_targeted(category, 200, seed=targeted.DEFAULT_SEED, with_meta=True), refs
        ))
        assert clean, category
        assert all(targeted.contamination_reason(conv, refs) is None for conv, _meta in clean)


def test_system_prompt_shared_idempotent_and_masked():
    msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]
    once = apply_system_prompt(msgs)
    assert once[0]["content"] == SYSTEM_PROMPT + "\n\nHi"
    assert once[1]["content"] == "Hello!"
    assert once[2]["content"] == "How are you?"
    assert apply_system_prompt(once) == once
    assert apply_system_prompt([]) == []

    runtime_prompt = build_prompt_text(msgs, "", True)
    assert runtime_prompt.count(SYSTEM_PROMPT) == 1
    assert build_prompt_text(once, "", True).count(SYSTEM_PROMPT) == 1

    bench_item = {"id": "x", "question": "Hello?"}
    bench_msgs = run_benchmark.build_messages(bench_item)
    assert bench_msgs == [{"role": "user", "content": SYSTEM_PROMPT + "\n\nHello?"}]
    assert run_benchmark.SYSTEM_PROMPT == SYSTEM_PROMPT

    tok = ConversationalTokenizer()
    plain = encode_conversation(msgs, tok, "assistant_only")
    prompted = encode_conversation(once, tok, "assistant_only")
    assert len(prompted["input_ids"]) > len(plain["input_ids"])
    assert sum(prompted["loss_mask"]) == sum(plain["loss_mask"])
    assert SYSTEM_PROMPT in tok.decode(prompted["input_ids"])


def test_notebook_embeds_benchmark_and_targeted_module():
    import make_kaggle_notebook as gen

    nb = gen.build_notebook()
    sources = ["".join(cell["source"]) for cell in nb["cells"]]
    assert any(s.startswith("%%writefile /kaggle/working/targeted_sft.py") for s in sources)
    bench_cell = next(s for s in sources if '/kaggle/working/benchmarks/benchmark.jsonl' in s)
    match = re.search(r'_BENCH_B85 = "([^"]+)"', bench_cell)
    assert match
    decoded = zlib.decompress(base64.b85decode(match.group(1)))
    assert decoded == (ROOT / "benchmarks" / "benchmark.jsonl").read_bytes()


def test_every_targeted_example_has_coarse_family_metadata():
    for category in targeted.CATEGORIES:
        items = list(targeted.iter_targeted(category, 25, seed=1337, with_meta=True))
        assert items, category
        families = [meta.get("family") for _conv, meta in items]
        assert all(isinstance(f, str) and f for f in families), category
        # Families should be coarse labels, not one unique hash per instance.
        assert len(set(families)) <= len(items), category


def test_family_holdout_selects_whole_deterministic_families():
    families = [f"family_{i:02d}" for i in range(40)]
    held = data_prep._select_family_holdout("mathematics", families, seed=1337)
    assert held
    assert held.issubset(set(families))
    again = data_prep._select_family_holdout("mathematics", families, seed=1337)
    assert held == again
    # Four or more families always contribute at least one OOD family.
    assert data_prep._select_family_holdout("summarization", ["a", "b", "c", "d"], seed=7)
    # Zero fraction disables family holdout entirely.
    assert data_prep._select_family_holdout("tiny", ["a", "b"], seed=7, fraction=0.0) == set()
    # A giant combinatorial family must not consume most of a category.
    counts = {"giant": 900, "small_a": 25, "small_b": 25, "small_c": 25, "small_d": 25}
    held = data_prep._select_family_holdout("uncertainty_hallucination", counts, seed=11)
    assert held
    assert "giant" not in held
    assert sum(counts[f] for f in held) <= 200


def test_compositional_examples_verify_and_span_skills():
    items = list(targeted.iter_targeted("compositional", 80, seed=1337, with_meta=True))
    assert len(items) >= 40
    subtypes = {meta.get("subtype") for _conv, meta in items}
    assert {"math_format_exact", "logic_constraint", "code_constraint", "summary_constraint"} <= subtypes
    for conv, meta in items:
        assert verify_example("compositional", conv, meta), conv[0]["content"]


def test_summary_examples_include_verified_key_facts():
    items = list(targeted.iter_targeted("summarization", 80, seed=1337, with_meta=True))
    assert items
    for conv, meta in items:
        assert meta.get("key_facts")
        assert verify_example("summarization", conv, meta)
        summary = conv[-1]["content"]
        assert targeted.summary_key_facts_present(summary, meta["key_facts"])
