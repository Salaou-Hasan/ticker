import base64
import random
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


def test_sft_mix_v8_config_shares_and_budget_helpers():
    assert config.SFT_RECIPE == "sft_mix_v8"
    assert config.ULTRACHAT_TOKEN_BUDGET == 45_000_000
    names = tuple(name for name, _share, _limit in config.TARGETED_SFT_SOURCES)
    assert set(names) == set(targeted.CATEGORIES)
    assert len(names) == len(targeted.CATEGORIES)
    targeted_share = sum(share for _n, share, _l in config.TARGETED_SFT_SOURCES)
    assert abs(targeted_share - 0.77) < 1e-9
    total_share = targeted_share + config.SFT_BROAD_CHAT_SHARE
    assert abs(total_share - 1.0) < 1e-9
    assert config.SFT_BROAD_CHAT_SHARE == 0.23
    assert config.TARGETED_SFT_MAX_REPEAT == 8
    assert 0.0 < config.SFT_FAMILY_HOLDOUT_FRACTION < 0.2
    shares = {name: share for name, share, _limit in config.TARGETED_SFT_SOURCES}
    # V22b restores V21-level verified-skill budgets instead of crowding them
    # with RC/summary/compositional growth.
    assert shares["coding_programming"] >= 0.10
    assert shares["scientific_reasoning"] >= 0.06
    assert shares["instruction_following"] >= 0.12
    assert shares["general_knowledge"] >= 0.04
    assert shares["multi_turn_memory"] >= 0.04
    assert shares["uncertainty_hallucination"] >= 0.05
    assert shares["compositional"] <= 0.04
    assert shares["reading_comprehension"] <= 0.06
    assert shares["summarization"] <= 0.08

    budget = data_prep._targeted_budget(
        40_000_000, config.TARGETED_SFT_SOURCES, config.SFT_BROAD_CHAT_SHARE
    )
    assert abs(budget - 40_000_000 * 0.77 / 0.23) < 1e-3
    assert data_prep._targeted_repeat_count(1_000_000, 4_000_000, 8) == 4
    assert data_prep._targeted_repeat_count(100_000, 4_000_000, 8) == 8
    assert data_prep._targeted_repeat_count(10_000_000, 1_000_000, 8) == 1
    assert data_prep._targeted_repeat_count(0, 1_000_000, 8) == 0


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
    held = data_prep._select_family_holdout("future_redundant_pool", families, seed=1337)
    assert held
    assert held.issubset(set(families))
    assert len(held) <= 2
    again = data_prep._select_family_holdout("future_redundant_pool", families, seed=1337)
    assert held == again
    # Summarization passage variants are redundant and contribute one OOD family.
    summary_held = data_prep._select_family_holdout("summarization", ["a", "b", "c", "d"], seed=7)
    assert len(summary_held) == 1
    # Zero fraction disables family holdout entirely.
    assert data_prep._select_family_holdout("tiny", ["a", "b"], seed=7, fraction=0.0) == set()
    # A dominant family is never selected by the high-cardinality fallback.
    counts = {"giant": 5000}
    counts.update({f"medium_{i:02d}": 1000 for i in range(12)})
    held = data_prep._select_family_holdout("future_high_card_skill", counts, seed=11)
    assert len(held) == 1
    assert "giant" not in held
    assert sum(counts[f] for f in held) <= 1500


def test_family_holdout_protects_core_skills_and_limits_removals():
    # Coding families are distinct skills. Catalog functions are explicitly
    # protected, and the whole coding category uses prompt-key validation only.
    coding_counts = {f"code_catalog_fn{i}": 100 for i in range(20)}
    coding_counts.update({f"code_generic_{i:02d}": 1000 for i in range(15)})
    coding_counts["code_rare"] = 10
    protected = data_prep._protected_family_names("coding_programming", coding_counts)
    assert protected == {f"code_catalog_fn{i}" for i in range(20)}
    assert data_prep._select_family_holdout(
        "coding_programming", coding_counts, seed=1337, protected_families=protected
    ) == set()

    # Every coarse category whose families are distinct skills uses prompt-key
    # validation only; V22's removal of 3/5 logic families must not recur.
    logic_counts = {
        "logic_syllogism": 900,
        "logic_sequence": 900,
        "logic_day": 900,
        "logic_odd": 1200,
        "logic_ordering": 1100,
    }
    assert data_prep._select_family_holdout("logical_reasoning", logic_counts, seed=1337) == set()
    math_counts = {
        "math_discount": 76,
        "math_percent": 126,
        "math_division": 198,
        "math_addition": 9000,
    }
    math_counts.update({f"math_concept_{i:02d}": 3000 for i in range(12)})
    assert data_prep._select_family_holdout("mathematics", math_counts, seed=1337) == set()
    instruction_counts = {f"if_constraint_{i:02d}": 5000 for i in range(18)}
    assert data_prep._select_family_holdout("instruction_following", instruction_counts, seed=1337) == set()
    rc_counts = {f"rc_skill_{i}": 2000 for i in range(10)}
    assert data_prep._select_family_holdout("reading_comprehension", rc_counts, seed=1337) == set()
    memory_counts = {f"mem_skill_{i}": 1000 for i in range(5)}
    assert data_prep._select_family_holdout("multi_turn_memory", memory_counts, seed=1337) == set()
    uncertainty_counts = {f"unc_skill_{i}": 1000 for i in range(7)}
    assert data_prep._select_family_holdout("uncertainty_hallucination", uncertainty_counts, seed=1337) == set()
    comp_counts = {f"comp_skill_{i}": 1000 for i in range(9)}
    assert data_prep._select_family_holdout("compositional", comp_counts, seed=1337) == set()

    # GK/science families are individual facts/concepts; keep them all in
    # training and rely on prompt-key validation. The generic spread-pool
    # fallback is still covered by the future-category test above.
    gk_counts = {f"gk_fact_{i:02d}": 100 for i in range(30)}
    assert data_prep._select_family_holdout("general_knowledge", gk_counts, seed=1337) == set()
    science_counts = {f"science_fact_{i:02d}": 360 for i in range(46)}
    assert data_prep._select_family_holdout("scientific_reasoning", science_counts, seed=1337) == set()


def test_code_verifier_exposes_safe_builtins_in_imported_module():
    assert isinstance(targeted.__builtins__, dict)
    code = (
        "def summarize(values):\n"
        "    unique = sorted(set(int(v) for v in values))\n"
        "    return len(unique), sum(unique), round(max(unique) / min(unique), 2)\n"
    )
    assert targeted._run_code_tests(
        code, "summarize", [(([3, 1, 2, 2],), (3, 6, 3.0))]
    )
    assert not targeted._run_code_tests(
        "import os\ndef f():\n    return 1", "f", [((), 1)]
    )
    assert not targeted._run_code_tests(
        "def f():\n    return open('x')", "f", [((), 1)]
    )


def test_code_fixed_catalog_accepts_every_catalog_entry():
    rng = random.Random(1337)
    accepted = set()
    for _ in range(1000):
        out = targeted._code_fixed_catalog(rng)
        assert out is not None
        accepted.add(out[2]["function_name"])
    assert len(accepted) == 20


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
