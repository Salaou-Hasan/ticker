"""Kaggle data preparation: streaming prose and SFT token caches.

Filtering, deduplication, conversation cleaning and cache-pair planning live
here so the notebook cell only calls :func:`prepare_caches` and tests can
exercise the filters without a GPU or the datasets package.
"""
import hashlib
import json
import os
import time

import config as cfg
import targeted_sft
from conversations import END_CONVERSATION, SYSTEM_PROMPT, apply_system_prompt, encode_conversations_batch
from data_cache import open_cache_writer


def _digest_bytes(data):
    if isinstance(data, str):
        data = data.encode("utf-8", "ignore")
    return hashlib.blake2b(data, digest_size=8).digest()

def _is_val_key(key, seed=cfg.SEED, val_fraction=cfg.VAL_FRACTION):
    kb = key if isinstance(key, bytes) else key.encode("utf-8", "ignore")
    h = hashlib.blake2b(kb, digest_size=8, key=int(seed).to_bytes(8, "little")).digest()
    return (int.from_bytes(h, "little") % 10000) < int(round(val_fraction * 10000))


def _family_rank_hash(category, family, seed):
    return int.from_bytes(
        hashlib.blake2b(
            f"family-rank:{category}:{family}:{seed}".encode("utf-8"), digest_size=8
        ).digest(),
        "little",
    )


def _protected_family_names(category, family_counts):
    """Explicit family names that must never be held out.

    Curated coding catalog functions are one family per skill; holding any of
    them out removes that entire skill from SFT (V22 lost 11/20 to the verifier
    bug and another 4 to family holdout). The broader category-level policy in
    :data:`WHOLE_FAMILY_PROTECTED_CATEGORIES` also keeps all coding families in
    training; this explicit set makes the catalog guarantee visible at the call
    site and in tests.
    """
    if category == "coding_programming":
        return {str(f) for f in family_counts if str(f).startswith("code_catalog_")}
    return set()


# Coarse categories where each family is a distinct skill/question type.
# Removing a whole family removes that capability from SFT, so these categories
# rely on prompt-key validation instead. Whole-family OOD validation is retained
# only where families are redundant variants of the same underlying skill.
WHOLE_FAMILY_PROTECTED_CATEGORIES = frozenset({
    # Each coding family/catalog function is a distinct skill. V22 showed that
    # removing a few of them can erase benchmark-critical capabilities.
    "coding_programming",
    # Instruction constraint families are distinct output contracts.
    "instruction_following",
    # Math families are distinct concepts even when their names look related.
    "mathematics",
    "logical_reasoning",
    "reading_comprehension",
    "multi_turn_memory",
    "uncertainty_hallucination",
    "compositional",
    # GK/science families are individual facts/concepts, not redundant copies
    # of one skill; holding a family removes that knowledge from training.
    "general_knowledge",
    "scientific_reasoning",
})

# Summarization families are passage/source variants of the same summary skill.
# Holding out one variant gives unseen-family validation without removing the
# skill itself.
REDUNDANT_PASSAGE_CATEGORIES = frozenset({"summarization"})


def _select_family_holdout(
    category,
    family_counts,
    seed=cfg.SEED,
    fraction=None,
    max_family_fraction=0.22,
    max_total_fraction=0.15,
    protected_families=None,
    min_family_fraction=0.04,
    min_families_for_holdout=12,
):
    """Choose redundant generator families for validation, never rare skills.

    ``family_counts`` maps family name to unique example count. The policy is
    deliberately conservative after V22:

    * Explicitly protected families (curated coding catalog skills) stay in
      training.
    * Coarse categories whose families are distinct skills or individual
      facts/concepts (coding, instruction, math, logic, RC, memory, uncertainty,
      compositional, GK, science) use prompt-key validation only.
    * Redundant passage-variant categories (summarization) hold out one family.
    * The high-cardinality/spread fallbacks are reserved for future/unclassified
      categories and never select a rare or dominant family.
    """
    fraction = cfg.SFT_FAMILY_HOLDOUT_FRACTION if fraction is None else fraction
    if isinstance(family_counts, dict):
        counts = {str(f): int(n) for f, n in family_counts.items() if f and int(n) > 0}
    else:
        counts = {str(f): 1 for f in family_counts if f}
    total = sum(counts.values())
    if total <= 0 or fraction <= 0:
        return set()

    protected = {str(f) for f in (protected_families or ())}
    available = {f: n for f, n in counts.items() if f not in protected}
    if not available:
        return set()

    if category in WHOLE_FAMILY_PROTECTED_CATEGORIES:
        return set()

    ordered = sorted(
        available,
        key=lambda f: (_family_rank_hash(category, f, seed), f),
    )

    if category in REDUNDANT_PASSAGE_CATEGORIES:
        # Passage variants are redundant; one whole family is a useful OOD set.
        return {ordered[0]}

    # General-knowledge and science families are per-fact/per-concept pools
    # (many small families, max share under 8%); holding out up to two keeps
    # the rest of the bank while still providing unseen-family validation.
    spread_pool = (
        len(available) >= 20
        and max(available.values()) / total <= 0.08
    )
    if spread_pool:
        held = set()
        held_size = 0
        for family in ordered:
            if len(held) >= 2:
                break
            if held and held_size / total >= fraction:
                break
            size = counts[family]
            if size / total > max_total_fraction:
                continue
            if (held_size + size) / total > max_total_fraction:
                continue
            held.add(family)
            held_size += size
        return held

    # Low-cardinality coarse categories not explicitly classified above are
    # treated as distinct skills rather than redundant templates.
    if len(counts) < min_families_for_holdout:
        return set()

    eligible = {}
    for family, size in available.items():
        share = size / total
        # Rare families can be a single small skill; dominant families are too
        # central to remove. Keep both in training and use prompt-key val.
        if share < min_family_fraction or share > max_total_fraction:
            continue
        if share > max_family_fraction:
            continue
        eligible[family] = size
    if not eligible:
        return set()

    family = min(
        eligible,
        key=lambda f: (_family_rank_hash(category, f, seed), f),
    )
    return {family}


def _open_pair(tok, train_dir, val_dir, loss_mode, cache_cfg, prefix, domain, write_masks):
    kw = dict(config=cache_cfg, domain=domain, shard_size=cfg.CACHE_SHARD_TOKENS, write_masks=write_masks)
    # Check whether both sides already match the current fingerprint.
    probe_t = open_cache_writer(train_dir, tok, loss_mode, f"{prefix}_train_v3", reuse=True, **kw)
    probe_v = open_cache_writer(val_dir, tok, loss_mode, f"{prefix}_val_v3", reuse=True, **kw)
    if probe_t.reused and probe_v.reused:
        return probe_t, probe_v, True
    del probe_t, probe_v
    for d in (train_dir, val_dir):
        if os.path.exists(d) and not os.access(d, os.W_OK):
            raise RuntimeError(
                f"Prebuilt cache at {d} does not match the current tokenizer/recipe "
                "fingerprint and is read-only. Rebuild the cache dataset from the current code."
            )
    # Partial/old caches: rebuild both sides cleanly so train/val stay disjoint.
    tw = open_cache_writer(train_dir, tok, loss_mode, f"{prefix}_train_v3", reuse=False, **kw)
    vw = open_cache_writer(val_dir, tok, loss_mode, f"{prefix}_val_v3", reuse=False, **kw)
    return tw, vw, False

def _pretrain_ok(txt):
    if len(txt) < cfg.PRETRAIN_MIN_CHARS or len(txt) > 60000:
        return False
    if "\ufffd" in txt:
        return False
    sample = txt[:6000].lower()
    words = sample.split()
    if len(words) >= 50 and len(set(words)) / len(words) < 0.30:
        return False
    nonempty = [ln for ln in txt.splitlines() if ln.strip()]
    if nonempty and (len(txt) / len(nonempty)) < 20:
        return False
    return True

def prepare_pretrain_cont_cache(tok, train_dir, val_dir, seed=cfg.SEED, val_fraction=cfg.VAL_FRACTION):
    from datasets import load_dataset
    skip_docs = int(cfg.PRETRAIN_CONT_SKIP_DOCS)
    cache_cfg = {
        "recipe": "fineweb_edu_stream_v4_cont",
        "max_tokens": cfg.PRETRAIN_CONT_DATA_TOKENS,
        "skip_docs": skip_docs,
        "min_chars": cfg.PRETRAIN_MIN_CHARS,
        "min_score": cfg.PRETRAIN_MIN_SCORE,
        "val_fraction": val_fraction,
        "seed": seed,
    }
    tw, vw, reused = _open_pair(tok, train_dir, val_dir, "all_tokens", cache_cfg, "pretrain_cont", "prose", False)
    if reused:
        print(f"reusing cached continuation prose shards: {len(tw.dataset)/1e6:.1f}M train + {len(vw.dataset)/1e6:.1f}M val tokens", flush=True)
        return
    boundary_id = tok.special_tokens[END_CONVERSATION]
    target = int(cfg.PRETRAIN_CONT_DATA_TOKENS)
    stats = {"docs_skipped": skip_docs, "docs_seen": 0, "docs_kept": 0, "docs_filtered": 0, "duplicates": 0,
             "train_tokens": 0, "val_tokens": 0, "source": "fineweb-edu"}
    seen_hashes = set()

    def add_batch(texts):
        encs = tok.encode_ordinary_batch(texts)
        added = 0
        for txt, ids in zip(texts, encs):
            if not ids:
                continue
            full = ids + [boundary_id]
            dh = _digest_bytes(txt)
            if _is_val_key(dh, seed, val_fraction):
                vw.add(full)
                stats["val_tokens"] += len(full)
            else:
                tw.add(full)
                stats["train_tokens"] += len(full)
            added += 1
        stats["docs_kept"] += added

    t0 = time.time()
    last_report = 0
    raw_seen = 0
    try:
        fineweb_revision = os.environ.get("FINEWEB_REVISION") or None
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True, revision=fineweb_revision)
        batch = []
        for r in ds:
            raw_seen += 1
            if raw_seen <= skip_docs:
                continue
            stats["docs_seen"] += 1
            txt = (r.get("text") or "").strip()
            if not txt:
                stats["docs_filtered"] += 1
                continue
            score = r.get("int_score", None)
            if score is None:
                sc = r.get("score", None)
                score = float(sc) if sc is not None else float(cfg.PRETRAIN_MIN_SCORE)
            else:
                score = float(score)
            if score < cfg.PRETRAIN_MIN_SCORE:
                stats["docs_filtered"] += 1
                continue
            if not _pretrain_ok(txt):
                stats["docs_filtered"] += 1
                continue
            dh = _digest_bytes(txt)
            if dh in seen_hashes:
                stats["duplicates"] += 1
                continue
            seen_hashes.add(dh)
            batch.append(txt)
            if len(batch) >= 128:
                add_batch(batch)
                batch = []
                tot = stats["train_tokens"] + stats["val_tokens"]
                if stats["docs_seen"] - last_report >= 25000:
                    last_report = stats["docs_seen"]
                    print(f"continuation pretrain {tot/1e6:.1f}M/{target/1e6:.0f}M tokens | kept {stats['docs_kept']} | "
                          f"filtered {stats['docs_filtered']} | raw {raw_seen} | {time.time()-t0:.0f}s", flush=True)
                if tot >= target:
                    break
        if batch and (stats["train_tokens"] + stats["val_tokens"]) < target:
            add_batch(batch)
    except Exception as e:
        if os.environ.get("ALLOW_PRETRAIN_FALLBACK", "1").strip() != "1":
            raise RuntimeError(
                "FineWeb-Edu pretrain source failed. Set ALLOW_PRETRAIN_FALLBACK=1 to permit "
                "the legacy WikiText fallback explicitly."
            ) from e
        print("WARNING: fineweb-edu failed, falling back to wikitext-103:", e, flush=True)
        stats["source"] = "wikitext-103"
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        batch = []
        for r in ds:
            stats["docs_seen"] += 1
            line = (r.get("text") or "").strip()
            if len(line) < 50:
                stats["docs_filtered"] += 1
                continue
            batch.append(line)
            if len(batch) >= 16:
                doc = "\n".join(batch)
                batch = []
                if len(doc) < cfg.PRETRAIN_MIN_CHARS:
                    stats["docs_filtered"] += 1
                    continue
                dh = _digest_bytes(doc)
                if dh in seen_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_hashes.add(dh)
                add_batch([doc])
                tot = stats["train_tokens"] + stats["val_tokens"]
                if tot >= target:
                    break
        if batch and (stats["train_tokens"] + stats["val_tokens"]) < target:
            add_batch(["\n".join(batch)])

    train_ds = tw.finalize()
    val_ds = vw.finalize()
    stats["docs_seen_total"] = raw_seen
    stats["train_tokens_final"] = len(train_ds)
    stats["val_tokens_final"] = len(val_ds)
    print("continuation prose cache built:", {k: v for k, v in stats.items()}, flush=True)

def _norm_text(s):
    return " ".join((s or "").strip().lower().split())

def _bad_text(s, min_chars=1, max_chars=8000):
    s = (s or "").strip()
    if len(s) < min_chars or len(s) > max_chars:
        return True
    if "\ufffd" in s:
        return True
    words = s.lower().split()
    if len(words) >= 12:
        if len(set(words)) / max(1, len(words)) < 0.18:
            return True
    return False

def _clean_conversation(msgs, min_assistant_chars=8):
    cleaned = []
    for m in msgs:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            return None
        cleaned.append((role, content))
    if len(cleaned) < 2:
        return None
    if cleaned[0][0] != "user" or cleaned[-1][0] != "assistant":
        return None
    for a, b in zip(cleaned, cleaned[1:]):
        if a[0] == b[0]:
            return None
    for role, content in cleaned:
        lim = 6000 if role == "assistant" else 3000
        minc = min_assistant_chars if role == "assistant" else 1
        if _bad_text(content, min_chars=minc, max_chars=lim):
            return None
    return [{"role": r, "content": c} for r, c in cleaned]

CURATED_SFT = [
    [{"role":"user","content":"Hello!"},{"role":"assistant","content":"Hello! How can I help you today?"}],
    [{"role":"user","content":"Hi!"},{"role":"assistant","content":"Hi! What can I do for you?"}],
    [{"role":"user","content":"Hey there."},{"role":"assistant","content":"Hey! How can I help?"}],
    [{"role":"user","content":"Good morning."},{"role":"assistant","content":"Good morning! How can I help you today?"}],
    [{"role":"user","content":"Good afternoon."},{"role":"assistant","content":"Good afternoon! What can I help you with?"}],
    [{"role":"user","content":"Good evening."},{"role":"assistant","content":"Good evening! How can I help you?"}],
    [{"role":"user","content":"How are you?"},{"role":"assistant","content":"I'm doing well, thanks for asking. How can I help you?"}],
    [{"role":"user","content":"What's up?"},{"role":"assistant","content":"Not much. I'm here and ready to help. What do you need?"}],
    [{"role":"user","content":"Nice to meet you."},{"role":"assistant","content":"Nice to meet you too! How can I help?"}],
    [{"role":"user","content":"Who are you?"},{"role":"assistant","content":"I'm Ticker, a small AI assistant. I can answer questions, explain ideas, and help with simple tasks."}],
    [{"role":"user","content":"What is your name?"},{"role":"assistant","content":"My name is Ticker. I'm an AI assistant here to help you."}],
    [{"role":"user","content":"What can you do?"},{"role":"assistant","content":"I can answer questions, explain concepts, summarize text, follow simple instructions, and help you think through problems."}],
    [{"role":"user","content":"Can you help me?"},{"role":"assistant","content":"Yes. Tell me what you need help with."}],
    [{"role":"user","content":"Thanks!"},{"role":"assistant","content":"You're welcome!"}],
    [{"role":"user","content":"Thank you."},{"role":"assistant","content":"You're welcome. If you need anything else, I'm here to help."}],
    [{"role":"user","content":"Bye!"},{"role":"assistant","content":"Goodbye!"}],
    [{"role":"user","content":"Goodbye."},{"role":"assistant","content":"Goodbye! Have a great day."}],
    [{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"The capital of France is Paris."}],
    [{"role":"user","content":"What is the capital of Japan?"},{"role":"assistant","content":"The capital of Japan is Tokyo."}],
    [{"role":"user","content":"What is the capital of Italy?"},{"role":"assistant","content":"The capital of Italy is Rome."}],
    [{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"2 + 2 = 4."}],
    [{"role":"user","content":"What is 7 times 6?"},{"role":"assistant","content":"7 times 6 is 42."}],
    [{"role":"user","content":"What is 15 - 8?"},{"role":"assistant","content":"15 - 8 = 7."}],
    [{"role":"user","content":"Answer with one word: what color is the sky on a clear day?"},{"role":"assistant","content":"Blue."}],
    [{"role":"user","content":"Reply with only the number: 7 * 6"},{"role":"assistant","content":"42"}],
    [{"role":"user","content":"Reply with only the word yes or no: is 9 greater than 4?"},{"role":"assistant","content":"yes"}],
    [{"role":"user","content":"Write the word hello three times, separated by commas."},{"role":"assistant","content":"hello, hello, hello"}],
    [{"role":"user","content":"Return a valid JSON object with keys name and type. name is Ticker and type is assistant."},{"role":"assistant","content":"{\"name\":\"Ticker\",\"type\":\"assistant\"}"}],
    [{"role":"user","content":"List three primary colors."},{"role":"assistant","content":"Red, blue, and yellow."}],
    [{"role":"user","content":"Name three planets in our solar system."},{"role":"assistant","content":"Earth, Mars, and Jupiter."}],
    [{"role":"user","content":"What is the boiling point of water in Celsius at sea level?"},{"role":"assistant","content":"Water boils at 100 degrees Celsius at sea level."}],
    [{"role":"user","content":"What does CPU stand for?"},{"role":"assistant","content":"CPU stands for Central Processing Unit."}],
    [{"role":"user","content":"What is the largest ocean on Earth?"},{"role":"assistant","content":"The Pacific Ocean is the largest ocean on Earth."}],
    [{"role":"user","content":"What is the chemical formula for water?"},{"role":"assistant","content":"The chemical formula for water is H2O."}],
    [{"role":"user","content":"How many days are in a week?"},{"role":"assistant","content":"There are 7 days in a week."}],
    [{"role":"user","content":"How many minutes are in an hour?"},{"role":"assistant","content":"There are 60 minutes in an hour."}],
    [{"role":"user","content":"What is the opposite of hot?"},{"role":"assistant","content":"The opposite of hot is cold."}],
    [{"role":"user","content":"What is the opposite of fast?"},{"role":"assistant","content":"The opposite of fast is slow."}],
    [{"role":"user","content":"My name is Alex."},{"role":"assistant","content":"Nice to meet you, Alex."},{"role":"user","content":"What is my name?"},{"role":"assistant","content":"Your name is Alex."}],
    [{"role":"user","content":"I have 3 apples."},{"role":"assistant","content":"Got it. You have 3 apples."},{"role":"user","content":"I buy 2 more. How many do I have now?"},{"role":"assistant","content":"You now have 5 apples."}],
    [{"role":"user","content":"Remember the number 42."},{"role":"assistant","content":"Okay, I'll remember that the number is 42."},{"role":"user","content":"What number did I ask you to remember?"},{"role":"assistant","content":"42."}],
    [{"role":"user","content":"I live in Paris."},{"role":"assistant","content":"That's nice. Paris is a beautiful city."},{"role":"user","content":"Where do I live?"},{"role":"assistant","content":"You live in Paris."}],
    [{"role":"user","content":"Please answer in one sentence: why is sleep important?"},{"role":"assistant","content":"Sleep is important because it helps your brain and body recover, supports memory, and keeps you healthy."}],
    [{"role":"user","content":"Give me three tips for studying. Use a numbered list."},{"role":"assistant","content":"1. Set a clear goal for each study session.\n2. Take short breaks to stay focused.\n3. Test yourself instead of only rereading notes."}],
    [{"role":"user","content":"Explain what photosynthesis is in two sentences."},{"role":"assistant","content":"Photosynthesis is how plants use sunlight to turn carbon dioxide and water into food and oxygen. It happens in the leaves, using a green pigment called chlorophyll."}],
    [{"role":"user","content":"Summarize: The cat sat on the mat."},{"role":"assistant","content":"A cat sat on a mat."}],
    [{"role":"user","content":"Translate 'hello' to French."},{"role":"assistant","content":"'Hello' in French is 'bonjour'."}],
    [{"role":"user","content":"Translate 'thank you' to Spanish."},{"role":"assistant","content":"'Thank you' in Spanish is 'gracias'."}],
    [{"role":"user","content":"Is the Earth round?"},{"role":"assistant","content":"Yes, the Earth is round."}],
    [{"role":"user","content":"Can fish fly?"},{"role":"assistant","content":"No, fish live in water and cannot fly."}],
    [{"role":"user","content":"Repeat this exact phrase: the quick brown fox."},{"role":"assistant","content":"the quick brown fox"}],
    [{"role":"user","content":"Write a short poem about the sea."},{"role":"assistant","content":"The sea moves soft beneath the sky,\nwith silver waves that drift and sigh."}],
    [{"role":"user","content":"Tell me a short joke."},{"role":"assistant","content":"Why did the math book look sad? Because it had too many problems."}],
]

def _load_benchmark_references():
    candidates = [
        os.environ.get("TICKER_BENCHMARK_PATH", ""),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "benchmark.jsonl"),
        os.path.join("benchmarks", "benchmark.jsonl"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return targeted_sft.build_benchmark_references(path)
    return None


def _targeted_budget(broad_tokens, targeted_sources, broad_share):
    """Total targeted tokens needed so broad chat keeps its configured share."""
    targeted_shares = sum(float(share) for _, share, _ in targeted_sources)
    return broad_tokens * (targeted_shares / max(1e-9, float(broad_share)))


def _targeted_repeat_count(unique_tokens, target_tokens, max_repeat):
    """Repeat factor to reach a source's token target, clamped to [1, max_repeat]."""
    if unique_tokens <= 0 or target_tokens <= 0:
        return 0
    reps = int(round(target_tokens / unique_tokens))
    return max(1, min(int(max_repeat), reps))


def prepare_sft_cache(tok, train_dir, val_dir, seed=cfg.SEED, val_fraction=cfg.VAL_FRACTION):
    cache_cfg = {
        "recipe": cfg.SFT_RECIPE,
        "val_fraction": val_fraction,
        "seed": seed,
        "max_conv_tokens": cfg.SFT_MAX_CONV_TOKENS,
        "curated_repeats": cfg.SFT_CURATED_REPEATS,
        "ultrachat_max_convs": cfg.ULTRACHAT_EXAMPLES,
        "ultrachat_token_budget": cfg.ULTRACHAT_TOKEN_BUDGET,
        "targeted_sources": [list(x) for x in cfg.TARGETED_SFT_SOURCES],
        "targeted_max_repeat": cfg.TARGETED_SFT_MAX_REPEAT,
        "broad_chat_share": cfg.SFT_BROAD_CHAT_SHARE,
        "family_holdout_fraction": cfg.SFT_FAMILY_HOLDOUT_FRACTION,
        "family_holdout_policy": "v5-skill-protected-summary-only",
        "system_prompt": SYSTEM_PROMPT,
        "benchmark_hygiene": True,
    }
    tw, vw, reused = _open_pair(tok, train_dir, val_dir, "assistant_only", cache_cfg, "sft", "chat", True)
    if reused:
        print(f"reusing cached SFT shards: {len(tw.dataset)/1e6:.1f}M train + {len(vw.dataset)/1e6:.1f}M val tokens", flush=True)
        return

    bench_refs = _load_benchmark_references()
    if bench_refs is None:
        raise RuntimeError(
            "benchmark references not found; set TICKER_BENCHMARK_PATH or keep "
            "benchmarks/benchmark.jsonl next to data_prep.py so SFT data is decontaminated"
        )
    seen_conv = set()
    seen_single_prompt = set()
    curated_prompts = set()
    stats = {"sources": {}, "train_tokens": 0, "val_tokens": 0, "dropped_long": 0,
             "duplicates": 0, "benchmark_filtered": 0, "family_holdout": {}}

    def _conv_key(conv):
        return "\n".join(f"{m['role']}:{_norm_text(m['content'])}" for m in conv)

    def _flush_source_buffer(buffer, source):
        if not buffer:
            return 0, 0
        to_encode = []
        keys = []
        vkeys = []
        for conv in buffer:
            if bench_refs is not None and targeted_sft.contamination_reason(conv, bench_refs):
                stats["benchmark_filtered"] += 1
                continue
            key = _conv_key(conv)
            if key in seen_conv:
                stats["duplicates"] += 1
                continue
            pkey = _norm_text(conv[0]["content"])
            if len(conv) == 2:
                if pkey in seen_single_prompt:
                    stats["duplicates"] += 1
                    continue
                seen_single_prompt.add(pkey)
            seen_conv.add(key)
            to_encode.append(conv)
            keys.append(key)
            vkeys.append(pkey)
        if not to_encode:
            return 0, 0
        enc = list(encode_conversations_batch(
            [apply_system_prompt(c) for c in to_encode], tok, "assistant_only", batch_size=128
        ))
        added = 0
        added_toks = 0
        src = stats["sources"].setdefault(source, {"convs": 0, "tokens": 0})
        for key, vkey, (ids, mask) in zip(keys, vkeys, enc):
            L = len(ids)
            if L < 16 or L > cfg.SFT_MAX_CONV_TOKENS:
                stats["dropped_long"] += 1
                continue
            # Split by first user prompt so no evaluation prompt is seen in train.
            is_val = _is_val_key("prompt:" + vkey, seed, val_fraction) and (vkey not in curated_prompts)
            if is_val:
                vw.add(ids, mask)
                stats["val_tokens"] += L
            else:
                tw.add(ids, mask)
                stats["train_tokens"] += L
            src["convs"] += 1
            src["tokens"] += L
            added += 1
            added_toks += L
        return added, added_toks

    t0 = time.time()
    # Hand-curated high-signal chat examples (greetings, identity, format, memory)
    # are repeated moderately and kept train-only (never leak into val).
    cleaned_curated = [c for c in (_clean_conversation(x, 2) for x in CURATED_SFT) if c]
    if bench_refs is not None:
        before_curated = len(cleaned_curated)
        cleaned_curated = [c for c in cleaned_curated if not targeted_sft.contamination_reason(c, bench_refs)]
        stats["benchmark_filtered"] += before_curated - len(cleaned_curated)
    enc_curated = list(encode_conversations_batch(
        [apply_system_prompt(c) for c in cleaned_curated], tok, "assistant_only", batch_size=128
    ))
    repeats = int(cfg.SFT_CURATED_REPEATS)
    cur_src = stats["sources"].setdefault("curated", {"convs": 0, "tokens": 0})
    cur_added = 0
    for conv, (ids, mask) in zip(cleaned_curated, enc_curated):
        L = len(ids)
        if L < 8 or L > cfg.SFT_MAX_CONV_TOKENS:
            continue
        key = _conv_key(conv)
        seen_conv.add(key)
        pkey = _norm_text(conv[0]["content"])
        curated_prompts.add(pkey)
        if len(conv) == 2:
            seen_single_prompt.add(pkey)
        for _ in range(repeats):
            tw.add(ids, mask)
        stats["train_tokens"] += L * repeats
        cur_src["convs"] += repeats
        cur_src["tokens"] += L * repeats
        cur_added += 1
    print(f"curated {cur_added} convs x{repeats} added ({time.time()-t0:.1f}s)", flush=True)

    # --- OASST1: best tree paths + high-quality direct prompter->assistant pairs ---
    try:
        from datasets import load_dataset
        ds = load_dataset("OpenAssistant/oasst1", split="train")
        by_id = {r["message_id"]: r for r in ds}
        children = {}
        for r in ds:
            p = r.get("parent_id")
            if p:
                children.setdefault(p, []).append(r["message_id"])
        roots = [r["message_id"] for r in ds if not r.get("parent_id") and r.get("role") == "prompter" and r.get("lang") == "en"]

        def rank_key(msg_id):
            m = by_id[msg_id]
            rank = m.get("rank")
            return (-(rank is not None), rank if rank is not None else 10**9)

        buf = []
        def add_candidate(msgs):
            cleaned = _clean_conversation(msgs, 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "oasst1")
                    buf.clear()

        def walk(msg_id, path_msgs):
            m = by_id[msg_id]
            role = "user" if m.get("role") == "prompter" else "assistant" if m.get("role") == "assistant" else None
            text = (m.get("text") or "").strip()
            if role is None or not text or m.get("lang") != "en":
                return
            if len(path_msgs) >= 6:
                if len(path_msgs) >= 2 and path_msgs[0][0] == "user" and path_msgs[-1][0] == "assistant":
                    add_candidate([{"role": r, "content": t} for r, t in path_msgs])
                return
            if path_msgs and path_msgs[-1][0] == role:
                return
            new_path = path_msgs + [(role, text)]
            kids = sorted([k for k in children.get(msg_id, []) if by_id.get(k)], key=rank_key)
            if not kids:
                if len(new_path) >= 2 and new_path[0][0] == "user" and new_path[-1][0] == "assistant":
                    add_candidate([{"role": r, "content": t} for r, t in new_path])
                return
            for kid in kids[:2]:
                walk(kid, new_path)

        for root in roots:
            walk(root, [])
        for r in ds:
            if r.get("role") != "assistant" or r.get("lang") != "en":
                continue
            pid = r.get("parent_id")
            parent = by_id.get(pid) if pid else None
            if parent and parent.get("role") == "prompter" and parent.get("lang") == "en":
                add_candidate([
                    {"role": "user", "content": (parent.get("text") or "").strip()},
                    {"role": "assistant", "content": (r.get("text") or "").strip()},
                ])
        # flush leftover oasst1 buffer (add_candidate may have flushed some already)
        if buf:
            _flush_source_buffer(buf, "oasst1")
            buf.clear()
    except Exception as e:
        print("oasst1 skipped:", e, flush=True)

    # --- Alpaca (instruction/input/output) ---
    try:
        from datasets import load_dataset
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        buf = []
        for r in ds:
            instr = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not instr or not out:
                continue
            p = instr + (f"\n{inp}" if inp else "")
            cleaned = _clean_conversation([
                {"role": "user", "content": p},
                {"role": "assistant", "content": out},
            ], 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "alpaca")
                    buf.clear()
        if buf:
            _flush_source_buffer(buf, "alpaca")
            buf.clear()
    except Exception as e:
        print("alpaca skipped:", e, flush=True)

    # --- Dolly 15k (human-written) ---
    try:
        from datasets import load_dataset
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        buf = []
        for r in ds:
            instr = (r.get("instruction") or "").strip()
            ctx = (r.get("context") or "").strip()
            out = (r.get("response") or "").strip()
            if not instr or not out:
                continue
            p = instr + (f"\n\nContext:\n{ctx}" if ctx else "")
            cleaned = _clean_conversation([
                {"role": "user", "content": p},
                {"role": "assistant", "content": out},
            ], 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "dolly")
                    buf.clear()
        if buf:
            _flush_source_buffer(buf, "dolly")
            buf.clear()
    except Exception as e:
        print("dolly skipped:", e, flush=True)

    # --- UltraChat 200k: multi-turn, capped for balance ---
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        buf = []
        ultra = stats["sources"].setdefault("ultrachat", {"convs": 0, "tokens": 0})
        for r in ds:
            raw_msgs = r.get("messages") or []
            msgs = []
            for m in raw_msgs:
                if (m.get("content") or "").strip():
                    msgs.append({"role": "user" if m.get("role") == "user" else "assistant",
                                 "content": m.get("content").strip()})
            if len(msgs) >= 2:
                msgs = msgs[:6]
                cleaned = _clean_conversation(msgs, 16)
                if cleaned:
                    buf.append(cleaned)
                    if len(buf) >= 128:
                        _flush_source_buffer(buf, "ultrachat")
                        buf.clear()
                        if ultra["tokens"] >= cfg.ULTRACHAT_TOKEN_BUDGET or ultra["convs"] >= cfg.ULTRACHAT_EXAMPLES:
                            break
            if ultra["tokens"] >= cfg.ULTRACHAT_TOKEN_BUDGET or ultra["convs"] >= cfg.ULTRACHAT_EXAMPLES:
                break
        if buf:
            _flush_source_buffer(buf, "ultrachat")
            buf.clear()
    except Exception as e:
        print("ultrachat skipped:", e, flush=True)

    # --- Targeted verified sources (recipe in cfg.SFT_RECIPE) ---
    broad_tokens = stats["train_tokens"] + stats["val_tokens"]
    targeted_shares = sum(share for _, share, _ in cfg.TARGETED_SFT_SOURCES)
    targeted_budget = _targeted_budget(broad_tokens, cfg.TARGETED_SFT_SOURCES, cfg.SFT_BROAD_CHAT_SHARE)
    stats["broad_tokens"] = broad_tokens
    stats["targeted_target_tokens"] = int(round(targeted_budget))
    for category, share, limit in cfg.TARGETED_SFT_SOURCES:
        tc0 = time.time()
        kept = []
        benchmark_filtered = 0
        for conv, meta in targeted_sft.iter_targeted(category, limit, seed=seed, with_meta=True):
            if bench_refs is not None and targeted_sft.contamination_reason(conv, bench_refs):
                stats["benchmark_filtered"] += 1
                benchmark_filtered += 1
                continue
            cleaned = _clean_conversation(conv, min_assistant_chars=2)
            if not cleaned:
                continue
            key = _conv_key(cleaned)
            if key in seen_conv:
                stats["duplicates"] += 1
                continue
            pkey = _norm_text(cleaned[0]["content"])
            if len(cleaned) == 2:
                if pkey in seen_single_prompt:
                    stats["duplicates"] += 1
                    continue
                seen_single_prompt.add(pkey)
            seen_conv.add(key)
            family = (meta or {}).get("family") or targeted_sft._template_family(category, cleaned, meta or {})
            kept.append((cleaned, pkey, family))
        enc = list(encode_conversations_batch(
            [apply_system_prompt(c) for c, _pkey, _family in kept], tok, "assistant_only", batch_size=128
        )) if kept else []
        items = []
        unique_tokens = 0
        for (cleaned, pkey, family), (ids, mask) in zip(kept, enc):
            L = len(ids)
            if L < 16 or L > cfg.SFT_MAX_CONV_TOKENS:
                stats["dropped_long"] += 1
                continue
            items.append((pkey, family, ids, mask, L))
            unique_tokens += L
        family_counts = {}
        for _pkey, family, _ids, _mask, L in items:
            family_counts[family] = family_counts.get(family, 0) + 1
        heldout_families = _select_family_holdout(
            category,
            family_counts,
            seed=seed,
            protected_families=_protected_family_names(category, family_counts),
        )
        heldout_examples = sum(count for fam, count in family_counts.items() if fam in heldout_families)
        stats["family_holdout"][category] = {
            "families": sorted(heldout_families),
            "family_count": len(family_counts),
            "heldout_examples": heldout_examples,
        }
        target_tokens = targeted_budget * (share / targeted_shares) if targeted_shares else 0.0
        reps = _targeted_repeat_count(unique_tokens, target_tokens, cfg.TARGETED_SFT_MAX_REPEAT)
        src = stats["sources"].setdefault(category, {"convs": 0, "tokens": 0})
        src["unique_convs"] = len(items)
        src["unique_tokens"] = unique_tokens
        src["repeats"] = reps
        src["target_share"] = share
        src["benchmark_filtered"] = benchmark_filtered
        src["family_count"] = len(family_counts)
        src["heldout_families"] = sorted(heldout_families)
        for pkey, family, ids, mask, L in items:
            family_val = family in heldout_families
            prompt_val = _is_val_key("prompt:" + pkey, seed, val_fraction) and (pkey not in curated_prompts)
            is_val = family_val or prompt_val
            if is_val:
                # Validation examples are evaluated once; repeating them only
                # inflates val loss weighting and steals training tokens.
                vw.add(ids, mask)
                stats["val_tokens"] += L
                src["convs"] += 1
                src["tokens"] += L
            else:
                for _ in range(reps):
                    tw.add(ids, mask)
                    stats["train_tokens"] += L
                src["convs"] += reps
                src["tokens"] += L * reps
        print(f"targeted {category}: {len(items)} unique, {len(family_counts)} families, "
              f"{len(heldout_families)} held out, repeat x{reps}, "
              f"{src['tokens']/1e6:.2f}M tokens, filtered {benchmark_filtered} ({time.time()-tc0:.1f}s)", flush=True)

    total_tokens = max(1, stats["train_tokens"] + stats["val_tokens"])
    shares_out = {}
    for name, src in stats["sources"].items():
        src["share"] = round(src["tokens"] / total_tokens, 6)
        shares_out[name] = src["share"]
    stats["total_tokens"] = stats["train_tokens"] + stats["val_tokens"]
    stats["train_tokens_final"] = stats["train_tokens"]
    stats["val_tokens_final"] = stats["val_tokens"]
    stats["shares"] = shares_out
    stats["benchmark_hygiene"] = bool(bench_refs is not None)
    tw.extra_metadata = {"sft_stats": stats}
    vw.extra_metadata = {"sft_stats": stats}
    train_ds = tw.finalize()
    val_ds = vw.finalize()
    stats["train_tokens_final"] = len(train_ds)
    stats["val_tokens_final"] = len(val_ds)
    print("SFT source shares:", {k: round(v * 100, 2) for k, v in sorted(shares_out.items(), key=lambda kv: -kv[1])}, flush=True)
    print("SFT cache built:", stats, f"({time.time()-t0:.1f}s)", flush=True)
    return stats

def prepare_caches(
    pretrain_train_dir,
    pretrain_val_dir,
    sft_train_dir,
    sft_val_dir,
    model_name=cfg.MODEL_NAME,
    model_version=cfg.MODEL_VERSION,
    seed=cfg.SEED,
    val_fraction=cfg.VAL_FRACTION,
):
    from tokenizer import ConversationalTokenizer

    tok = ConversationalTokenizer()
    print(f"[data] building continuation prose cache ({cfg.PRETRAIN_CONT_DATA_TOKENS/1e9:.2f}B tokens, skip {cfg.PRETRAIN_CONT_SKIP_DOCS} docs)", flush=True)
    prepare_pretrain_cont_cache(
        tok, pretrain_train_dir, pretrain_val_dir, seed=seed, val_fraction=val_fraction
    )
    print("[data] building expanded SFT cache", flush=True)
    prepare_sft_cache(tok, sft_train_dir, sft_val_dir, seed=seed, val_fraction=val_fraction)
    print("[data] all caches ready", flush=True)
    print(
        "LIVE_STATUS "
        + json.dumps({
            "status": "data_ready",
            "model": model_name,
            "model_version": model_version,
            "stage": "pretrain_cont",
        }),
        flush=True,
    )