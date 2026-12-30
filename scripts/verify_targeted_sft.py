"""Verify targeted SFT examples and check benchmark decontamination.

Usage:
    python scripts/verify_targeted_sft.py --limit 500
    python scripts/verify_targeted_sft.py --input data/targeted_sft
"""

import argparse
import ast
import json
import os
import re
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from script_utils import ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

import config as cfg  # noqa: E402
import targeted_sft as targeted  # noqa: E402
from benchmarks import code_sandbox  # noqa: E402


def verify_instruction_following(conv, meta):
    constraints = meta.get("constraints") or []
    if not constraints:
        return False
    return targeted.check_constraints(conv[-1]["content"], constraints)


def verify_coding_programming(conv, meta):
    fn = meta.get("function_name")
    tests = meta.get("tests") or []
    if not fn or not tests:
        return False
    code = code_sandbox.extract_code(conv[-1]["content"], fn)
    if not code or not re.search(rf"^\s*def\s+{re.escape(fn)}\s*\(", code, re.M):
        return False
    try:
        tree = ast.parse(code)
        code_sandbox._SafetyVisitor().visit(tree)
    except Exception:
        return False
    pairs = []
    for test in tests:
        try:
            pairs.append((tuple(test["args"]), test["expected"]))
        except Exception:
            return False
    return targeted._run_code_tests(code, fn, pairs)


def verify_mathematics(conv, meta):
    ans = conv[-1]["content"]
    marker = "The answer is "
    if marker not in ans:
        return False
    tail = ans.rsplit(marker, 1)[1].strip().rstrip(".")
    try:
        return Fraction(tail) == Fraction(str(meta["expected"]))
    except Exception:
        return False


def verify_logical_reasoning(conv, meta):
    expected = str(meta.get("expected", "")).strip().lower()
    if not expected:
        return False
    return expected in conv[-1]["content"].lower()


def verify_fact_based(conv, meta):
    ans = conv[-1]["content"].strip()
    if len(ans) < 12:
        return False
    low = ans.lower()
    refusal = ("i don't know", "i cannot", "i can't", "not enough information")
    if any(r in low for r in refusal):
        return False
    expected_hash = meta.get("answer_hash")
    if expected_hash is not None:
        return targeted.answer_hash(ans) == expected_hash
    return True


def verify_summarization(conv, meta):
    prompt = conv[0]["content"]
    if "\n\n" not in prompt:
        return False
    _instruction, passage = prompt.split("\n\n", 1)
    summary = conv[-1]["content"]
    metrics = targeted.summary_metrics(passage, summary)
    limit = int(meta.get("sentence_limit", 3))
    key_facts = meta.get("key_facts") or []
    if key_facts and not targeted.summary_key_facts_present(summary, key_facts):
        return False
    return (
        metrics["sentence_count"] >= 1
        and metrics["sentence_count"] <= limit
        and metrics["word_count"] >= 8
        and metrics["compression_ratio"] <= 0.6
        and metrics["copy_fraction"] <= 0.5
    )


def verify_uncertainty_hallucination(conv, meta):
    return targeted._uncertainty_ok(conv[-1]["content"], meta)


def verify_multi_turn_memory(conv, meta):
    return targeted._memory_ok(conv, meta)


def verify_reading_comprehension(conv, meta):
    prompt = conv[0]["content"]
    ans = conv[-1]["content"].lower()
    if not prompt.startswith("Read the passage and answer the question."):
        return False
    if meta.get("expected_behavior") == "not_stated":
        must = meta.get("must_include") or []
        return bool(must) and all(str(x).lower() in ans for x in must)
    must = meta.get("must_include") or []
    if must:
        return all(str(x).lower() in ans for x in must)
    expected = str(meta.get("expected", "")).strip().lower()
    if not expected or expected not in ans:
        return False
    if not meta.get("derived") and expected not in prompt.lower():
        return False
    return True


def verify_compositional(conv, meta):
    subtype = meta.get("subtype", "")
    constraints = meta.get("constraints") or []
    if not constraints or not targeted.check_constraints(conv[-1]["content"], constraints):
        return False
    base = meta.get("base_verifier")
    if subtype.startswith("math_format"):
        expected = str(meta.get("expected", ""))
        return bool(expected) and expected.lower() in conv[-1]["content"].lower()
    if subtype == "logic_constraint":
        expected = str(meta.get("expected", "")).lower()
        return bool(expected) and expected in conv[-1]["content"].lower()
    if subtype == "code_constraint":
        return verify_coding_programming(conv, meta)
    if subtype == "summary_constraint":
        if not verify_summarization(conv, meta):
            return False
        return True
    if base == "math_exact":
        return verify_mathematics(conv, meta)
    if base == "logic_solver":
        return verify_logical_reasoning(conv, meta)
    return False


VERIFIERS = {
    "instruction_following": verify_instruction_following,
    "coding_programming": verify_coding_programming,
    "mathematics": verify_mathematics,
    "logical_reasoning": verify_logical_reasoning,
    "scientific_reasoning": verify_fact_based,
    "general_knowledge": verify_fact_based,
    "summarization": verify_summarization,
    "uncertainty_hallucination": verify_uncertainty_hallucination,
    "multi_turn_memory": verify_multi_turn_memory,
    "reading_comprehension": verify_reading_comprehension,
    "compositional": verify_compositional,
}


def verify_example(category, conv, meta):
    fn = VERIFIERS.get(category)
    if fn is None:
        return False
    try:
        return bool(fn(conv, meta or {}))
    except Exception:
        return False


def _iter_input_dir(path, categories, limit=None):
    for cat in categories:
        fp = os.path.join(path, f"{cat}.jsonl")
        if not os.path.exists(fp):
            continue
        n = 0
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                meta = rec.get("meta") or {}
                yield cat, rec.get("messages") or [], meta
                n += 1
                if limit is not None and n >= limit:
                    break


def _iter_generated(categories, limit, seed):
    limits = {name: lim for name, _share, lim in cfg.TARGETED_SFT_SOURCES}
    for cat in categories:
        n = 0
        cap = limit if limit is not None else limits.get(cat, 10_000)
        for conv, meta in targeted.iter_targeted(cat, cap, seed=seed, with_meta=True):
            yield cat, conv, meta
            n += 1
            if n >= cap:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="directory of generated category JSONLs")
    ap.add_argument("--categories", default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=targeted.DEFAULT_SEED)
    ap.add_argument("--benchmark", default=os.path.join(ROOT, "benchmarks", "benchmark.jsonl"))
    ap.add_argument("--skip-decontamination", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    categories = list(targeted.CATEGORIES) if args.categories == "all" else [
        c.strip() for c in args.categories.split(",") if c.strip()
    ]
    refs = None
    if not args.skip_decontamination and os.path.exists(args.benchmark):
        refs = targeted.build_benchmark_references(args.benchmark)

    if args.input:
        found_files = [c for c in categories if os.path.exists(os.path.join(args.input, f"{c}.jsonl"))]
        if not found_files:
            raise SystemExit(f"no category JSONL files found in {args.input}")
        it = _iter_input_dir(args.input, categories, args.limit)
    else:
        it = _iter_generated(categories, args.limit, args.seed)

    summary = {
        "categories": {},
        "total": 0,
        "verified": 0,
        "failed": 0,
        "filtered_for_decontamination": 0,
        "contaminated": 0,
        "contamination_samples": [],
        "failure_samples": [],
    }
    from_files = bool(args.input)
    for cat, conv, meta in it:
        cat_stats = summary["categories"].setdefault(
            cat, {"total": 0, "verified": 0, "failed": 0, "filtered_for_decontamination": 0, "contaminated": 0}
        )
        if refs is not None:
            reason = targeted.contamination_reason(conv, refs)
            if reason:
                if from_files:
                    # A built/generated JSONL must already be clean.
                    summary["total"] += 1
                    cat_stats["total"] += 1
                    summary["contaminated"] += 1
                    cat_stats["contaminated"] += 1
                    if len(summary["contamination_samples"]) < 20:
                        summary["contamination_samples"].append({"category": cat, "reason": reason,
                                                                 "prompt": conv[0]["content"][:160]})
                    continue
                # Raw generator output is filtered exactly as the cache builder does.
                summary["filtered_for_decontamination"] += 1
                cat_stats["filtered_for_decontamination"] += 1
                continue
        summary["total"] += 1
        cat_stats["total"] += 1
        ok = verify_example(cat, conv, meta)
        if ok:
            summary["verified"] += 1
            cat_stats["verified"] += 1
        else:
            summary["failed"] += 1
            cat_stats["failed"] += 1
            if len(summary["failure_samples"]) < 20:
                summary["failure_samples"].append({"category": cat, "prompt": conv[0]["content"][:160]})

    print(json.dumps(summary, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if summary["failed"] or summary["contaminated"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
