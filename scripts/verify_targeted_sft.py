"""Verify targeted SFT examples and check benchmark decontamination.

Usage:
    python scripts/verify_targeted_sft.py --limit 500
    python scripts/verify_targeted_sft.py --input data/targeted_sft

The reusable verifier implementations live in ``data/targeted_verify.py`` so
the RL reward code and Kaggle modules can import them without the scripts
directory. This CLI preserves the historical module name used by tests.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from script_utils import ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

import config as cfg  # noqa: E402
import targeted_sft as targeted  # noqa: E402
from targeted_verify import (  # noqa: E402,F401
    VERIFIERS,
    score_example,
    verify_coding_programming,
    verify_compositional,
    verify_example,
    verify_fact_based,
    verify_instruction_following,
    verify_logical_reasoning,
    verify_mathematics,
    verify_multi_turn_memory,
    verify_reading_comprehension,
    verify_summarization,
    verify_uncertainty_hallucination,
)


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
