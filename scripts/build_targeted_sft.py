"""Generate the deterministic, verified targeted SFT JSONL files.

Example:
    python scripts/build_targeted_sft.py --out data/targeted_sft
    python scripts/build_targeted_sft.py --categories coding_programming,mathematics --limit 1000
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from script_utils import ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

import config as cfg  # noqa: E402
import targeted_sft as targeted  # noqa: E402


def _default_limits():
    return {name: limit for name, _share, limit in cfg.TARGETED_SFT_SOURCES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "targeted_sft"))
    ap.add_argument("--seed", type=int, default=targeted.DEFAULT_SEED)
    ap.add_argument("--categories", default="all")
    ap.add_argument("--limit", type=int, default=None, help="override per-category unique example limit")
    ap.add_argument("--benchmark", default=os.path.join(ROOT, "benchmarks", "benchmark.jsonl"))
    ap.add_argument("--no-decontaminate", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="generate and count without writing files")
    args = ap.parse_args()

    limits = _default_limits()
    if args.categories == "all":
        categories = list(targeted.CATEGORIES)
    else:
        categories = [c.strip() for c in args.categories.split(",") if c.strip()]
        unknown = [c for c in categories if c not in targeted.CATEGORIES]
        if unknown:
            raise SystemExit(f"unknown categories: {unknown}")

    refs = None
    if not args.no_decontaminate and os.path.exists(args.benchmark):
        refs = targeted.build_benchmark_references(args.benchmark)
    elif not args.no_decontaminate:
        print(f"warning: benchmark file not found at {args.benchmark}; skipping decontamination", flush=True)

    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)

    manifest = {
        "seed": args.seed,
        "benchmark": args.benchmark,
        "decontaminated": refs is not None,
        "categories": {},
    }
    grand_total = 0
    for cat in categories:
        limit = args.limit if args.limit is not None else limits.get(cat, 10_000)
        t0 = time.time()
        written = 0
        filtered = 0
        out_path = os.path.join(args.out, f"{cat}.jsonl")
        fh = None if args.dry_run else open(out_path, "w", encoding="utf-8")
        try:
            for conv, meta in targeted.iter_targeted(cat, limit, seed=args.seed, with_meta=True):
                if refs is not None and targeted.contamination_reason(conv, refs):
                    filtered += 1
                    continue
                if fh is not None:
                    record = {
                        "messages": conv,
                        "category": cat,
                        "verifier": meta.get("verifier"),
                        "meta": targeted.jsonable_meta(meta),
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
        finally:
            if fh is not None:
                fh.close()
        manifest["categories"][cat] = {
            "limit": limit,
            "written": written,
            "benchmark_filtered": filtered,
            "path": None if args.dry_run else out_path,
        }
        grand_total += written
        print(f"{cat:26} wrote={written:6d} filtered={filtered:4d} ({time.time()-t0:.1f}s)", flush=True)

    manifest["total"] = grand_total
    if not args.dry_run:
        with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    print(f"total {grand_total} examples", flush=True)


if __name__ == "__main__":
    main()
