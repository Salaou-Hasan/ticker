"""Build the configured SFT token cache locally without training.

This is the pre-Kaggle check for recipe changes such as ``sft_mix_v8``. It runs
the real cache builder (datasets, decontamination, tokenization, family-held-out
validation split) into a disposable directory and prints a compact summary.

Example:
    python scripts/dry_run_sft_cache.py
    python scripts/dry_run_sft_cache.py --out _tools/sft_dryrun_cache --keep
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
from script_utils import ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

import config as cfg  # noqa: E402
from data_prep import prepare_sft_cache  # noqa: E402
from tokenizer import ConversationalTokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "_tools" / "sft_dryrun_cache"))
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--val-fraction", type=float, default=cfg.VAL_FRACTION)
    ap.add_argument("--keep", action="store_true", help="keep the cache after printing stats")
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    train_dir = out / "sft_train"
    val_dir = out / "sft_val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    tok = ConversationalTokenizer()
    t0 = time.time()
    stats = prepare_sft_cache(tok, str(train_dir), str(val_dir), seed=args.seed,
                              val_fraction=args.val_fraction)
    elapsed = time.time() - t0

    summary = {
        "recipe": cfg.SFT_RECIPE,
        "elapsed_seconds": round(elapsed, 1),
        "total_tokens": stats.get("total_tokens"),
        "train_tokens": stats.get("train_tokens_final"),
        "val_tokens": stats.get("val_tokens_final"),
        "benchmark_filtered": stats.get("benchmark_filtered"),
        "duplicates": stats.get("duplicates"),
        "dropped_long": stats.get("dropped_long"),
        "shares_pct": {k: round(v * 100, 2) for k, v in (stats.get("shares") or {}).items()},
        "family_holdout": stats.get("family_holdout"),
    }
    print("\n=== SFT CACHE DRY RUN SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)
        print(f"removed {out}")
    else:
        print(f"kept cache at {out}")


if __name__ == "__main__":
    main()
