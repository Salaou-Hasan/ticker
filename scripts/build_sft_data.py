"""Build tokenized SFT JSONL splits on Kaggle (assistant-only loss masks).

Streams accepted examples directly to disk; never holds the full dataset in RAM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.data.sft import build_sft_dataset_files  # noqa: E402
from ticker.tokenizer import TickerTokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default=str(ROOT / "tokenizer"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--max-examples-per-source", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=4096)
    args = ap.parse_args()
    tok = TickerTokenizer.from_pretrained(args.tokenizer_dir)
    manifest = build_sft_dataset_files(
        tok, args.out_dir,
        max_examples_per_source=args.max_examples_per_source,
        max_len=args.max_len,
    )
    print(json.dumps(manifest["splits"]))
    print("WROTE", Path(args.out_dir) / "sft_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
