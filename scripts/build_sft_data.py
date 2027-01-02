"""Build tokenized SFT JSONL splits on Kaggle (assistant-only loss masks)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.data.sft import prepare_sft_examples  # noqa: E402
from ticker.tokenizer import TickerTokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default=str(ROOT / "tokenizer"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--max-examples-per-source", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=4096)
    args = ap.parse_args()
    tok = TickerTokenizer.from_pretrained(args.tokenizer_dir)
    examples, stats = prepare_sft_examples(
        tok, max_examples_per_source=args.max_examples_per_source, max_len=args.max_len)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e["split"] == split]
        p = out / f"{split}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
        print(f"wrote {p} rows={len(rows)}")
    manifest = {
        "tokenizer_sha256": tok.meta.get("tokenizer_sha256"),
        "splits": counts,
        "stats": stats,
        "files": {s: hashlib.sha256((out / f"{s}.jsonl").read_bytes()).hexdigest()
                  for s in ("train", "validation", "test")},
    }
    (out / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("WROTE", out / "sft_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
