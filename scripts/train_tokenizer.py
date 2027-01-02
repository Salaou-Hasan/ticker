"""Train and freeze the 32,768-token byte-level BPE tokenizer from the Kaggle sample."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.tokenizer import TickerTokenizer  # noqa: E402


def iter_jsonl_texts(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(ROOT / "tokenizer_sample" / "sample.jsonl"))
    ap.add_argument("--sample-manifest", default=str(ROOT / "tokenizer_sample" / "manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "tokenizer"))
    ap.add_argument("--report", default=str(ROOT / "audit" / "tokenizer_report.json"))
    args = ap.parse_args()

    sample_path = Path(args.sample)
    if not sample_path.exists():
        raise SystemExit(f"missing sample: {sample_path}")
    sample_manifest = {}
    mp = Path(args.sample_manifest)
    if mp.exists():
        sample_manifest = json.loads(mp.read_text(encoding="utf-8"))
    t0 = time.time()
    tok = TickerTokenizer.train(iter_jsonl_texts(str(sample_path)), args.out, sample_manifest=sample_manifest)
    elapsed = time.time() - t0
    print(f"Trained tokenizer vocab={tok.vocab_size} in {elapsed:.1f}s -> {args.out}")

    # Acceptance checks on a representative probe set.
    probes = {
        "prose": "The seasons occur because Earth's axial tilt changes how sunlight falls across latitudes.",
        "code": "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "math": "\\int_0^1 x^2 dx = 1/3; alpha != beta; 42 +/- 0.5",
        "technical": "Run `pip install -e .` and see https://example.com/docs?x=1#api",
        "unicode": "Unicode punctuation: — “quotes” … café naïve",
    }
    report = {
        "vocab_size": tok.vocab_size,
        "tokenizer_sha256": tok.meta.get("tokenizer_sha256"),
        "train_seconds": elapsed,
        "probes": {},
        "special_token_ids": {s: tok.token_to_id(s) for s in tok.meta.get("special_tokens", {})},
    }
    for name, text in probes.items():
        ids = tok.encode(text)
        decoded = tok.decode(ids, skip_special_tokens=False)
        report["probes"][name] = {
            "ids": len(ids),
            "bytes": len(text.encode("utf-8")),
            "tokens_per_byte": len(ids) / max(1, len(text.encode("utf-8"))),
            "roundtrip_ok": decoded == text,
        }
        assert decoded == text, f"roundtrip failed for {name}"
    assert tok.vocab_size == 32768
    specials = tok.encode("a <|user|> b <|assistant|> c<|end_turn|>")
    assert 4 in specials and 5 in specials and 6 in specials
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
