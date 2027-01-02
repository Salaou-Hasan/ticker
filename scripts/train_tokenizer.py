"""Train and freeze the 32,768-token byte-level BPE tokenizer from the Kaggle sample."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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


def domain_sample(path: str, max_per_category: int = 250):
    by_cat = defaultdict(list)
    counts = defaultdict(int)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cat = row.get("category", "unknown")
            if counts[cat] < max_per_category:
                by_cat[cat].append(row["text"])
                counts[cat] += 1
    return by_cat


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
        "sample_manifest": sample_manifest,
        "probes": {},
        "domain_fertility": {},
        "special_token_ids": {s: tok.token_to_id(s) for s in tok.meta.get("special_tokens", {})},
        "special_token_split_check": {},
    }
    for name, text in probes.items():
        ids = tok.encode(text)
        decoded = tok.decode(ids, skip_special_tokens=False)
        report["probes"][name] = {
            "ids": len(ids),
            "bytes": len(text.encode("utf-8")),
            "tokens_per_byte": len(ids) / max(1, len(text.encode("utf-8"))),
            "tokens_per_word": len(ids) / max(1, len(text.split())),
            "roundtrip_ok": decoded == text,
        }
        assert decoded == text, f"roundtrip failed for {name}"
    assert tok.vocab_size == 32768
    special_probe = "a <|user|> b <|assistant|> c<|end_turn|>"
    special_ids = tok.encode(special_probe)
    report["special_tokens_roundtrip_ok"] = tok.decode(special_ids, skip_special_tokens=False) == special_probe
    assert 4 in special_ids and 5 in special_ids and 6 in special_ids
    for s in tok.meta.get("special_tokens", {}):
        ids = tok.encode(f"x {s} y")
        expected = tok.token_to_id(s)
        report["special_token_split_check"][s] = expected in ids
        assert report["special_token_split_check"][s]

    for cat, texts in domain_sample(str(sample_path)).items():
        n_tok = sum(len(tok.encode(t)) for t in texts)
        n_bytes = sum(len(t.encode("utf-8")) for t in texts)
        n_words = sum(len(t.split()) for t in texts)
        lens = [len(tok.encode(t)) for t in texts]
        report["domain_fertility"][cat] = {
            "docs_sampled": len(texts),
            "tokens_per_byte": n_tok / max(1, n_bytes),
            "tokens_per_word": n_tok / max(1, n_words),
            "mean_doc_tokens": sum(lens) / max(1, len(lens)),
            "median_doc_tokens": sorted(lens)[len(lens) // 2] if lens else 0,
            "p95_doc_tokens": sorted(lens)[min(len(lens) - 1, int(len(lens) * 0.95))] if lens else 0,
        }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_manifest"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
