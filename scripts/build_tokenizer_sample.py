"""Build the domain-balanced English-only tokenizer training sample on Kaggle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.data.dedup import DedupStore  # noqa: E402
from ticker.data.filters import clean_text, language_check, literal_split, quality_check  # noqa: E402
from ticker.data.sources import SourceUnavailable, iter_source, load_source_specs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--out", default=str(ROOT / "tokenizer_sample" / "sample.jsonl"))
    ap.add_argument("--manifest", default=str(ROOT / "tokenizer_sample" / "manifest.json"))
    ap.add_argument("--chars-per-category", type=int, default=20_000_000)
    ap.add_argument("--max-docs-per-category", type=int, default=8000)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dedup = DedupStore(out.parent / "dedup.sqlite")
    manifest = {"categories": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "language": "en", "chars_per_category": args.chars_per_category}
    h_file = hashlib.sha256()
    total_written = 0
    missing = []
    with open(out, "wb") as f:
        for spec in load_source_specs(args.config):
            cat_chars = 0
            cat_docs = 0
            scanned = 0
            rejected = {"language": 0, "quality": 0, "dedup": 0, "short": 0}
            t0 = time.time()
            try:
                it = iter_source(spec)
                for rec in it:
                    if cat_chars >= args.chars_per_category or cat_docs >= args.max_docs_per_category:
                        break
                    scanned += 1
                    text, _ = clean_text(rec["raw_text"], spec.category)
                    if len(text) < 64:
                        rejected["short"] += 1
                        continue
                    split = literal_split(rec["record_id"])
                    if split != "train":
                        continue
                    q = quality_check(text, min_chars=64, max_chars=200_000, domain=spec.category)
                    if not q.accepted:
                        rejected["quality"] += 1
                        continue
                    _, conf, ok, _ = language_check(text, spec.category, 0.90)
                    if not ok:
                        rejected["language"] += 1
                        continue
                    accepted, _reason = dedup.check_and_add(rec["record_id"], text[:100_000], split="sample")
                    if not accepted:
                        rejected["dedup"] += 1
                        continue
                    line = json.dumps({"id": rec["record_id"], "source": spec.source,
                                       "category": spec.category, "text": text},
                                      ensure_ascii=False).encode("utf-8") + b"\n"
                    f.write(line)
                    h_file.update(line)
                    cat_chars += len(text)
                    cat_docs += 1
                    total_written += 1
                    if cat_docs % 500 == 0:
                        print(f"[{spec.category}] docs={cat_docs} chars={cat_chars} "
                              f"scanned={scanned} elapsed={time.time()-t0:.1f}s", flush=True)
                status = "ok"
            except SourceUnavailable as exc:
                status = "missing"
                missing.append({"category": spec.category, "error": str(exc)})
                print(f"[{spec.category}] MISSING SOURCE: {exc}", flush=True)
                if not args.allow_missing:
                    raise
            manifest["categories"][spec.category] = {
                "status": status, "docs": cat_docs, "chars": cat_chars,
                "scanned": scanned, "rejected": rejected,
                "source": spec.source, "config": spec.config,
                "revision": spec.revision, "license": spec.license,
                "upstream": spec.upstream, "provenance": spec.provenance,
            }
            print(f"[{spec.category}] {status} docs={cat_docs} chars={cat_chars} "
                  f"rejected={rejected} elapsed={time.time()-t0:.1f}s", flush=True)
    dedup.close()
    manifest["total_docs"] = total_written
    manifest["sample_sha256"] = h_file.hexdigest()
    manifest["missing_categories"] = missing
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"WROTE {out} docs={total_written} sha256={manifest['sample_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
