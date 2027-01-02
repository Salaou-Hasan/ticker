"""Build the exact six-category tokenized corpus on Kaggle (streaming).

Resumable per category with `--resume`: completed categories from an existing
manifest are kept and only unfinished categories are rebuilt.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.config import load_data_config  # noqa: E402
from ticker.data.dedup import DedupStore  # noqa: E402
from ticker.data.filters import clean_text, language_check, literal_split, quality_check  # noqa: E402
from ticker.data.sources import SourceSpec, SourceUnavailable, iter_source  # noqa: E402
from ticker.data.tokenized import TokenStreamWriter, write_tokens_json  # noqa: E402
from ticker.tokenizer import TickerTokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--tokenizer-dir", default=str(ROOT / "tokenizer"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "tokenized"))
    ap.add_argument("--report", default=str(ROOT / "audit" / "data_quality_report.json"))
    ap.add_argument("--max-train-tokens", type=int, default=None,
                    help="smoke/pilot override per category; official run keeps config quotas")
    ap.add_argument("--max-docs-per-category", type=int, default=None)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data_cfg, cats = load_data_config(args.data_config)
    tokenizer = TickerTokenizer.from_pretrained(args.tokenizer_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "validation", "test"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "corpus_manifest.json"
    report_path = Path(args.report)
    previous = {}
    prev_report = {}
    if args.resume and manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("tokenizer_sha256") == tokenizer.meta.get("tokenizer_sha256"):
                previous = old
                if report_path.exists():
                    prev_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    license_manifest = {
        "language": "en",
        "tokenizer_sha256": tokenizer.meta.get("tokenizer_sha256", ""),
        "sources": {
            c["name"]: {
                "source": c["source"], "config": c.get("config"),
                "revision": c.get("revision"), "license": c.get("license", "unknown"),
                "upstream": c.get("upstream", ""), "provenance": c.get("provenance", ""),
                "share": c["share"], "target_tokens": c["target_tokens"],
            } for c in cats
        },
    }
    write_tokens_json(out_dir / "license_manifest.json", license_manifest)

    dedup = DedupStore(out_dir / "dedup.sqlite")
    if previous:
        manifest = previous
        manifest["resumed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        manifest["complete"] = False
        report = prev_report or {"categories": {}}
        report.setdefault("categories", {})
    else:
        manifest = {
            "format_version": 1,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sequence_length": data_cfg.sequence_length,
            "tokenizer_sha256": tokenizer.meta.get("tokenizer_sha256", ""),
            "mixture": {c["name"]: {"share": c["share"], "source": c["source"],
                                    "config": c.get("config"), "license": c.get("license", "unknown"),
                                    "revision": c.get("revision"), "upstream": c.get("upstream", "")}
                        for c in cats},
            "streams": {},
            "categories": {},
            "complete": False,
        }
        report = {"categories": {}, "started_utc": manifest["created_utc"]}

    all_met = True
    try:
        for cat in cats:
            name = cat["name"]
            if args.categories and name not in args.categories:
                continue
            if args.resume and name in manifest.get("categories", {}) and manifest["categories"][name].get("quota_met"):
                print(f"[{name}] already complete; keeping resumed shards", flush=True)
                if name not in report["categories"]:
                    report["categories"][name] = {
                        **manifest["categories"][name], "resumed": True,
                    }
                continue
            t0 = time.time()
            removed = dedup.remove_record_prefix(f"{name}:")
            if removed:
                print(f"[{name}] cleared {removed} dedup entries from interrupted prior attempt", flush=True)
            if args.max_train_tokens:
                train_target = args.max_train_tokens
                val_target = max(4096, args.max_train_tokens // 20)
                test_target = max(4096, args.max_train_tokens // 20)
            else:
                train_target = int(cat["target_tokens"])
                val_target = max(4096, int(data_cfg.validation_tokens * cat["share"]))
                test_target = max(4096, int(data_cfg.test_tokens * cat["share"]))
            writers = {
                "train": TokenStreamWriter(out_dir / "train" / f"{name}.bin", target_tokens=train_target),
                "validation": TokenStreamWriter(out_dir / "validation" / f"{name}.bin", target_tokens=val_target),
                "test": TokenStreamWriter(out_dir / "test" / f"{name}.bin", target_tokens=test_target),
            }
            counters = {
                "scanned": 0, "accepted": 0, "accepted_train": 0, "accepted_validation": 0,
                "accepted_test": 0, "rejected_short": 0, "rejected_quality": 0,
                "rejected_language": 0, "rejected_duplicate": 0, "empty_tokens": 0,
                "train_tokens": 0, "validation_tokens": 0, "test_tokens": 0,
            }
            dedup_reasons: dict[str, int] = {}
            rng = random.Random(20270102 + sum(ord(c) for c in name))
            samples: dict[str, list[dict]] = {
                "accepted": [], "rejected_quality": [], "rejected_language": [],
                "rejected_duplicate": [],
            }
            rejected_seen = collections.Counter()

            def _reservoir(bucket: str, item: dict, limit: int = 3) -> None:
                arr = samples[bucket]
                n = rejected_seen[bucket]
                rejected_seen[bucket] += 1
                if len(arr) < limit:
                    arr.append(item)
                else:
                    j = rng.randrange(n + 1)
                    if j < limit:
                        arr[j] = item

            domain_counts: collections.Counter = collections.Counter()
            raw_hist: collections.Counter = collections.Counter()
            norm_hist: collections.Counter = collections.Counter()
            tok_hist: collections.Counter = collections.Counter()
            split_docs = {"train": 0, "validation": 0, "test": 0}
            split_tokens = {"train": 0, "validation": 0, "test": 0}

            def _bucket(value: int) -> str:
                for edge in (256, 1024, 4096, 16384, 65536):
                    if value < edge:
                        return f"<{edge}"
                return f">={65536}"

            status = "ok"
            try:
                spec = SourceSpec(
                    category=name, source=cat["source"], config=cat.get("config"),
                    split=cat.get("split", "train"), text_field=cat.get("text_field"),
                    license=cat.get("license", "unknown"), provenance=cat.get("provenance", ""),
                    revision=cat.get("revision"), upstream=cat.get("upstream", ""),
                    metadata={"target_tokens": cat["target_tokens"], "share": cat["share"]},
                )
                for rec in iter_source(spec):
                    if writers["train"].full():
                        break
                    if args.max_docs_per_category and counters["scanned"] >= args.max_docs_per_category:
                        status = "doc_limit"
                        break
                    counters["scanned"] += 1
                    text, clean_flags = clean_text(rec["raw_text"], name)
                    if len(text) < data_cfg.min_doc_chars:
                        counters["rejected_short"] += 1
                        continue
                    q = quality_check(text, min_chars=data_cfg.min_doc_chars,
                                      max_chars=data_cfg.max_doc_chars, domain=name)
                    if not q.accepted:
                        counters["rejected_quality"] += 1
                        _reservoir("rejected_quality", {
                            "record_id": rec["record_id"], "reason": q.reason,
                            "flags": q.flags, "text": text[:300],
                        })
                        continue
                    lang, conf, ok, lang_flags = language_check(
                        text, name, data_cfg.language_confidence_threshold)
                    if not ok:
                        counters["rejected_language"] += 1
                        _reservoir("rejected_language", {
                            "record_id": rec["record_id"], "language": lang,
                            "confidence": round(float(conf), 4), "text": text[:300],
                        })
                        continue
                    split = literal_split(rec["record_id"])
                    accepted, reason = dedup.check_and_add(rec["record_id"], text[:100_000], split)
                    if not accepted:
                        counters["rejected_duplicate"] += 1
                        kind = reason.split(":", 1)[0]
                        dedup_reasons[kind] = dedup_reasons.get(kind, 0) + 1
                        _reservoir("rejected_duplicate", {
                            "record_id": rec["record_id"], "reason": reason, "text": text[:300],
                        })
                        continue
                    ids = tokenizer.encode(text)
                    if len(ids) < data_cfg.min_doc_tokens:
                        counters["empty_tokens"] += 1
                        continue
                    prov_id = rec.get("source_url_or_provenance_id") or ""
                    domain = urlparse(prov_id).netloc if "://" in str(prov_id) else str(prov_id).split("/")[0]
                    if domain:
                        domain_counts[domain[:120]] += 1
                    raw_hist[_bucket(len(rec["raw_text"]))] += 1
                    norm_hist[_bucket(len(text))] += 1
                    tok_hist[_bucket(len(ids))] += 1
                    _reservoir("accepted", {
                        "record_id": rec["record_id"], "split": split,
                        "source": rec["source_dataset"], "tokens": len(ids),
                        "text": text[:400],
                    })
                    meta = {
                        "record_id": rec["record_id"],
                        "source": rec["source_dataset"],
                        "source_config": rec.get("source_config"),
                        "source_revision": rec.get("source_revision"),
                        "source_document_id": rec.get("source_document_id"),
                        "provenance_id": rec.get("source_url_or_provenance_id"),
                        "license_id": rec.get("license_id"),
                        "language": lang,
                        "language_confidence": round(float(conf), 4),
                        "domain": name,
                        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "quality_flags": clean_flags + q.flags + lang_flags,
                        "split": split,
                        "raw_chars": len(rec["raw_text"]),
                        "normalized_chars": len(text),
                        "final_token_count": len(ids),
                    }
                    written = writers[split].append_doc(ids, eos=True, meta=meta)
                    if written == 0:
                        continue
                    split_docs[split] += 1
                    split_tokens[split] += written
                    counters["accepted"] += 1
                    counters[f"accepted_{split}"] += 1
                    if counters["accepted"] % 2000 == 0:
                        print(f"[{name}] scan={counters['scanned']} acc={counters['accepted']} "
                              f"train={writers['train'].count} val={writers['validation'].count} "
                              f"test={writers['test'].count} t={time.time()-t0:.0f}s", flush=True)
            except SourceUnavailable as exc:
                status = "missing_source"
                all_met = False
                print(f"[{name}] SOURCE MISSING: {exc}", flush=True)
            except Exception as exc:
                status = "error"
                all_met = False
                print(f"[{name}] ERROR: {exc!r}", flush=True)
                raise
            for split, writer in writers.items():
                meta = writer.close()
                rel = f"{split}/{name}.bin"
                entry = {
                    "path": rel,
                    "tokens": int(meta["tokens"]),
                    "target_tokens": int(meta["target_tokens"]),
                    "docs": meta["docs"],
                    "sha256": meta["sha256"],
                    "index_path": f"{split}/{name}.bin.idx.jsonl.gz",
                    "index_sha256": meta.get("index_sha256", ""),
                }
                manifest["streams"][f"{name}/{split}"] = entry
                counters[f"{split}_tokens"] = int(meta["target_tokens"])
            met = writers["train"].count >= train_target + 1
            if not met:
                all_met = False
                if status == "ok":
                    status = "quota_short"
            manifest["categories"][name] = {
                "status": status,
                "train_target_tokens": train_target,
                "train_tokens": max(0, writers["train"].count - 1),
                "validation_target_tokens": val_target,
                "validation_tokens": max(0, writers["validation"].count - 1),
                "test_target_tokens": test_target,
                "test_tokens": max(0, writers["test"].count - 1),
                "quota_met": met,
                "source": cat["source"],
                "config": cat.get("config"),
                "revision": cat.get("revision"),
                "license": cat.get("license", "unknown"),
            }
            report["categories"][name] = {
                **manifest["categories"][name],
                "counters": counters,
                "dedup_rejections": dedup_reasons,
                "elapsed_sec": time.time() - t0,
                "top_domains": domain_counts.most_common(20),
                "length_histograms": {
                    "raw_chars": dict(raw_hist),
                    "normalized_chars": dict(norm_hist),
                    "tokens": dict(tok_hist),
                },
                "split_integrity": {
                    "documents": split_docs,
                    "tokens": split_tokens,
                    "total_stored_tokens": sum(split_tokens.values()),
                    "tokens_match_writers": sum(split_tokens.values()) == sum(w.count for w in writers.values()),
                    "all_splits_populated": all(split_docs[s] > 0 for s in ("train", "validation", "test")),
                    "split_key": "record_id (document-level, no document split across splits)",
                },
                "samples": samples,
            }
            print(f"[{name}] {status} train={writers['train'].count-1}/{train_target} "
                  f"val={writers['validation'].count-1}/{val_target} "
                  f"test={writers['test'].count-1}/{test_target} counters={counters} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
            write_tokens_json(manifest_path, manifest)
    finally:
        dedup_stats = dedup.stats()
        dedup.close()

    total_targets = sum(int(v.get("train_tokens", 0)) for v in manifest["categories"].values())
    complete = all(v.get("quota_met", False) for v in manifest["categories"].values()) and len(manifest["categories"]) == len(cats)
    if args.max_train_tokens:
        complete = False
    manifest["complete"] = bool(complete)
    manifest["total_train_target_tokens"] = total_targets
    manifest["dedup_stats"] = dedup_stats
    manifest["finalized_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_tokens_json(manifest_path, manifest)
    report["total_train_target_tokens"] = total_targets
    report["complete"] = manifest["complete"]
    report["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    report["license_manifest"] = license_manifest
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {manifest_path} complete={manifest['complete']} tokens={total_targets}")
    if not manifest["complete"] and not args.allow_incomplete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
