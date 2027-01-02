"""Stage 2 dataset/license/schema inspection (runs on Kaggle with internet)."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.data.sources import iter_source, load_source_specs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--out", default=str(ROOT / "audit" / "dataset_audit.json"))
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()

    from huggingface_hub import HfApi

    specs = load_source_specs(args.config)
    api = HfApi()
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "sources": []}
    for spec in specs:
        entry = {
            "category": spec.category,
            "source": spec.source,
            "config": spec.config,
            "requested_license": spec.license,
            "status": "ok",
            "samples": [],
        }
        if spec.source != "curated_technical_reference":
            try:
                info = api.dataset_info(spec.source)
                card = info.card_data.to_dict() if info.card_data else {}
                entry.update({
                    "repo_sha": getattr(info, "sha", None),
                    "license_from_card": card.get("license"),
                    "card_license_name": card.get("license_name"),
                    "card_license_link": card.get("license_link"),
                    "tags": list(getattr(info, "tags", []) or []),
                    "last_modified": str(getattr(info, "last_modified", "")),
                })
                try:
                    entry["configs"] = list(api.list_repo_refs(spec.source)[0].target_commit) if False else list(
                        api.dataset_info(spec.source).card_data.to_dict().keys()
                    )
                except Exception:
                    pass
                try:
                    from datasets import get_dataset_config_names, get_dataset_split_names
                    entry["available_configs"] = get_dataset_config_names(spec.source)[:20]
                    if spec.config and spec.config in entry["available_configs"]:
                        entry["splits"] = get_dataset_split_names(spec.source, spec.config)
                except Exception as exc:
                    entry["config_discovery_error"] = repr(exc)
            except Exception as exc:
                entry["metadata_error"] = repr(exc)
        try:
            for i, rec in enumerate(iter_source(spec, max_docs=args.samples)):
                text = rec["raw_text"]
                entry["samples"].append({
                    "record_id": rec["record_id"],
                    "chars": len(text),
                    "preview": text[:500],
                    "upstream_meta": rec.get("upstream_meta"),
                })
            entry["sample_count"] = len(entry["samples"])
            if not entry["samples"]:
                entry["status"] = "empty"
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = repr(exc)
            entry["traceback"] = traceback.format_exc()[-1500:]
        report["sources"].append(entry)
        print(f"[{spec.category}] {entry['status']} samples={len(entry.get('samples', []))} "
              f"error={entry.get('error', '')}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
