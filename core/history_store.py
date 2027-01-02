"""Archived run history storage for the dashboard ``/history`` endpoint."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from telemetry import build_run_payload, sanitize_json, write_json_atomic

MAX_RUNS = 100


def _empty_archive() -> dict[str, Any]:
    return {"version": 1, "updated_at": None, "runs": []}


def load_archive(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return _empty_archive()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return _empty_archive()
    if not isinstance(data, dict):
        return _empty_archive()
    runs = data.get("runs")
    if not isinstance(runs, list):
        runs = []
    out = dict(data)
    out["version"] = int(data.get("version") or 1)
    out["runs"] = runs
    out.setdefault("updated_at", None)
    return out


def archive_run(
    path: str | Path,
    meta: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    best_val: float | None = None,
    samples: Any = None,
) -> dict[str, Any]:
    """Upsert an archived run keyed by ``run_id`` (or stage if absent)."""
    meta = dict(meta or {})
    hist = list(history or [])
    archive = load_archive(path)
    run_id = str(meta.get("run_id") or meta.get("stage") or f"run-{len(archive['runs'])}")
    payload = build_run_payload(
        meta, hist, best_val, samples, status="done",
        step=hist[-1].get("step") if hist else None,
    )
    archived_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry: dict[str, Any] = dict(payload)
    entry.update({
        "id": run_id,
        "run_id": run_id,
        "label": meta.get("label") or meta.get("stage") or run_id,
        "note": meta.get("note"),
        "source": meta.get("source") or "kaggle-live",
        "archived_at": archived_at,
        "stage": meta.get("stage") or payload.get("stage"),
        "history_steps": len(hist),
    })
    runs = list(archive.get("runs") or [])
    replaced = False
    for idx, item in enumerate(runs):
        if isinstance(item, dict) and str(item.get("id")) == run_id:
            # Keep the original label/note unless the new metadata supplies one.
            if not meta.get("label") and item.get("label"):
                entry["label"] = item.get("label")
            if not meta.get("note") and item.get("note"):
                entry["note"] = item.get("note")
            runs[idx] = sanitize_json(entry)
            replaced = True
            break
    if not replaced:
        runs.append(sanitize_json(entry))
    if len(runs) > MAX_RUNS:
        runs = runs[-MAX_RUNS:]
    archive["runs"] = runs
    archive["version"] = int(archive.get("version") or 1)
    archive["updated_at"] = archived_at
    write_json_atomic(path, archive)
    return entry
