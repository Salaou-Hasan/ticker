"""Persist completed training runs to the dashboard history archive.

The live dashboard only shows the current stage. The history page reads a
separate static snapshot (dashboard/public/history.json) so old runs remain
viewable without depending on the live metrics feed.
"""
import json
import os
import time

from telemetry import STAGE_LABELS, build_archive_run, write_json_atomic


def _empty_archive():
    return {"version": 1, "updated_at": None, "runs": []}


def load_archive(path):
    path = os.fspath(path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("runs"), list):
            return data
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    return _empty_archive()


def save_archive(path, archive):
    write_json_atomic(path, archive, ensure_ascii=False)


def build_run(meta, history, best_val, samples, latest=None, status="done", run_id=None, note=None):
    return build_archive_run(
        meta, history, best_val, samples,
        latest=latest, status=status, run_id=run_id, note=note,
    )


def archive_run(path, meta, history, best_val, samples, latest=None, status="done", run_id=None, note=None):
    """Upsert a completed run by (stage, step, final loss) to avoid reconnect duplicates."""
    archive = load_archive(path)
    run = build_run(meta, history, best_val, samples, latest=latest, status=status, run_id=run_id, note=note)
    existing_idx = None
    for i, old in enumerate(archive["runs"]):
        if not isinstance(old, dict):
            continue
        if old.get("id") == run["id"] and run_id is not None:
            existing_idx = i
            break
        same_stage = old.get("stage") == run.get("stage")
        same_step = old.get("step") == run.get("step")
        same_source = old.get("source") == run.get("source")
        old_loss = (old.get("latest") or {}).get("train_loss")
        new_loss = (run.get("latest") or {}).get("train_loss")
        same_loss = old_loss == new_loss
        if same_stage and same_step and same_source and same_loss:
            existing_idx = i
            break
    if existing_idx is not None:
        run["id"] = archive["runs"][existing_idx].get("id") or run["id"]
        run["archived_at"] = archive["runs"][existing_idx].get("archived_at") or run["archived_at"]
        archive["runs"][existing_idx] = run
    else:
        # A stage rerun can produce the same step/loss only if deterministic;
        # give it a distinct id so run tabs stay selectable.
        if any(isinstance(r, dict) and r.get("id") == run["id"] for r in archive["runs"]):
            run["id"] = f"{run['id']}-{int(time.time())}"
        archive["runs"].append(run)
    archive["version"] = archive.get("version") or 1
    archive["updated_at"] = run["archived_at"]
    save_archive(path, archive)
    return run
