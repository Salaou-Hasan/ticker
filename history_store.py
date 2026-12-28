"""Persist completed training runs to the dashboard history archive.

The live dashboard only shows the current stage. The history page reads a
separate static snapshot (dashboard/public/history.json) so old runs remain
viewable without depending on the live metrics feed.
"""
import json
import os
import time

STAGE_LABELS = {
    "pretrain_512": "Pretrain 512",
    "pretrain_1024": "Pretrain 1024",
    "pretrain_cont": "Pretrain cont (1B)",
    "sft": "SFT",
}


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
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    data = json.dumps(archive, separators=(",", ":"), ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
    # Windows denies os.replace while another reader has the file open.
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)
    with open(path, "w", encoding="utf-8") as f:
        f.write(data)
    try:
        os.remove(tmp)
    except OSError:
        pass


def build_run(meta, history, best_val, samples, latest=None, status="done", run_id=None, note=None):
    meta = meta or {}
    history = list(history or [])
    latest = latest or (history[-1] if history else None)
    step = latest.get("step") if latest else meta.get("step")
    stage = meta.get("stage")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if run_id is None:
        run_id = f"{stage or 'run'}-{step or 0}"
    return {
        "id": run_id,
        "label": STAGE_LABELS.get(stage, stage or "Run"),
        "note": note,
        "source": "live_sync archive",
        "archived_at": now,
        "status": status,
        "model": meta.get("model", "Ticker"),
        "model_version": meta.get("model_version"),
        "stage": stage,
        "latest": latest,
        "history": history,
        "best_val": best_val,
        "n_params": meta.get("n_params"),
        "step": step,
        "total_steps": meta.get("total_steps"),
        "n_tokens": meta.get("n_tokens"),
        "train_tokens": meta.get("train_tokens"),
        "val_tokens": meta.get("val_tokens"),
        "tokens_seen": latest.get("tokens_seen") if latest else None,
        "tokens_total": meta.get("tokens_total"),
        "tokens_remaining": latest.get("tokens_remaining") if latest else None,
        "grad_clip": meta.get("grad_clip"),
        "git_sha": meta.get("git_sha"),
        "dataset_fingerprint": meta.get("dataset_fingerprint"),
        "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
        "samples": samples,
        "gpu": meta.get("gpu"),
        "gpu_count": meta.get("gpu_count"),
    }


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
