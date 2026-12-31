"""Shared run telemetry: one payload schema, one atomic writer, one archive upsert.

The trainer, live log bridge and history archive all emit the same run payload
shape. Keeping it here means a new field is added once and every reader
(dashboard included) sees the same keys.
"""
import json
import math
import os
import threading
import time

STAGE_LABELS = {
    "pretrain_512": "Pretrain 512",
    "pretrain_1024": "Pretrain 1024",
    "pretrain_cont": "Pretrain cont (1B)",
    "sft": "SFT",
}

_ARCHIVE_SOURCE = "live_sync archive"
_tmp_counter = 0
_tmp_lock = threading.Lock()


def _next_tmp(path):
    global _tmp_counter
    with _tmp_lock:
        _tmp_counter += 1
        n = _tmp_counter
    return f"{path}.{os.getpid()}.{threading.get_ident()}.{n}.tmp"


def write_text_atomic(path, text):
    """Write a text file atomically, tolerating Windows reader locks."""
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = _next_tmp(path)
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    # Windows denies os.replace while another reader has the file open.
    # Retry long enough for a polling reader to close its handle, and never
    # rewrite the live file in place (that exposes partial JSON to readers).
    delay = 0.005
    last_err = None
    for _ in range(200):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:
            last_err = e
            time.sleep(delay)
            delay = min(0.05, delay * 1.5)
        except OSError as e:
            last_err = e
            time.sleep(delay)
            delay = min(0.05, delay * 1.5)
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise last_err if last_err else OSError(f"could not replace {path}")


def sanitize_json(value):
    """Convert non-finite floats to None so output is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    return value


def write_json_atomic(path, payload, ensure_ascii=True):
    payload = sanitize_json(payload)
    text = json.dumps(
        payload,
        separators=(",", ":"),
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )
    write_text_atomic(path, text)


def build_run_payload(meta, history, best_val, samples, latest=None, status="training", step=None):
    """Build the live dashboard payload shared by trainer and log bridge."""
    meta = meta or {}
    history = list(history or [])
    if step is None:
        step = latest.get("step") if latest else meta.get("step")
    return {
        "status": status,
        "model": meta.get("model", "Ticker"),
        "model_version": meta.get("model_version"),
        "run_id": meta.get("run_id"),
        "stage": meta.get("stage"),
        "latest": latest,
        "history": history,
        "best_val": best_val,
        "n_params": meta.get("n_params"),
        "step": step,
        "total_steps": meta.get("total_steps"),
        "n_tokens": meta.get("n_tokens"),
        "train_tokens": meta.get("train_tokens"),
        "val_tokens": meta.get("val_tokens"),
        "tokens_seen": (latest.get("tokens_seen") if latest else meta.get("tokens_seen")),
        "tokens_total": meta.get("tokens_total"),
        "tokens_remaining": (latest.get("tokens_remaining") if latest else meta.get("tokens_remaining")),
        "grad_clip": meta.get("grad_clip"),
        "git_sha": meta.get("git_sha"),
        "dataset_fingerprint": meta.get("dataset_fingerprint"),
        "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
        "samples": samples,
        "gpu": meta.get("gpu"),
        "gpu_count": meta.get("gpu_count"),
    }


def build_archive_run(
    meta,
    history,
    best_val,
    samples,
    latest=None,
    status="done",
    run_id=None,
    note=None,
    source=_ARCHIVE_SOURCE,
    label=None,
):
    """Extend a run payload with archive metadata for history.json."""
    meta = meta or {}
    history = list(history or [])
    if latest is None and history:
        latest = history[-1]
    run = build_run_payload(meta, history, best_val, samples, latest=latest, status=status)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stage = meta.get("stage")
    if run_id is None:
        run_id = f"{stage or 'run'}-{run.get('step') or 0}"
    if label is None:
        label = STAGE_LABELS.get(stage, stage or "Run")
    return {
        "id": run_id,
        "label": label,
        "note": note,
        "source": source,
        "archived_at": now,
        **run,
    }
