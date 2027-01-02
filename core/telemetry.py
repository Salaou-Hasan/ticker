"""Telemetry payload builders and atomic JSON writes for serving."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any


def sanitize_json(value: Any) -> Any:
    """Replace non-finite floats with ``None`` recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Write JSON via a unique temporary file in the same directory + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    data = json.dumps(sanitize_json(payload), ensure_ascii=False, separators=(",", ":"))
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, target)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def build_run_payload(
    meta: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    best_val: float | None = None,
    samples: Any = None,
    *,
    latest: dict[str, Any] | None = None,
    status: str | None = None,
    step: int | float | None = None,
) -> dict[str, Any]:
    """Assemble the ``/metrics`` payload consumed by the Next.js dashboard."""
    meta = dict(meta or {})
    hist = list(history or [])
    selected_latest = latest if latest is not None else (hist[-1] if hist else None)
    if not isinstance(selected_latest, dict):
        selected_latest = None
    if step is None:
        step = selected_latest.get("step") if selected_latest else meta.get("step")
    if status is None:
        status = state_status = meta.get("status")
        if not state_status:
            status = "training" if hist else "preparing"
    tokens_seen = None
    if selected_latest is not None:
        tokens_seen = selected_latest.get("tokens_seen")
    if tokens_seen is None:
        tokens_seen = meta.get("tokens_seen")
    tokens_total = meta.get("tokens_total")
    if tokens_total is None:
        tokens_total = meta.get("n_tokens")
    if tokens_total is None and selected_latest is not None:
        tokens_total = selected_latest.get("tokens_total")
    tokens_remaining = None
    if selected_latest is not None:
        tokens_remaining = selected_latest.get("tokens_remaining")
    if tokens_remaining is None:
        tokens_remaining = meta.get("tokens_remaining")
    if tokens_remaining is None and tokens_seen is not None and tokens_total is not None:
        try:
            tokens_remaining = max(0, int(tokens_total) - int(tokens_seen))
        except (TypeError, ValueError):
            tokens_remaining = None
    total_steps = meta.get("total_steps")
    if total_steps is None and selected_latest is not None:
        total_steps = selected_latest.get("total_steps")
    payload = {
        "status": status,
        "model": meta.get("model") or "Ticker",
        "model_version": meta.get("model_version"),
        "run_id": meta.get("run_id"),
        "stage": meta.get("stage"),
        "latest": selected_latest,
        "history": hist,
        "best_val": best_val,
        "samples": samples,
        "n_params": meta.get("n_params"),
        "gpu": meta.get("gpu"),
        "gpu_count": meta.get("gpu_count"),
        "tokens_seen": tokens_seen,
        "tokens_total": tokens_total,
        "tokens_remaining": tokens_remaining,
        "total_steps": total_steps,
        "step": step,
        "grad_clip": meta.get("grad_clip"),
        "git_sha": meta.get("git_sha"),
        "dataset_fingerprint": meta.get("dataset_fingerprint"),
        "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
    }
    return sanitize_json(payload)
