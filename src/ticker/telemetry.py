"""Kaggle live-log telemetry emitted by training and data stages.

The Kaggle notebook cannot write to the local dashboard. Instead rank 0 prints
one-line JSON records prefixed with ``LIVE_*``; ``serving/live_sync.py`` tails
``kaggle kernels logs -f`` and rebuilds ``metrics.json`` for the Next.js
dashboard.

Protocol (one JSON object per line, flushed immediately):

- ``LIVE_RUN``    run identity for a stage (``run_id``, ``stage``, model info).
- ``LIVE_STATUS`` stage lifecycle (``status``: preparing/training/data_ready/
  done/error, ``stage``, ``run_id``).
- ``LIVE_META``   static run metadata (params, tokens, total steps, GPU, ...).
- ``LIVE_METRIC`` one history point (step, losses, lr, grad norm, tok/s, VRAM).
- ``LIVE_DONE``   final metric point for a stage; marks the live status done.

All values are JSON-safe: non-finite floats are emitted as ``null``.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

DEFAULT_MODEL_NAME = "Ticker v0"
DEFAULT_MODEL_VERSION = "ticker-v0"
PRETRAIN_STAGE = "pretrain"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sanitize_json(value: Any) -> Any:
    """Replace non-finite floats recursively so strict JSON parsers accept it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _dumps(payload: Mapping[str, Any]) -> str:
    clean = sanitize_json(dict(payload))
    return json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _emit(kind: str, payload: Mapping[str, Any]) -> None:
    print(f"{kind} {_dumps(payload)}", flush=True)


def emit_run(
    *,
    run_id: str,
    stage: str,
    model: str = DEFAULT_MODEL_NAME,
    model_version: str = DEFAULT_MODEL_VERSION,
    git_sha: str = "",
    **extra: Any,
) -> None:
    payload = {
        "run_id": run_id,
        "stage": stage,
        "model": model,
        "model_version": model_version,
        "git_sha": git_sha,
        "emitted_utc": utc_now(),
    }
    payload.update(extra)
    _emit("LIVE_RUN", payload)


def emit_status(
    *,
    run_id: str,
    stage: str,
    status: str,
    model: str = DEFAULT_MODEL_NAME,
    model_version: str = DEFAULT_MODEL_VERSION,
    **extra: Any,
) -> None:
    payload = {
        "run_id": run_id,
        "stage": stage,
        "status": status,
        "model": model,
        "model_version": model_version,
        "emitted_utc": utc_now(),
    }
    payload.update(extra)
    _emit("LIVE_STATUS", payload)


def emit_meta(
    *,
    run_id: str,
    stage: str,
    model: str = DEFAULT_MODEL_NAME,
    model_version: str = DEFAULT_MODEL_VERSION,
    **meta: Any,
) -> None:
    payload = {
        "run_id": run_id,
        "stage": stage,
        "model": model,
        "model_version": model_version,
    }
    payload.update(meta)
    _emit("LIVE_META", payload)


def emit_metric(metric: Mapping[str, Any]) -> None:
    _emit("LIVE_METRIC", metric)


def emit_done(metric: Mapping[str, Any]) -> None:
    _emit("LIVE_DONE", metric)


def read_git_sha(root: str | Path | None = None) -> str:
    env = os.environ.get("TICKER_GIT_SHA", "").strip()
    if env:
        return env
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    for candidate in (Path("build_info.json"), root / "build_info.json"):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                sha = str(data.get("git_sha", "")).strip()
                if sha:
                    return sha
            except Exception:
                pass
    return ""


def short_fingerprint(value: str | None, length: int = 16) -> str:
    value = str(value or "").strip()
    return value[:length] if value else ""


def stage_meta(
    *,
    run_id: str,
    stage: str,
    model: str = DEFAULT_MODEL_NAME,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> dict[str, Any]:
    return {
        "model": model,
        "model_version": model_version,
        "run_id": run_id,
        "stage": stage,
    }


def begin_stage(
    *,
    run_id: str,
    stage: str,
    status: str = "preparing",
    model: str = DEFAULT_MODEL_NAME,
    model_version: str = DEFAULT_MODEL_VERSION,
    emit_metadata: bool = True,
    git_sha: str | None = None,
    **meta: Any,
) -> None:
    """Emit run/status/meta lines for a pipeline stage."""
    sha = read_git_sha() if git_sha is None else git_sha
    emit_run(run_id=run_id, stage=stage, model=model,
             model_version=model_version, git_sha=sha)
    emit_status(run_id=run_id, stage=stage, status=status,
                model=model, model_version=model_version)
    if emit_metadata:
        payload = dict(meta)
        payload.setdefault("git_sha", sha[:12] if sha else "")
        emit_meta(run_id=run_id, stage=stage, model=model,
                  model_version=model_version, **payload)


def pretrain_meta(
    *,
    run_id: str,
    model: str,
    model_version: str,
    n_params: int,
    total_tokens: int,
    total_steps: int,
    grad_clip: float,
    git_sha: str,
    dataset_fingerprint: str,
    tokenizer_fingerprint: str,
    gpu: str,
    gpu_count: int,
    ce_backend: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "model_version": model_version,
        "run_id": run_id,
        "stage": PRETRAIN_STAGE,
        "n_params": int(n_params),
        "total_steps": int(total_steps),
        "n_tokens": int(total_tokens),
        "train_tokens": int(total_tokens),
        "tokens_total": int(total_tokens),
        "grad_clip": float(grad_clip),
        "git_sha": git_sha[:12] if git_sha else "",
        "dataset_fingerprint": dataset_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "gpu": gpu,
        "gpu_count": int(gpu_count),
        "ce_backend": ce_backend,
    }
    if extra:
        for key, value in extra.items():
            if value is not None and key not in payload:
                payload[key] = value
    return payload


def live_metric_from_train_record(
    record: Mapping[str, Any],
    *,
    total_steps: int,
) -> dict[str, Any]:
    """Map a pretraining train_step JSONL record to a dashboard metric."""
    tokens_applied = int(record.get("tokens_applied", 0) or 0)
    total_tokens = int(record.get("total_tokens", 0) or 0)
    metric: dict[str, Any] = {
        "step": int(record.get("step", 0) or 0),
        "total_steps": int(total_steps),
        "stage": PRETRAIN_STAGE,
        "train_loss": record.get("loss"),
        "lr": record.get("lr"),
        "grad_norm": record.get("grad_norm"),
        "grad_scale": record.get("grad_scale"),
        "step_time": record.get("step_time_sec"),
        "tokens_per_sec": record.get("tokens_per_sec"),
        "tokens_per_sec_per_gpu": record.get("tokens_per_sec_per_gpu"),
        "fwd_bwd_sec": record.get("fwd_bwd_sec"),
        "data_wait_sec": record.get("data_wait_sec"),
        "tokens_seen": tokens_applied,
        "tokens_remaining": max(0, total_tokens - tokens_applied),
        "tokens_total": total_tokens,
        "attempted_tokens": record.get("attempted_tokens"),
        "gpu_mem_gb": record.get("peak_mem_gib"),
        "gpu_utilization_pct": record.get("gpu_utilization_pct"),
        "mixture_tokens": record.get("mixture_tokens"),
        "elapsed_sec": record.get("elapsed_sec"),
        "tokens_per_step": total_tokens / max(1, int(total_steps))
        if total_tokens and total_steps else None,
    }
    gpu_all = record.get("gpu_mem_gb_all")
    if isinstance(gpu_all, (list, tuple)) and gpu_all:
        metric["gpu_mem_gb_all"] = [float(v) for v in gpu_all]
    return {k: v for k, v in metric.items() if v is not None or k in ("train_loss",)}


def _weighted_category_loss(
    eval_record: Mapping[str, Any],
    categories: Iterable[str],
) -> float | None:
    """Token-weighted aggregate of ``val_loss/<category>`` values."""
    loss_sum = 0.0
    weight_sum = 0.0
    simple_values: list[float] = []
    for category in categories:
        loss = eval_record.get(f"val_loss/{category}")
        if not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
            continue
        loss = float(loss)
        weight = eval_record.get(f"val_tokens/{category}")
        if isinstance(weight, (int, float)) and float(weight) > 0:
            loss_sum += loss * float(weight)
            weight_sum += float(weight)
        else:
            simple_values.append(loss)
    if weight_sum > 0:
        return loss_sum / weight_sum
    if simple_values:
        return sum(simple_values) / len(simple_values)
    return None


def apply_eval_to_live_metric(
    metric: Mapping[str, Any],
    eval_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge a val/eval record into a live metric (same step updates)."""
    out = dict(metric)
    if eval_record.get("step") is not None:
        out["step"] = int(eval_record["step"])
    if eval_record.get("tokens_applied") is not None:
        out["tokens_seen"] = int(eval_record["tokens_applied"])
    out["val_loss"] = eval_record.get("val_loss")
    out["val_tokens"] = eval_record.get("val_tokens")
    out["val_batches_per_rank"] = eval_record.get("val_batches_per_rank")
    category_losses: dict[str, float] = {}
    for key, value in eval_record.items():
        if not key.startswith("val_loss/"):
            continue
        category = key.split("/", 1)[1]
        out[f"val_loss_{category}"] = value
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            category_losses[category] = float(value)

    # The dashboard's legacy chart has chat/prose lanes. The fresh corpus does
    # not contain a separate chat validation set during pretraining, so map
    # the closest domain groups while retaining all six raw category fields.
    prose = _weighted_category_loss(
        eval_record,
        ("general_web", "educational_web", "technical_reference"),
    )
    chat_like = _weighted_category_loss(
        eval_record,
        ("synthetic_education", "educational_web"),
    )
    if prose is not None:
        out["val_loss_prose"] = prose
    if chat_like is not None:
        out["val_loss_chat"] = chat_like
    return out


def stage_progress_metric(
    *,
    step: int,
    total_steps: int,
    tokens_seen: int | None = None,
    tokens_total: int | None = None,
    status: str = "preparing",
    stage: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a metric-shaped progress point for non-training pipeline stages."""
    metric: dict[str, Any] = {
        "step": int(step),
        "total_steps": int(total_steps),
        "stage": stage,
        "status": status,
        "train_loss": None,
        "tokens_seen": tokens_seen,
        "tokens_total": tokens_total,
    }
    if tokens_seen is not None and tokens_total:
        metric["tokens_remaining"] = max(0, int(tokens_total) - int(tokens_seen))
    metric.update(extra)
    return {k: v for k, v in metric.items() if v is not None or k in ("train_loss",)}


def read_jsonl_tail_records(path: str | Path, *, limit: int = 200) -> list[dict[str, Any]]:
    """Read recent JSONL records (used to seed resumed live dashboards)."""
    p = Path(path)
    if not p.exists():
        return []
    lines: list[str] = []
    try:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    lines.append(line)
                    if len(lines) > max(1, limit) * 4:
                        lines = lines[-max(1, limit) * 4:]
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def iter_live_records_from_text(text: str) -> Iterable[tuple[str, dict[str, Any]]]:
    """Parse LIVE_* lines from a log blob (used by tests and replay tools)."""
    for raw in text.splitlines():
        line = raw.strip()
        for kind in ("LIVE_RUN", "LIVE_STATUS", "LIVE_META", "LIVE_METRIC", "LIVE_DONE"):
            prefix = kind + " "
            if line.startswith(prefix):
                try:
                    payload = json.loads(line[len(prefix):])
                except Exception:
                    break
                if isinstance(payload, dict):
                    yield kind, payload
                break
