"""Complete resumable checkpoint save/load with atomic replace and verification."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ..config import model_config_to_dict


def _rng_states() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def _set_rng_states(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        cuda_states = state["cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def _gather_rng_states(rank: int, world: int) -> dict[int, Any]:
    local = _rng_states()
    if world <= 1 or not dist.is_initialized():
        return {rank: local}
    gathered = [None for _ in range(world)]
    dist.all_gather_object(gathered, local)
    return {i: s for i, s in enumerate(gathered)}


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    scaler,
    tokens_applied: int,
    global_step: int,
    attempted_tokens: int,
    model_cfg: dict,
    train_cfg: dict,
    sampler_state: dict,
    rank: int,
    world: int,
    extra: dict[str, Any] | None = None,
    verify_load: bool = True,
) -> Path:
    """All ranks call this; RNG states are gathered and rank 0 writes atomically."""
    path = Path(path)
    rng_states = _gather_rng_states(rank, world)
    if rank != 0:
        if world > 1 and dist.is_initialized():
            dist.barrier()
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "tokens_applied": int(tokens_applied),
        "attempted_tokens": int(attempted_tokens),
        "global_step": int(global_step),
        "model_config": model_cfg,
        "train_config": train_cfg,
        "sampler_state": sampler_state,
        "rng_states": rng_states,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    # Verify loadability before replacing the canonical path.
    if verify_load:
        check = torch.load(tmp, map_location="cpu", weights_only=False)
        if check.get("tokens_applied") != int(tokens_applied):
            raise RuntimeError("checkpoint verification failed: token count mismatch")
        del check
    os.replace(tmp, path)
    if world > 1 and dist.is_initialized():
        dist.barrier()
    return path


def load_checkpoint(path: str | Path, *, model, optimizer=None, scaler=None,
                    rank: int = 0, world: int = 1, map_location="cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    m = model.module if hasattr(model, "module") else model
    m.load_state_dict(payload["model"], strict=True)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    rngs = payload.get("rng_states", {})
    if rank in rngs:
        _set_rng_states(rngs[rank])
    elif str(rank) in rngs:
        _set_rng_states(rngs[str(rank)])
    return payload


def write_jsonl(path: str | Path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
