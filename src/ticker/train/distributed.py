"""DDP / process-group helpers and hardware summary."""
from __future__ import annotations

import os
import platform
import random
import subprocess

import numpy as np
import torch
import torch.distributed as dist


def setup_distributed(backend: str | None = None) -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if backend is None:
        backend = "nccl" if use_cuda and world > 1 else ("gloo" if world > 1 else "gloo")
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, world, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def barrier() -> None:
    if is_dist():
        dist.barrier()


def all_reduce_sum(value: float, device: torch.device) -> float:
    if not is_dist():
        return float(value)
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def all_reduce_max(value: float, device: torch.device) -> float:
    if not is_dist():
        return float(value)
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def seed_everything(seed: int, rank: int = 0) -> None:
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def hardware_summary() -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [],
        "nccl_available": dist.is_nccl_available(),
    }
    for i in range(info["device_count"]):
        p = torch.cuda.get_device_properties(i)
        info["devices"].append({
            "name": p.name, "capability": f"{p.major}.{p.minor}",
            "memory_gib": round(p.total_memory / 1024 ** 3, 2),
        })
    return info


def cuda_grad_checks() -> dict:
    """Small diagnostic for T4: cuda tensor, autocast, GradScaler."""
    if not torch.cuda.is_available():
        return {"ok": False, "reason": "cuda unavailable"}
    try:
        dev = torch.device("cuda")
        model = torch.nn.Linear(64, 64).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        x = torch.randn(4, 64, device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(x).float().pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return {"ok": torch.isfinite(loss).item(), "loss": float(loss.item())}
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}
