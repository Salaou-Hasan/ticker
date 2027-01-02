"""AdamW optimizer construction and token-based LR schedule."""
from __future__ import annotations

import math


def build_optimizer(model, cfg: dict):
    import torch
    opt_cfg = cfg.get("optimizer", cfg)
    weight_decay = float(opt_cfg.get("weight_decay", 0.1))
    groups = model.param_groups(weight_decay=weight_decay)
    return torch.optim.AdamW(
        groups,
        lr=float(opt_cfg.get("lr", 3e-4)),
        betas=tuple(opt_cfg.get("betas", (0.9, 0.95))),
        eps=float(opt_cfg.get("eps", 1e-8)),
        weight_decay=weight_decay,
        foreach=True,
    )


def lr_at_tokens(tokens: int, total_tokens: int, peak_lr: float, warmup_fraction: float = 0.02,
                 min_lr_ratio: float = 0.1) -> float:
    if total_tokens <= 0:
        return peak_lr
    progress = min(1.0, max(0.0, tokens / total_tokens))
    if progress < warmup_fraction and warmup_fraction > 0:
        return peak_lr * (progress / warmup_fraction)
    decay_span = max(1e-9, 1.0 - warmup_fraction)
    t = min(1.0, max(0.0, (progress - warmup_fraction) / decay_span))
    min_lr = peak_lr * min_lr_ratio
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def set_lr(optimizer, lr: float) -> float:
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr
