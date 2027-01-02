"""RMSNorm with FP32 variance reduction (pre-normalization)."""
from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance in FP32 for stability under FP16 autocast.
        x32 = x.float()
        var = x32.pow(2).mean(dim=-1, keepdim=True)
        out = x32 * torch.rsqrt(var + self.eps)
        return (out.to(dtype=x.dtype)) * self.weight
