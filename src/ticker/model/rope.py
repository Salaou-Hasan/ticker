"""Rotary position embeddings (adjacent even/odd pairs, Llama-style frequency table)."""
from __future__ import annotations

import torch


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos/sin of shape [seq_len, head_dim] for even/odd pair rotation."""
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE")
    half = head_dim // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    # Adjacent even/odd pairs share the same angle: [f0, f0, f1, f1, ...].
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent pairs (x_even, x_odd) -> (-x_odd, x_even)."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x with shape [B, H, T, D] and cos/sin [T, D]."""
    t = x.shape[-2]
    c = cos[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    # rotate_half expects [..., even, odd] ordering; output interleaves [-odd, even].
    return x * c + rotate_half(x) * s
