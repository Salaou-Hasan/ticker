"""Pre-RMSNorm dense decoder block: GQA attention + SwiGLU."""
from __future__ import annotations

import torch
from torch import nn

from .attention import CausalGQA
from .mlp import SwiGLU
from .norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ffn_hidden: int,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        residual_dropout: float = 0.0,
        bias: bool = False,
        attention_backend: str = "auto",
    ):
        super().__init__()
        self.attn_norm = RMSNorm(d_model, norm_eps)
        self.attn = CausalGQA(
            d_model, n_heads, n_kv_heads, head_dim, bias=bias,
            dropout=attention_dropout, attention_backend=attention_backend,
        )
        self.ffn_norm = RMSNorm(d_model, norm_eps)
        self.ffn = SwiGLU(d_model, ffn_hidden, bias=bias)
        self.residual_dropout = residual_dropout
        self.drop = nn.Dropout(residual_dropout) if residual_dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = x + self.drop(self.attn(self.attn_norm(x), cos, sin))
        y = h + self.drop(self.ffn(self.ffn_norm(h)))
        return y
