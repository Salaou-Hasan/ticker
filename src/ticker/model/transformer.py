"""Dense causal Transformer LM (Architecture A)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from .block import TransformerBlock
from .norm import RMSNorm
from .rope import build_rope_cache


class TransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig, attention_backend: str = "auto"):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.attention_backend = attention_backend
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                head_dim=cfg.head_dim, ffn_hidden=cfg.ffn_hidden, norm_eps=cfg.norm_eps,
                dropout=cfg.dropout, attention_dropout=cfg.attention_dropout,
                residual_dropout=cfg.residual_dropout, bias=cfg.bias,
                attention_backend=attention_backend,
            )
            for _ in range(cfg.n_layers)
        ])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        rope_cos, rope_sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers) for stable init.
        if cfg.residual_init_scaled:
            scale = 1.0 / math.sqrt(2 * cfg.n_layers)
            for layer in self.blocks:
                nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=cfg.init_std * scale)
                nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=cfg.init_std * scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B, T]")
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(input_ids)
        cos, sin = self.rope_cos[:t], self.rope_sin[:t]
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)
        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            # FP32 cross entropy over all non-ignored next-token targets.
            n_valid = (labels != -100).sum()
            flat_logits = logits.float().reshape(-1, logits.size(-1))
            flat_labels = labels.reshape(-1)
            if n_valid.item() > 0:
                loss_sum = F.cross_entropy(
                    flat_logits, flat_labels, ignore_index=-100, reduction="sum",
                )
            else:
                # Zero-loss path keeps DDP graphs valid when a rank has only dummy/padded blocks.
                loss_sum = flat_logits.sum() * 0.0
            n_tokens = n_valid.clamp_min(1)
            out["loss_sum"] = loss_sum
            out["loss"] = loss_sum / n_tokens
            out["n_tokens"] = n_valid.float()
        if not return_logits:
            out.pop("logits", None)
        return out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """AdamW parameter groups: no decay for norms/embeddings; tied weight once."""
        decay, no_decay = [], []
        seen: set[int] = set()

        def add(param: nn.Parameter, apply_decay: bool) -> None:
            if param.requires_grad is False or id(param) in seen:
                return
            seen.add(id(param))
            (decay if apply_decay else no_decay).append(param)

        for name, p in self.named_parameters():
            if "norm" in name or name.endswith(".weight") and p.ndim == 1:
                add(p, False)
            elif name in ("tok_emb.weight", "lm_head.weight"):
                # Tied embedding matrix is decayed once; lm_head shares the same object.
                add(p, True)
            elif p.ndim >= 2:
                add(p, True)
            else:
                add(p, False)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups


def parameter_breakdown(model: TransformerLM) -> dict[str, int | float]:
    cfg = model.cfg
    attn = cfg.n_layers * (cfg.d_model * cfg.n_heads * cfg.head_dim
                           + 2 * cfg.d_model * cfg.n_kv_heads * cfg.head_dim
                           + cfg.n_heads * cfg.head_dim * cfg.d_model)
    ffn = cfg.n_layers * (cfg.d_model * cfg.ffn_hidden * 2 + cfg.ffn_hidden * cfg.d_model)
    norms = cfg.n_layers * 2 * cfg.d_model + cfg.d_model
    emb = cfg.vocab_size * cfg.d_model
    expected = attn + ffn + norms + emb
    actual = model.num_parameters()
    return {
        "attention": attn,
        "ffn": ffn,
        "norms": norms,
        "embeddings_tied": emb,
        "expected_total": expected,
        "actual_total": actual,
        "matches": int(expected == actual),
    }
