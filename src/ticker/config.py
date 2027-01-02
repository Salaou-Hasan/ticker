"""Typed configuration loading for model, data, pretraining, and SFT configs."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    name: str = "ticker-v0"
    architecture: str = "dense_decoder_gqa_swiglu_rope_rmsnorm"
    ffn_type: str = "swiglu"
    norm: str = "rmsnorm"
    qk_norm: bool = False
    moe: bool = False
    mlp_bias: bool = False
    rmsnorm: bool = True
    vocab_size: int = 32768
    max_seq_len: int = 4096
    n_layers: int = 20
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 2048
    norm_eps: float = 1e-6
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    bias: bool = False
    dropout: float = 0.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    init_std: float = 0.02
    output_init_std: float = 0.02
    residual_init_scaled: bool = True

    def validate(self) -> None:
        if self.vocab_size != 32768:
            raise ConfigError("baseline vocab_size must be 32768")
        if self.max_seq_len != 4096:
            raise ConfigError("baseline max_seq_len must be 4096")
        if self.n_layers != 20 or self.d_model != 768:
            raise ConfigError("baseline requires 20 layers and d_model=768")
        if self.n_heads != 12 or self.n_kv_heads != 4 or self.head_dim != 64:
            raise ConfigError("baseline requires 12 query heads, 4 KV heads, head_dim 64")
        if self.n_heads % self.n_kv_heads:
            raise ConfigError("n_heads must be divisible by n_kv_heads")
        if self.n_heads * self.head_dim != self.d_model:
            raise ConfigError("n_heads * head_dim must equal d_model")
        if self.ffn_hidden != 2048:
            raise ConfigError("baseline requires ffn_hidden=2048")
        if not self.tie_embeddings:
            raise ConfigError("baseline requires tied embeddings")
        if self.bias:
            raise ConfigError("baseline disables all linear biases")
        if self.ffn_type != "swiglu" or self.norm != "rmsnorm":
            raise ConfigError("baseline requires SwiGLU and RMSNorm")
        if self.qk_norm or self.moe or self.mlp_bias or not self.rmsnorm:
            raise ConfigError("baseline disables QK-norm, MoE, and MLP bias")
        if self.dropout != 0.0 or self.attention_dropout != 0.0 or self.residual_dropout != 0.0:
            raise ConfigError("baseline dropout must be 0.0")


def _construct(cls, raw: dict[str, Any], *, strict: bool = True):
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if strict and unknown:
        raise ConfigError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    cfg = _construct(ModelConfig, load_yaml(path))
    cfg.validate()
    return cfg


def model_config_to_dict(cfg: ModelConfig) -> dict[str, Any]:
    return {f.name: getattr(cfg, f.name) for f in fields(cfg)}


@dataclass(frozen=True)
class DataConfig:
    language: str = "en"
    vocab_size: int = 32768
    sequence_length: int = 4096
    target_tokens: int = 1_200_000_000
    tokenizer_train_sample_tokens: int = 200_000_000
    language_confidence_threshold: float = 0.90
    min_doc_chars: int = 64
    min_doc_tokens: int = 32
    max_doc_chars: int = 200_000
    validation_tokens: int = 12_000_000
    test_tokens: int = 12_000_000


def load_data_config(path: str | Path) -> tuple[DataConfig, list[dict[str, Any]]]:
    raw = load_yaml(path)
    cfg = _construct(DataConfig, raw, strict=False)
    cats = []
    for name, entry in raw.get("categories", {}).items():
        cats.append({"name": name, **entry})
    total = sum(c["target_tokens"] for c in cats)
    if total != cfg.target_tokens:
        raise ConfigError(f"category targets sum to {total}, expected {cfg.target_tokens}")
    if abs(sum(c["share"] for c in cats) - 1.0) > 1e-9:
        raise ConfigError("category shares must sum to 1.0")
    return cfg, cats
