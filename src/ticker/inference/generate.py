"""Checkpoint loading and deterministic/autoregressive generation."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import ModelConfig
from ..model import TransformerLM
from ..tokenizer import END_TURN_ID, EOS_ID, TickerTokenizer


def load_model_for_inference(checkpoint_path: str | Path, device: str = "cpu",
                             tokenizer_dir: str | Path | None = None):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("model_config") or {}
    valid = {k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__}
    cfg = ModelConfig(**valid)
    cfg.validate()
    model = TransformerLM(cfg).to(device)
    state = payload["model"]
    model.load_state_dict(state, strict=True)
    model.eval()
    tok_dir = Path(tokenizer_dir) if tokenizer_dir else None
    if tok_dir is None:
        cand = Path(checkpoint_path).parent
        for p in [cand, cand / "tokenizer", Path("tokenizer")]:
            if (p / "tokenizer.json").exists():
                tok_dir = p
                break
    tokenizer = TickerTokenizer.from_pretrained(tok_dir) if tok_dir else None
    if tokenizer is not None:
        expected = payload.get("extra", {}).get("tokenizer_sha256")
        if expected and tokenizer.meta.get("tokenizer_sha256") != expected:
            raise ValueError("tokenizer hash does not match checkpoint metadata")
    return model, tokenizer, payload


@torch.no_grad()
def generate(
    model: TransformerLM,
    input_ids: list[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 0,
    stop_token_ids: set[int] | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    allow_context_truncation: bool = False,
) -> list[int]:
    """Autoregressive generation with explicit context-limit policy and EOS stopping.

    If the prompt exceeds max_seq_len, raises ValueError unless the caller
    explicitly opts into left truncation (raw-token truncation is unsafe for
    chat traces; use fit_chat_messages for conversations).
    """
    if not input_ids:
        raise ValueError("input_ids must not be empty")
    stop = set(stop_token_ids if stop_token_ids is not None else {EOS_ID, END_TURN_ID})
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    max_len = model.cfg.max_seq_len
    if len(input_ids) > max_len and not allow_context_truncation:
        raise ValueError(
            f"input length {len(input_ids)} exceeds context limit {max_len}; "
            "trim the prompt or explicitly pass allow_context_truncation=True"
        )
    tokens = list(input_ids)
    model.eval()
    for _ in range(max_new_tokens):
        ctx = tokens[-max_len:]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(x)["logits"][0, -1].float()
        if temperature <= 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / max(1e-5, temperature)
            if top_k > 0:
                k = min(top_k, logits.numel())
                thresh = torch.topk(logits, k).values[-1]
                logits = logits.masked_fill(logits < thresh, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            if 0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                keep = cumulative - sorted_probs <= top_p
                keep[0] = True
                probs = torch.zeros_like(probs)
                probs[sorted_idx[keep]] = sorted_probs[keep]
                probs = probs / probs.sum()
            next_id = int(torch.multinomial(probs.cpu(), 1, generator=gen).item())
        tokens.append(next_id)
        if next_id in stop:
            break
    return tokens
