"""Token-level log-probability interface for future DPO/RL training."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..tokenizer import END_TURN_ID, TickerTokenizer
from ..tokenizer.chat import render_chat


@torch.no_grad()
def response_token_logprobs(
    model,
    tokenizer: TickerTokenizer,
    prompt_messages: list[dict[str, str]],
    response_text: str,
    *,
    device: str | torch.device = "cpu",
    append_end_turn: bool = True,
) -> dict:
    """Return per-token log-probabilities of an assistant response.

    The prompt uses the same canonical template as SFT/inference with an
    open assistant generation marker. Alignment is next-token: the logprob for
    response token i is measured under the logits at position prompt_len+i-1.
    """
    device = torch.device(device)
    prompt = render_chat(prompt_messages, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response_text)
    if append_end_turn:
        response_ids = response_ids + [END_TURN_ID]
    if not response_ids:
        raise ValueError("response must encode to at least one token")
    max_len = int(model.cfg.max_seq_len)
    truncated = len(prompt_ids) + len(response_ids) > max_len
    if truncated:
        # Preserve the full response; trim oldest prompt tokens.
        keep = max(1, max_len - len(response_ids))
        prompt_ids = prompt_ids[-keep:]
    ids = prompt_ids + response_ids
    if len(ids) < 2:
        raise ValueError("combined sequence too short for next-token scoring")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)["logits"][0, :-1].float()
    logp = F.log_softmax(logits, dim=-1)
    target_positions = torch.arange(len(prompt_ids) - 1, len(ids) - 1, device=device)
    targets = torch.tensor(ids[len(prompt_ids):], dtype=torch.long, device=device)
    token_logp = logp[target_positions].gather(1, targets.unsqueeze(1)).squeeze(1)
    return {
        "prompt_tokens": len(prompt_ids),
        "response_ids": response_ids,
        "token_logprobs": [float(v) for v in token_logp.cpu()],
        "sum_logprob": float(token_logp.sum().item()),
        "mean_logprob": float(token_logp.mean().item()),
        "truncated_prompt": truncated,
    }


def sequence_logprob(model, tokenizer: TickerTokenizer, messages: list[dict[str, str]],
                     *, device: str | torch.device = "cpu") -> float:
    """Sum log-probability of all rendered chat tokens after the first token."""
    ids = tokenizer.encode(render_chat(messages, add_generation_prompt=False))
    if len(ids) < 2:
        return 0.0
    ids = ids[-int(model.cfg.max_seq_len):]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)["logits"][0, :-1].float()
    logp = F.log_softmax(logits, dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    return float(logp.gather(1, targets.unsqueeze(1)).sum().item())
