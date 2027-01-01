"""Tensor helpers for the V23 GRPO update.

The trainer is responsible for constructing prompt/completion batches and
calling the model. These functions keep the PPO clipping, KL approximation, and
masked reduction logic small and unit-testable.
"""

from __future__ import annotations

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def sequence_token_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return log p(token_t | tokens[:t]) for positions 1..T-1.

    Output shape is ``[batch, T-1]`` and aligns with ``token_ids[:, 1:]``.
    """
    if logits.size(1) < 2:
        return logits.new_zeros((logits.size(0), 0))
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = token_ids[:, 1:].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


def completion_mask_for_positions(completion_mask: torch.Tensor) -> torch.Tensor:
    """Shift a token-aligned completion mask to next-token prediction positions.

    If ``completion_mask`` marks generated tokens at positions ``1..T``, the
    loss predicts them from positions ``0..T-1``. The returned mask has length
    ``T-1`` and marks the prediction position for each generated token.
    """
    if completion_mask.dim() != 2:
        raise ValueError("completion_mask must be [batch, seq]")
    return completion_mask[:, 1:].to(dtype=torch.float32)


def clipped_policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float = 0.2,
) -> torch.Tensor:
    """PPO-style clipped policy-gradient loss (minimized)."""
    log_ratio = new_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    adv = advantages.to(dtype=new_logprobs.dtype)
    while adv.dim() < ratio.dim():
        adv = adv.unsqueeze(-1)

    unclipped = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    clipped = clipped_ratio * adv
    # PPO maximizes the pessimistic lower bound; minimizing its negative gives
    # the standard clipped objective.
    per_token = -torch.minimum(unclipped, clipped)
    return masked_mean(per_token, mask)


def approximate_kl(
    new_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Non-negative sampled-token KL estimator (Schulman k3)."""
    log_ratio = new_logprobs - reference_logprobs
    # r = p_ref / p_new = exp(ref - new) = exp(-log_ratio)
    ratio_ref_over_new = torch.exp(-log_ratio)
    kl = ratio_ref_over_new - 1.0 + log_ratio
    return masked_mean(kl, mask)


def entropy_from_logits(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean token entropy over next-token prediction positions."""
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    if mask is None:
        return entropy.mean()
    position_mask = completion_mask_for_positions(mask)
    return masked_mean(entropy, position_mask)
