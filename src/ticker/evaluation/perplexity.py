"""Held-out loss/perplexity evaluation on packed token streams."""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.distributed as dist

from ..data.tokenized import PackedTokenDataset
from ..train.data_loader import collate_blocks


def _reduce_sum(value: float, device: torch.device) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return float(value)
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


@torch.no_grad()
def evaluate_perplexity(
    model,
    dataset: PackedTokenDataset,
    device: str | torch.device = "cpu",
    *,
    max_batches: int | None = None,
    use_amp: bool = False,
    rank: int = 0,
    world: int = 1,
    tokens_per_category_limit: int | None = None,
) -> dict:
    """Compute token-weighted cross-entropy and perplexity per category/overall.

    `max_batches` limits the number of blocks evaluated per category per rank.
    All non-padding target positions are counted exactly.
    """
    device = torch.device(device)
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    cats = sorted({b["cat"] for b in dataset.blocks})
    by_cat: dict[str, list[int]] = {c: [] for c in cats}
    for idx, blk in enumerate(dataset.blocks):
        by_cat[blk["cat"]].append(idx)
    totals: dict[str, list[float]] = {c: [0.0, 0.0] for c in cats}
    for c in cats:
        indices = by_cat[c]
        local_indices = [idx for pos, idx in enumerate(indices) if pos % max(1, world) == rank]
        if max_batches is not None:
            local_indices = local_indices[:max_batches]
        seen_tokens = 0
        for idx in local_indices:
            inp, lab = collate_blocks(dataset, [idx])
            inp = inp.to(device)
            lab = lab.to(device)
            ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if (use_amp and device.type == "cuda")
                else nullcontext()
            )
            with ctx:
                out = model(inp, labels=lab)
            n = float(out["n_tokens"].item())
            if n <= 0:
                continue
            if tokens_per_category_limit is not None and seen_tokens + n > tokens_per_category_limit:
                # Keep whole blocks to avoid partial-label ambiguity in standalone eval.
                continue
            totals[c][0] += float(out["loss_sum"].item())
            totals[c][1] += n
            seen_tokens += n
    result: dict[str, float] = {}
    total_loss = 0.0
    total_tokens = 0.0
    for c in cats:
        ls = _reduce_sum(totals[c][0], device)
        nt = _reduce_sum(totals[c][1], device)
        loss = ls / nt if nt > 0 else float("nan")
        result[f"loss/{c}"] = loss
        result[f"perplexity/{c}"] = math.exp(loss) if math.isfinite(loss) else float("nan")
        result[f"tokens/{c}"] = nt
        total_loss += ls
        total_tokens += nt
    loss = total_loss / total_tokens if total_tokens > 0 else float("nan")
    result["loss"] = loss
    result["perplexity"] = math.exp(loss) if math.isfinite(loss) else float("nan")
    result["tokens"] = total_tokens
    if was_training:
        raw.train()
    return result
