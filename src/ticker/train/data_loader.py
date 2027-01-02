"""Deterministic block sampler for packed token streams (one epoch, no repeats)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..data.tokenized import PackedTokenDataset

IGNORE_INDEX = -100


class ShuffledBlockSampler:
    """Deterministic one-pass shuffled block order shared across all ranks.

    Each optimizer step consumes `blocks_per_step = world * micro * accum` blocks.
    Missing blocks at the end are padded with dummy (all-ignored) samples so DDP
    stays in lockstep.
    """

    def __init__(self, n_blocks: int, *, seed: int = 1337, world: int = 1,
                 micro_batch: int = 1, grad_accum: int = 8, start_block: int = 0):
        self.n_blocks = n_blocks
        self.seed = seed
        self.world = world
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum
        self.blocks_per_step = world * micro_batch * grad_accum
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(n_blocks).astype(np.int64)
        self.cursor = int(start_block)

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "cursor": self.cursor, "n_blocks": self.n_blocks}

    def global_steps(self) -> int:
        return (self.n_blocks + self.blocks_per_step - 1) // self.blocks_per_step

    def step_blocks(self, step: int, rank: int) -> list[int]:
        base = step * self.blocks_per_step
        rank_base = base + rank * self.micro_batch * self.grad_accum
        out = []
        for i in range(self.micro_batch * self.grad_accum):
            pos = rank_base + i
            if pos < self.n_blocks:
                out.append(int(self.order[pos]))
            else:
                out.append(-1)
        return out


def collate_blocks(dataset: PackedTokenDataset, block_indices: list[int]):
    import torch
    inputs, labels = [], []
    for idx in block_indices:
        if idx < 0:
            inputs.append(np.zeros(dataset.seq_len, dtype=np.int64))
            labels.append(np.full(dataset.seq_len, IGNORE_INDEX, dtype=np.int64))
        else:
            inp, lab = dataset.get_block(idx)
            inputs.append(inp)
            labels.append(lab)
    return (torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(labels)))
