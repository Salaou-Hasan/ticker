"""Fixed deterministic generation probes for fluency, knowledge, math, and code."""
from __future__ import annotations

import time
from typing import Any

import torch

from ..inference.generate import generate

PROBES: list[dict[str, Any]] = [
    {
        "id": "fluency_1",
        "category": "fluency",
        "prompt": "The seasons occur because",
        "max_new_tokens": 48,
    },
    {
        "id": "explanation_1",
        "category": "factual_explanation",
        "prompt": "Question: Why does the sky appear blue?\nAnswer:",
        "max_new_tokens": 96,
    },
    {
        "id": "math_1",
        "category": "math",
        "prompt": "17 + 28 =",
        "max_new_tokens": 24,
    },
    {
        "id": "code_1",
        "category": "code",
        "prompt": "def add(a, b):\n    return",
        "max_new_tokens": 32,
    },
    {
        "id": "coherence_1",
        "category": "fluency",
        "prompt": "Once upon a time, a small robot named Pip",
        "max_new_tokens": 96,
    },
]


@torch.no_grad()
def run_generation_probes(
    model,
    tokenizer,
    device: str | torch.device = "cpu",
    *,
    probes: list[dict[str, Any]] | None = None,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Greedy deterministic generations; saved verbatim for manual error analysis."""
    probes = probes or PROBES
    results = []
    t0 = time.time()
    for probe in probes:
        ids = tokenizer.encode(probe["prompt"])
        max_new = int(max_new_tokens_override or probe.get("max_new_tokens", 64))
        out = generate(
            model, ids, max_new_tokens=max_new, temperature=0.0,
            stop_token_ids={tokenizer.eos_id, tokenizer.token_to_id("<|end_turn|>")},
            device=device,
        )
        reply_ids = out[len(ids):]
        text = tokenizer.decode(reply_ids, skip_special_tokens=False)
        results.append({
            "id": probe["id"],
            "category": probe["category"],
            "prompt": probe["prompt"],
            "prompt_tokens": len(ids),
            "generated_tokens": len(reply_ids),
            "completion": text,
            "stopped": bool(reply_ids) and reply_ids[-1] in {
                tokenizer.eos_id, tokenizer.token_to_id("<|end_turn|>"),
            },
        })
    return {"probes": results, "elapsed_sec": time.time() - t0}
