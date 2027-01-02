"""Tiny transparent smoke diagnostics (not substitutes for full benchmarks).

Multiple-choice items are scored by token-sequence log-likelihood under the
base model, which is deterministic and requires no instruction tuning.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

# Small hand-written smoke suite covering English comprehension, arithmetic,
# and Python program semantics. These are sanity diagnostics only.
DIAGNOSTICS: list[dict[str, Any]] = [
    {"id": "comp_1", "category": "comprehension", "prompt": "The cat sat on the mat. Where did the cat sit? Answer: on the",
     "choices": [" mat", " roof", " moon"]},
    {"id": "comp_2", "category": "comprehension", "prompt": "Tom gave Maria a book. Who received the book? Answer:",
     "choices": [" Maria", " Tom", " nobody"]},
    {"id": "comp_3", "category": "comprehension", "prompt": "It is raining outside, so you should take an",
     "choices": [" umbrella", " apple", " anchor"]},
    {"id": "math_1", "category": "math", "prompt": "17 + 28 =", "choices": [" 45", " 44", " 55"]},
    {"id": "math_2", "category": "math", "prompt": "9 * 6 =", "choices": [" 54", " 45", " 56"]},
    {"id": "math_3", "category": "math", "prompt": "If x = 4, then 3x + 1 =", "choices": [" 13", " 12", " 16"]},
    {"id": "math_4", "category": "math", "prompt": "The sum of 1, 2, 3, and 4 is", "choices": [" 10", " 9", " 12"]},
    {"id": "code_1", "category": "code", "prompt": "In Python, len([1, 2, 3]) returns",
     "choices": [" 3", " 2", " 4"]},
    {"id": "code_2", "category": "code", "prompt": "In Python, 'abc'.upper() returns",
     "choices": [" 'ABC'", " 'abc'", " True"]},
    {"id": "code_3", "category": "code", "prompt": "In Python, 2 ** 3 evaluates to",
     "choices": [" 8", " 6", " 9"]},
]


@torch.no_grad()
def _choice_logprob(model, tokenizer, prompt: str, choice: str, max_seq_len: int,
                    device: torch.device) -> float:
    prompt_ids = tokenizer.encode(prompt)
    choice_ids = tokenizer.encode(choice)
    if not choice_ids:
        return float("-inf")
    full = (prompt_ids + choice_ids)[-max_seq_len:]
    # Keep at least one context token and the full continuation if possible.
    if len(full) <= len(choice_ids):
        return float("-inf")
    x = torch.tensor([full], dtype=torch.long, device=device)
    logits = model(x)["logits"][0, :-1].float()
    logp = F.log_softmax(logits, dim=-1)
    start = len(full) - len(choice_ids)
    targets = torch.tensor(full[start:], dtype=torch.long, device=device)
    gathered = logp[start - 1:].gather(1, targets.unsqueeze(1)).squeeze(1)
    return float(gathered.sum().item())


@torch.no_grad()
def run_diagnostics(
    model,
    tokenizer,
    device: str | torch.device = "cpu",
    *,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    device = torch.device(device)
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    items = items or DIAGNOSTICS
    by_cat: dict[str, list[int]] = {}
    rows = []
    for item in items:
        scores = [
            _choice_logprob(raw, tokenizer, item["prompt"], choice, raw.cfg.max_seq_len, device)
            for choice in item["choices"]
        ]
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        pred = item["choices"][pred_idx].strip()
        gold = item["choices"][0].strip()
        correct = pred == gold
        rows.append({
            "id": item["id"], "category": item["category"], "prompt": item["prompt"],
            "choices": item["choices"], "logprobs": scores,
            "prediction": pred, "gold": gold, "correct": correct,
        })
        by_cat.setdefault(item["category"], []).append(1 if correct else 0)
    summary = {
        "accuracy": sum(r["correct"] for r in rows) / max(1, len(rows)),
        "n_items": len(rows),
        "per_category": {
            c: {"accuracy": sum(v) / len(v), "n": len(v)} for c, v in sorted(by_cat.items())
        },
        "items": rows,
        "note": "Tiny transparent smoke diagnostics; not a standardized benchmark.",
    }
    if was_training:
        raw.train()
    return summary
