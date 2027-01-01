"""Verifier-backed prompt bank for V23 GRPO.

Prompts come from the same deterministic generators as SFT, but the reference
assistant answer is kept outside ``messages`` so the RL loop cannot accidentally
train on it. Whole generator families are reserved for held-out verifier
evaluation, and every prompt is decontaminated against the canonical benchmark.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import config as cfg
import targeted_sft as targeted

ROOT = Path(__file__).resolve().parents[1]


def default_benchmark_path() -> Path:
    """Find the canonical benchmark in both folderized and flat Kaggle layouts."""
    candidates = [
        ROOT / "benchmarks" / "benchmark.jsonl",
        Path.cwd() / "benchmarks" / "benchmark.jsonl",
        Path(__file__).resolve().parent / "benchmarks" / "benchmark.jsonl",
        Path("/kaggle/working/benchmarks/benchmark.jsonl"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


DEFAULT_BENCHMARK_PATH = default_benchmark_path()


def _stable_hash(*parts) -> str:
    payload = "\x1f".join(str(p) for p in parts)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=12).hexdigest()


def _messages_key(messages) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _family_for(category: str, conv, meta: dict) -> str:
    meta = meta or {}
    family = meta.get("family")
    if family:
        return str(family)
    try:
        return str(targeted._template_family(category, conv, meta))
    except Exception:
        return "unknown"


def _is_benchmark_clean(conv, refs) -> bool:
    if refs is None:
        return True
    try:
        return targeted.contamination_reason(conv, refs) is None
    except Exception:
        # A contamination-check failure must not let an uncertain prompt into RL.
        return False


def _select_eval_families(family_counts: dict[str, int], category: str, seed: int, fraction: float) -> set[str]:
    if not family_counts or fraction <= 0:
        return set()
    ordered = sorted(
        family_counts,
        key=lambda family: (_stable_hash("rl-family", category, family, seed), family),
    )
    eval_families = {
        family for family in ordered
        if int(_stable_hash("rl-holdout", category, family, seed)[:8], 16) / 0xFFFFFFFF <= fraction
    }
    if not eval_families:
        # Keep the split meaningful for low-cardinality categories.
        eval_families = {ordered[0]}
    return eval_families


def build_rl_prompt_bank(
    *,
    seed: int | None = None,
    per_category: int | None = None,
    categories: tuple[str, ...] | list[str] | None = None,
    holdout_fraction: float | None = None,
    benchmark_path: str | Path | None = None,
) -> list[dict]:
    seed = cfg.SEED if seed is None else int(seed)
    per_category = int(getattr(cfg, "RL_PROMPT_BANK_PER_CATEGORY", 2_000)) if per_category is None else int(per_category)
    categories = tuple(getattr(cfg, "RL_PROMPT_CATEGORIES", (
        "coding_programming", "mathematics", "logical_reasoning", "instruction_following"
    ))) if categories is None else tuple(categories)
    holdout_fraction = float(getattr(cfg, "RL_FAMILY_HOLDOUT_FRACTION", 0.10)) if holdout_fraction is None else float(holdout_fraction)

    benchmark_path = Path(benchmark_path) if benchmark_path is not None else DEFAULT_BENCHMARK_PATH
    refs = targeted.build_benchmark_references(str(benchmark_path)) if benchmark_path.exists() else None

    bank: list[dict] = []
    for category in categories:
        raw: list[dict] = []
        seen_prompts: set[str] = set()
        family_counts: dict[str, int] = {}

        for conv, meta in targeted.iter_targeted(category, per_category, seed=seed, with_meta=True):
            if not conv or len(conv) < 2 or conv[-1].get("role") != "assistant":
                continue
            if not _is_benchmark_clean(conv, refs):
                continue

            messages = [dict(m) for m in conv[:-1]]
            if not messages or messages[-1].get("role") != "user":
                continue

            prompt_key = _messages_key(messages)
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)

            family = _family_for(category, conv, meta or {})
            family_counts[family] = family_counts.get(family, 0) + 1
            raw.append({
                "category": category,
                "family": family,
                "messages": messages,
                "reference_answer": conv[-1].get("content", ""),
                "meta": meta or {},
                "prompt_key": prompt_key,
            })

        eval_families = _select_eval_families(family_counts, category, seed, holdout_fraction)
        for item in raw:
            split = "eval" if item["family"] in eval_families else "train"
            prompt_id = _stable_hash("rl-prompt", category, item["family"], item["prompt_key"])
            max_new_tokens = (
                int(getattr(cfg, "RL_MAX_NEW_TOKENS_CODE", 384))
                if category == "coding_programming"
                else int(getattr(cfg, "RL_MAX_NEW_TOKENS_SHORT", 256))
            )
            bank.append({
                "id": prompt_id,
                "split": split,
                "category": item["category"],
                "family": item["family"],
                "messages": item["messages"],
                "reference_answer": item["reference_answer"],
                "meta": item["meta"],
                "max_new_tokens": max_new_tokens,
            })

    return bank


def prompts_for_split(bank: list[dict], split: str = "train") -> list[dict]:
    return [p for p in bank if p.get("split") == split]


def sample_prompts(
    bank: list[dict],
    batch_size: int,
    *,
    split: str = "train",
    rng: random.Random | None = None,
) -> list[dict]:
    pool = prompts_for_split(bank, split)
    if not pool:
        return []
    rng = rng or random.Random()
    if batch_size >= len(pool):
        return list(pool)
    return rng.sample(pool, batch_size)
