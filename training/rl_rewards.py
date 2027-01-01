"""Reward shaping and GRPO math for the V23 verifiable-reward stage.

This module is intentionally torch-free for the reward/statistics helpers so
they can be unit tested without a GPU. The policy-gradient loss lives in the
trainer and consumes :func:`group_advantages`.
"""

from __future__ import annotations

import math
import re
from collections import Counter

try:
    import config as cfg
except Exception:  # pragma: no cover - allows importing from a copied flat tree
    class _Fallback:
        RL_REWARD_PENALTY_CAP = 0.40
    cfg = _Fallback()


_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "have", "he", "her", "hers", "him", "his", "i", "if", "in",
    "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours",
    "she", "should", "so", "that", "the", "their", "theirs", "them", "then",
    "there", "these", "they", "this", "those", "to", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "yours",
})

_PYTHON_KEYWORDS = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
})

_PYTHON_BUILTINS = frozenset({
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
    "format", "frozenset", "int", "isinstance", "issubclass", "iter", "len",
    "list", "map", "max", "min", "next", "print", "range", "repr", "reversed",
    "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
})


def _all_words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def content_words(text: str) -> list[str]:
    """Stopword-filtered alphabetic content words for prose."""
    return [
        w for w in _all_words(text)
        if w.isalpha() and len(w) > 1 and w not in _STOPWORDS
    ]


def extract_code_text(text: str) -> str:
    """Return fenced code when present, otherwise the whole completion."""
    if not text:
        return ""
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        return "\n".join(blocks)
    return text


def code_identifiers(text: str) -> list[str]:
    """Identifier stream with syntax/builtins removed for repetition checks."""
    code = extract_code_text(text)
    identifiers = _IDENT_RE.findall(code)
    return [
        tok for tok in identifiers
        if tok not in _PYTHON_KEYWORDS and tok not in _PYTHON_BUILTINS
    ]


def is_code_completion(text: str, category: str | None = None) -> bool:
    if category == "coding_programming":
        return True
    if not text:
        return False
    return bool(_CODE_FENCE_RE.search(text)) or bool(
        re.search(r"(?m)^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", text)
    )


def repetition_ngram_rate(tokens: list[str], n: int) -> float:
    """Fraction of n-grams that are repeats: 1 - unique/total."""
    if n <= 0 or len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def content_concentration(tokens: list[str]) -> float:
    """Dominant-token concentration for very short replies."""
    n = len(tokens)
    if n < 3 or n > 16:
        return 0.0
    counts = Counter(tokens)
    if not counts:
        return 0.0
    max_count = max(counts.values())
    return (max_count - 1) / max(1, n - 1)


def _normalized_chunk(chunk: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", chunk.lower()).strip()


def detect_long_loop(text: str, category: str | None = None) -> bool:
    """Detect repeated long sentences/lines or repeated long token chunks."""
    if not text:
        return False

    if is_code_completion(text, category):
        code = extract_code_text(text)
        chunks = [
            _normalized_chunk(line)
            for line in code.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        min_words = 5
    else:
        chunks = [
            _normalized_chunk(sentence)
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        min_words = 6

    counts = Counter(chunk for chunk in chunks if len(chunk.split()) >= min_words)
    if any(count >= 2 for count in counts.values()):
        return True

    tokens = code_identifiers(text) if is_code_completion(text, category) else content_words(text)
    for n in (10, 12):
        if len(tokens) >= n:
            ngrams = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
            if any(count >= 3 for count in ngrams.values()):
                return True
    return False


def raw_word_repetition(text: str) -> float:
    """Unfiltered word repetition diagnostic, including stopwords."""
    words = _all_words(text)
    if len(words) < 2:
        return 0.0
    return 1.0 - len(set(words)) / len(words)


def code_line_repetition(text: str) -> float:
    """Fraction of normalized non-empty code lines that are duplicates.

    Unigram identifier reuse is normal in code (``n``, ``result``, loop indices),
    so the code-calibrated counterpart to prose ``word_rep`` measures repeated
    source lines/blocks instead of repeated identifiers.
    """
    code = extract_code_text(text)
    lines = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        normalized = _normalized_chunk(stripped)
        if len(normalized.split()) >= 2:
            lines.append(normalized)
    if len(lines) < 2:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def compute_repetition_metrics(
    text: str,
    category: str | None = None,
    *,
    truncated: bool = False,
    long_loop: bool | None = None,
    raw_repetition_ratio: float | None = None,
) -> dict[str, float | int | bool]:
    """Compute the V23 reward's repetition features."""
    code = is_code_completion(text, category)
    tokens = code_identifiers(text) if code else content_words(text)

    rep4 = repetition_ngram_rate(tokens, 4)
    rep3 = repetition_ngram_rate(tokens, 3)
    word_rep = code_line_repetition(text) if code else repetition_ngram_rate(tokens, 1)
    # The short-answer concentration term is intentionally disabled for code:
    # repeated identifiers and short expressions are often valid syntax.
    concentration = 0.0 if code else content_concentration(tokens)
    loop_flag = detect_long_loop(text, category) if long_loop is None else bool(long_loop)
    raw_rep = raw_word_repetition(text) if raw_repetition_ratio is None else float(raw_repetition_ratio)

    return {
        "rep4": rep4,
        "rep3": rep3,
        "word_rep": word_rep,
        "content_conc": concentration,
        "long_loop_flag": 1.0 if loop_flag else 0.0,
        "truncated": 1.0 if truncated else 0.0,
        "raw_repetition_ratio": raw_rep,
        "content_token_count": len(tokens),
        "is_code": bool(code),
    }


def repetition_penalty_raw(metrics: dict[str, float]) -> float:
    """Uncapped graded penalty from the V23 plan."""
    return (
        0.25 * max(0.0, float(metrics.get("rep4", 0.0)) - 0.02) / 0.48
        + 0.15 * max(0.0, float(metrics.get("rep3", 0.0)) - 0.03) / 0.30
        + 0.20 * max(0.0, float(metrics.get("word_rep", 0.0)) - 0.05) / 0.35
        + 0.10 * max(0.0, float(metrics.get("content_conc", 0.0)) - 0.25) / 0.65
        + 0.20 * float(metrics.get("long_loop_flag", 0.0))
        + 0.15 * float(metrics.get("truncated", 0.0))
    )


def repetition_penalty(metrics: dict[str, float], cap: float | None = None) -> float:
    if cap is None:
        cap = float(getattr(cfg, "RL_REWARD_PENALTY_CAP", 0.40))
    return min(float(cap), repetition_penalty_raw(metrics))


def shape_reward(
    verifier_score: float,
    metrics: dict[str, float],
    *,
    penalty_cap: float | None = None,
) -> dict[str, float]:
    """Combine verifier reward with the required graded repetition penalty."""
    verify = max(0.0, min(1.0, float(verifier_score)))
    penalty = repetition_penalty(metrics, penalty_cap)
    total = max(-1.0, min(1.0, verify - penalty))
    return {
        "reward_verify": verify,
        "rep_penalty": penalty,
        "reward_total": total,
    }


def group_advantages(rewards: list[float], epsilon: float = 1e-6) -> list[float] | None:
    """Group-relative advantages; return None when the group has no variance."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std <= epsilon:
        return None
    return [(r - mean) / (std + epsilon) for r in rewards]
