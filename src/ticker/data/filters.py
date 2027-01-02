"""Cleaning and quality/language filtering for English-only pretraining data."""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0

_SCRIPT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]{1,200}>")
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\b(?:password|passwd|api[_-]?key|secret[_-]?key)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
]


@dataclass
class FilterResult:
    accepted: bool
    flags: list[str] = field(default_factory=list)
    reason: str = ""


def clean_text(text: str, domain: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    if not isinstance(text, str):
        return "", ["not_string"]
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    before = len(text)
    # Conservative Unicode normalization; keep math/code symbols intact.
    text = unicodedata.normalize("NFC", text)
    if len(text) != before:
        flags.append("unicode_normalized")
    if "<html" in text[:2000].lower() or "<script" in text[:5000].lower():
        text = _SCRIPT_RE.sub(" ", text)
        text = _TAG_RE.sub(" ", text)
        text = html.unescape(text)
        flags.append("html_stripped")
    text = text.replace("\u00a0", " ")
    if domain in ("code_education", "math_stem", "technical_reference"):
        # Preserve code/math line breaks and indentation; trim trailing spaces only.
        lines = [ln.rstrip() for ln in text.split("\n")]
        text = "\n".join(lines)
    else:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
        text = "\n".join(lines)
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    return text, flags


def language_check(text: str, domain: str, threshold: float = 0.90) -> tuple[str, float, bool, list[str]]:
    """Domain-aware English filter. Returns (lang, confidence, accepted, flags)."""
    flags: list[str] = []
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        # Code/math fragments may contain little prose; accept only ASCII-heavy short records.
        ascii_ratio = sum(ord(c) < 128 for c in text) / max(1, len(text))
        ok = domain in ("code_education", "math_stem", "technical_reference") and ascii_ratio > 0.98
        return "en" if ok else "unknown", 1.0 if ok else 0.0, ok, ["short_prose_route"]
    # For code/math, detect language on natural-language comments/prose only;
    # symbol-heavy snippets with almost no prose use an ASCII route instead.
    sample = text[:4000]
    if domain in ("code_education", "math_stem"):
        prose = "\n".join(
            ln for ln in sample.split("\n")
            if ln.strip() and not re.match(r"^\s*(def |class |import |from |return |#include|[{}()\[\];=+\-*/<>]+$)", ln)
        )
        if len([c for c in prose if c.isalpha()]) >= 40:
            sample = prose[:4000]
        else:
            ascii_ratio = sum(ord(c) < 128 for c in sample) / max(1, len(sample))
            if ascii_ratio > 0.995:
                return "en", 1.0, True, ["ascii_code_math_route"]
    try:
        probs = detect_langs(sample)
    except Exception:
        return "unknown", 0.0, False, ["langdetect_error"]
    best = max(probs, key=lambda p: p.prob)
    en_conf = next((p.prob for p in probs if p.lang == "en"), 0.0)
    accepted = best.lang == "en" and en_conf >= threshold
    if not accepted:
        flags.append(f"non_english:{best.lang}:{best.prob:.2f}")
    return best.lang, float(en_conf), accepted, flags


def quality_check(text: str, *, min_chars: int = 64, max_chars: int = 200_000,
                  domain: str = "general_web") -> FilterResult:
    flags: list[str] = []
    if len(text) < min_chars:
        return FilterResult(False, ["too_short"], f"length {len(text)}")
    if len(text) > max_chars:
        return FilterResult(False, ["too_long"], f"length {len(text)}")
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            return FilterResult(False, ["pii_or_secret"], "secret/PII pattern")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 8:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.55:
            return FilterResult(False, ["repetitive_lines"], f"line_unique={unique_ratio:.2f}")
    words = re.findall(r"\S+", text)
    if len(words) >= 30:
        unique_words = len(set(w.lower() for w in words)) / len(words)
        if unique_words < 0.18:
            return FilterResult(False, ["repetitive_words"], f"word_unique={unique_words:.2f}")
    # Symbol dump / low-information guard.
    alpha = sum(c.isalpha() for c in text)
    if alpha / max(1, len(text)) < 0.08 and domain not in ("code_education", "math_stem"):
        return FilterResult(False, ["low_alpha"], "too few letters")
    return FilterResult(True, flags)


def literal_split(record_key: str) -> str:
    """Deterministic document-level split (1% validation, 1% test, 98% train).

    The split key is the record provenance identity, which stays with the
    document through tokenization; near-duplicate clusters are additionally
    deduplicated globally before split assignment in the corpus builder.
    """
    import hashlib
    bucket = int(hashlib.sha256(record_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < 0.010:
        return "validation"
    if bucket < 0.020:
        return "test"
    return "train"
