"""Validation helpers for the canonical benchmark dataset and result rows.

These checks are intentionally torch-free so they can run in fast unit tests
and before expensive benchmark generation.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

EXPECTED_DIFFICULTY_COUNTS = {"easy": 3, "intermediate": 4, "difficult": 3}


def normalize_question_text(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def validate_question_dataset(
    questions: Sequence[dict],
    expected_domains: Sequence[str],
    *,
    expected_count: int = 100,
    per_domain: int = 10,
    expected_difficulties: dict[str, int] | None = None,
) -> list[str]:
    """Return human-readable validation errors for the 100-question benchmark."""
    expected_difficulties = expected_difficulties or EXPECTED_DIFFICULTY_COUNTS
    expected_domains = list(expected_domains)
    errors: list[str] = []

    ids = [q.get("id") for q in questions]
    if len(questions) != expected_count:
        errors.append(f"expected {expected_count} questions, got {len(questions)}")
    if len(set(ids)) != len(ids):
        errors.append("question ids are not unique")

    questions_text = [normalize_question_text(q.get("question")) for q in questions]
    if any(not text for text in questions_text):
        errors.append("empty question text")
    if len(set(questions_text)) != len(questions_text):
        errors.append("question text is not unique")

    by_domain = Counter(q.get("domain") for q in questions)
    for domain in expected_domains:
        if by_domain.get(domain, 0) != per_domain:
            errors.append(
                f"{domain}: expected {per_domain} questions, got {by_domain.get(domain, 0)}"
            )
        subset = [q for q in questions if q.get("domain") == domain]
        by_difficulty = Counter(q.get("difficulty") for q in subset)
        for difficulty, expected in expected_difficulties.items():
            if by_difficulty.get(difficulty, 0) != expected:
                errors.append(
                    f"{domain}: expected {expected} {difficulty}, "
                    f"got {by_difficulty.get(difficulty, 0)}"
                )

    unexpected = sorted(set(by_domain) - set(expected_domains))
    if unexpected:
        errors.append(f"unexpected domains: {unexpected}")
    return errors


def validate_result_rows(rows: Iterable[dict], *, expected_count: int = 100) -> list[str]:
    """Validate the shape/identity of completed benchmark result rows."""
    rows = list(rows)
    errors: list[str] = []
    if len(rows) != expected_count:
        errors.append(f"expected {expected_count} result rows, got {len(rows)}")

    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("result ids are not unique")

    valid_status = {"ok", "error", "infrastructure_error"}
    bad_status = sorted({str(r.get("status")) for r in rows if r.get("status") not in valid_status})
    if bad_status:
        errors.append(f"unexpected result statuses: {bad_status}")
    return errors
