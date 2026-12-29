"""Validate the 100-question benchmark source and write benchmarks/benchmark.jsonl."""

import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_data import DOMAIN_NAMES, all_questions  # noqa: E402

OUT_PATH = os.path.join(ROOT, "benchmarks", "benchmark.jsonl")
EXPECTED_DOMAINS = list(DOMAIN_NAMES.keys())
EXPECTED_DIFFICULTIES = {"easy": 3, "intermediate": 4, "difficult": 3}


def validate(questions):
    errors = []
    ids = [q.get("id") for q in questions]
    if len(questions) != 100:
        errors.append(f"expected 100 questions, got {len(questions)}")
    if len(set(ids)) != len(ids):
        errors.append("question ids are not unique")
    questions_text = [" ".join((q.get("question") or "").lower().split()) for q in questions]
    if any(not t for t in questions_text):
        errors.append("empty question text")
    if len(set(questions_text)) != len(questions_text):
        errors.append("question text is not unique")

    by_domain = Counter(q.get("domain") for q in questions)
    for domain in EXPECTED_DOMAINS:
        if by_domain.get(domain, 0) != 10:
            errors.append(f"{domain}: expected 10 questions, got {by_domain.get(domain, 0)}")
        subset = [q for q in questions if q.get("domain") == domain]
        by_diff = Counter(q.get("difficulty") for q in subset)
        for difficulty, expected in EXPECTED_DIFFICULTIES.items():
            if by_diff.get(difficulty, 0) != expected:
                errors.append(
                    f"{domain}: expected {expected} {difficulty}, got {by_diff.get(difficulty, 0)}"
                )
    if set(by_domain) - set(EXPECTED_DOMAINS):
        errors.append(f"unexpected domains: {sorted(set(by_domain) - set(EXPECTED_DOMAINS))}")
    return errors


def main():
    questions = all_questions()
    errors = validate(questions)
    if errors:
        print("Dataset validation failed:", file=sys.stderr)
        for err in errors:
            print(" -", err, file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"wrote {OUT_PATH} ({len(questions)} questions)")
    for domain in EXPECTED_DOMAINS:
        subset = [q for q in questions if q["domain"] == domain]
        diffs = Counter(q["difficulty"] for q in subset)
        print(
            f"  {domain}: {len(subset)} "
            f"(easy={diffs['easy']}, intermediate={diffs['intermediate']}, difficult={diffs['difficult']})"
        )


if __name__ == "__main__":
    main()
