"""Validate the 100-question benchmark source and write benchmarks/benchmark.jsonl."""

import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_data import DOMAIN_NAMES, all_questions  # noqa: E402
from benchmarks.dataset_checks import (  # noqa: E402
    EXPECTED_DIFFICULTY_COUNTS,
    validate_question_dataset,
)

OUT_PATH = os.path.join(ROOT, "benchmarks", "benchmark.jsonl")
EXPECTED_DOMAINS = list(DOMAIN_NAMES.keys())
EXPECTED_DIFFICULTIES = EXPECTED_DIFFICULTY_COUNTS


def validate(questions):
    return validate_question_dataset(
        questions,
        EXPECTED_DOMAINS,
        expected_difficulties=EXPECTED_DIFFICULTIES,
    )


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
