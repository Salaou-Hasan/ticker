import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark_data import DOMAIN_NAMES  # noqa: E402
from benchmarks.dataset_checks import (  # noqa: E402
    validate_question_dataset,
    validate_result_rows,
)
from script_utils import load_jsonl  # noqa: E402


def test_canonical_benchmark_passes_dataset_checks():
    questions = load_jsonl(ROOT / "benchmarks" / "benchmark.jsonl")
    errors = validate_question_dataset(questions, list(DOMAIN_NAMES.keys()))
    assert errors == []


def test_result_row_validator_accepts_canonical_results():
    rows = load_jsonl(ROOT / "benchmarks" / "results.jsonl")
    assert validate_result_rows(rows, expected_count=100) == []


def test_validator_rejects_duplicate_ids_and_bad_domain_counts():
    questions = [
        {"id": "q1", "question": "One?", "domain": "math", "difficulty": "easy"},
        {"id": "q1", "question": "Two?", "domain": "math", "difficulty": "easy"},
    ]
    errors = validate_question_dataset(
        questions,
        ["math"],
        expected_count=2,
        per_domain=2,
        expected_difficulties={"easy": 2, "intermediate": 0, "difficult": 0},
    )
    assert any("ids are not unique" in e for e in errors)
