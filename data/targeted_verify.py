"""Verifiers for deterministic targeted SFT / RL examples.

The CLI in ``scripts/verify_targeted_sft.py`` is a thin wrapper around these
functions so Kaggle RL code can reuse the same verification logic without
importing a script from the ``scripts`` directory. Imports stay flat because
the Kaggle notebook assembles every module in one working directory.
"""

from __future__ import annotations

import ast
import re
from fractions import Fraction

import targeted_sft as targeted
import code_sandbox


def verify_instruction_following(conv, meta):
    constraints = meta.get("constraints") or []
    if not constraints:
        return False
    return targeted.check_constraints(conv[-1]["content"], constraints)


def _coding_test_pairs(meta):
    tests = meta.get("tests") or []
    pairs = []
    for test in tests:
        try:
            pairs.append((tuple(test["args"]), test["expected"]))
        except Exception:
            return None, None
    return tests, pairs


def coding_programming_score(conv, meta):
    """Return (fraction_passed, passed, total) for a coding completion."""
    fn = meta.get("function_name")
    tests = meta.get("tests") or []
    if not fn or not tests:
        return 0.0, 0, 0
    _raw_tests, pairs = _coding_test_pairs(meta)
    if pairs is None:
        return 0.0, 0, len(tests)

    code = code_sandbox.extract_code(conv[-1]["content"], fn)
    if not code or not re.search(rf"^\s*def\s+{re.escape(fn)}\s*\(", code, re.M):
        return 0.0, 0, len(tests)
    try:
        tree = ast.parse(code)
        code_sandbox._SafetyVisitor().visit(tree)
    except Exception:
        return 0.0, 0, len(tests)

    if targeted._run_code_tests(code, fn, pairs):
        return 1.0, len(pairs), len(pairs)

    # The all-tests run is fast when it succeeds; when it fails, re-run each
    # pair so RL rewards get partial credit instead of a single binary zero.
    passed = 0
    for pair in pairs:
        try:
            if targeted._run_code_tests(code, fn, [pair]):
                passed += 1
        except Exception:
            pass
    return passed / len(pairs), passed, len(pairs)


def verify_coding_programming(conv, meta):
    score, passed, total = coding_programming_score(conv, meta)
    return total > 0 and passed == total and score >= 1.0


def verify_mathematics(conv, meta):
    ans = conv[-1]["content"]
    marker = "The answer is "
    if marker not in ans:
        return False
    tail = ans.rsplit(marker, 1)[1].strip().rstrip(".")
    try:
        return Fraction(tail) == Fraction(str(meta["expected"]))
    except Exception:
        return False


def verify_logical_reasoning(conv, meta):
    expected = str(meta.get("expected", "")).strip().lower()
    if not expected:
        return False
    return expected in conv[-1]["content"].lower()


def verify_fact_based(conv, meta):
    ans = conv[-1]["content"].strip()
    if len(ans) < 12:
        return False
    low = ans.lower()
    refusal = ("i don't know", "i cannot", "i can't", "not enough information")
    if any(r in low for r in refusal):
        return False
    expected_hash = meta.get("answer_hash")
    if expected_hash is not None:
        return targeted.answer_hash(ans) == expected_hash
    return True


def verify_summarization(conv, meta):
    prompt = conv[0]["content"]
    if "\n\n" not in prompt:
        return False
    _instruction, passage = prompt.split("\n\n", 1)
    summary = conv[-1]["content"]
    metrics = targeted.summary_metrics(passage, summary)
    limit = int(meta.get("sentence_limit", 3))
    key_facts = meta.get("key_facts") or []
    if key_facts and not targeted.summary_key_facts_present(summary, key_facts):
        return False
    return (
        metrics["sentence_count"] >= 1
        and metrics["sentence_count"] <= limit
        and metrics["word_count"] >= 8
        and metrics["compression_ratio"] <= 0.6
        and metrics["copy_fraction"] <= 0.5
    )


def verify_uncertainty_hallucination(conv, meta):
    return targeted._uncertainty_ok(conv[-1]["content"], meta)


def verify_multi_turn_memory(conv, meta):
    return targeted._memory_ok(conv, meta)


def verify_reading_comprehension(conv, meta):
    prompt = conv[0]["content"]
    ans = conv[-1]["content"].lower()
    if not prompt.startswith("Read the passage and answer the question."):
        return False
    if meta.get("expected_behavior") == "not_stated":
        must = meta.get("must_include") or []
        return bool(must) and all(str(x).lower() in ans for x in must)
    must = meta.get("must_include") or []
    if must:
        return all(str(x).lower() in ans for x in must)
    expected = str(meta.get("expected", "")).strip().lower()
    if not expected or expected not in ans:
        return False
    if not meta.get("derived") and expected not in prompt.lower():
        return False
    return True


def verify_compositional(conv, meta):
    subtype = meta.get("subtype", "")
    constraints = meta.get("constraints") or []
    if not constraints or not targeted.check_constraints(conv[-1]["content"], constraints):
        return False
    base = meta.get("base_verifier")
    if subtype.startswith("math_format"):
        expected = str(meta.get("expected", ""))
        return bool(expected) and expected.lower() in conv[-1]["content"].lower()
    if subtype == "logic_constraint":
        expected = str(meta.get("expected", "")).lower()
        return bool(expected) and expected in conv[-1]["content"].lower()
    if subtype == "code_constraint":
        return verify_coding_programming(conv, meta)
    if subtype == "summary_constraint":
        return verify_summarization(conv, meta)
    if base == "math_exact":
        return verify_mathematics(conv, meta)
    if base == "logic_solver":
        return verify_logical_reasoning(conv, meta)
    return False


VERIFIERS = {
    "instruction_following": verify_instruction_following,
    "coding_programming": verify_coding_programming,
    "mathematics": verify_mathematics,
    "logical_reasoning": verify_logical_reasoning,
    "scientific_reasoning": verify_fact_based,
    "general_knowledge": verify_fact_based,
    "summarization": verify_summarization,
    "uncertainty_hallucination": verify_uncertainty_hallucination,
    "multi_turn_memory": verify_multi_turn_memory,
    "reading_comprehension": verify_reading_comprehension,
    "compositional": verify_compositional,
}


def verify_example(category, conv, meta):
    fn = VERIFIERS.get(category)
    if fn is None:
        return False
    try:
        return bool(fn(conv, meta or {}))
    except Exception:
        return False


def score_example(category, conv, meta):
    """Continuous verifier reward in [0, 1]."""
    try:
        if category == "coding_programming":
            score, _passed, _total = coding_programming_score(conv, meta or {})
            return float(score)
        return 1.0 if verify_example(category, conv, meta) else 0.0
    except Exception:
        return 0.0
