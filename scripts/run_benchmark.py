"""Run Ticker's 100-question post-SFT benchmark on the local GPU.

Writes benchmark artifacts to benchmarks/ and optionally uploads them to the
server via SSH/SCP. Reuses ChatSession (chat_inference.py) for the model and
tokenizer; model weights and training code are never modified.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_data import DOMAIN_NAMES  # noqa: E402
from benchmarks import scoring  # noqa: E402
from chat_inference import ChatSession  # noqa: E402

SYSTEM_PROMPT = (
    "You are Ticker, a helpful AI assistant. Answer the user's question clearly "
    "and concisely. If you do not know the answer or do not have enough "
    "information, say so."
)
TEMPERATURE = 0.1
TOP_P = 1.0
TOP_K = 0
MIN_P = 0.0
REPETITION_PENALTY = 1.0
MAX_NEW_TOKENS = 512
SEED_BASE = 20261229
DOMAIN_ORDER = list(DOMAIN_NAMES.keys())
DIFFICULTY_ORDER = ["easy", "intermediate", "difficult"]
METHOD_LABELS = {
    "exact_match": "exact-match answer check",
    "concept_match": "deterministic concept/keyword match",
    "instruction_constraints": "deterministic constraint checks",
    "code_tests": "unit tests in restricted subprocess",
    "conversation_rubric": "deterministic 4-part rubric",
    "scientific_rubric": "deterministic fact/reasoning rubric",
    "summary_rubric": "deterministic coverage/consistency/conciseness rubric",
    "uncertainty_rubric": "deterministic uncertainty/false-premise rubric",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(item_id, base):
    h = int.from_bytes(hashlib.blake2b(item_id.encode(), digest_size=4).digest(), "big")
    return (base + h) % (2**31 - 1)


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_questions(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_messages(item):
    if item.get("messages"):
        messages = [dict(m) for m in item["messages"]]
    else:
        messages = [{"role": "user", "content": item["question"]}]
    for msg in messages:
        if msg.get("role") == "user":
            msg["content"] = SYSTEM_PROMPT + "\n\n" + str(msg.get("content", ""))
            break
    return messages


def generate_one(session, item, seed):
    messages = build_messages(item)
    prompt_text = session.encode_prompt(messages)
    ids = session.tokenizer.encode(prompt_text)
    max_seq = session.model.max_seq
    prompt_truncated = len(ids) > max_seq
    available = max(0, max_seq - min(len(ids), max_seq))
    idx = torch.tensor([ids], dtype=torch.long, device=session.device)
    seed_all(seed)
    out_ids = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for tok_t in session.model.generate_stream(
            idx,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            top_p=TOP_P,
            min_p=MIN_P,
            repetition_penalty=REPETITION_PENALTY,
            stop_token_ids=session.stop_ids,
            vocab_mask_max=session.padded_vocab_max,
        ):
            out_ids.append(int(tok_t.item()))
    elapsed = time.perf_counter() - t0

    steps = min(MAX_NEW_TOKENS, available)
    if steps <= 0:
        reason = "context_limit"
    elif len(out_ids) >= steps:
        reason = "context_limit" if available < MAX_NEW_TOKENS else "max_new_tokens"
    else:
        reason = "stop_token"

    raw_response = session.tokenizer.decode(out_ids) if out_ids else ""
    response = raw_response.strip()
    special_ids = {50257, 50258, 50259, 50260}
    info = {
        "prompt_tokens": len(ids),
        "prompt_truncated": prompt_truncated,
        "available_steps": available,
        "generated_tokens": len(out_ids),
        "latency_s": round(elapsed, 4),
        "tokens_per_sec": round(len(out_ids) / elapsed, 2) if elapsed > 0 else 0.0,
        "termination_reason": reason,
        "special_tokens_emitted": any(t in special_ids for t in out_ids),
        "invalid_ids": sorted({t for t in out_ids if t >= 50261}),
        "seed": seed,
    }
    return {
        "messages": messages,
        "prompt_text": prompt_text,
        "raw_response": raw_response,
        "response": response,
        "info": info,
    }


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def mean(values):
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def domain_stats(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    n = len(rows)
    correct = sum(1 for r in valid if r["classification"] == "correct")
    partial = sum(1 for r in valid if r["classification"] == "partial")
    incorrect = sum(1 for r in valid if r["classification"] == "incorrect")
    infra = n - len(valid)
    evaluated = len(valid)
    return {
        "count": n,
        "evaluated": evaluated,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "infrastructure_failures": infra,
        "accuracy": round(correct / evaluated, 4) if evaluated else None,
        "mean_score": round(mean(r["score"] for r in valid), 4) if valid else None,
        "avg_latency_s": round(mean(r["latency_s"] for r in valid), 4) if valid else None,
        "avg_generated_tokens": round(mean(r["generated_tokens"] for r in valid), 2) if valid else None,
        "avg_tokens_per_sec": round(mean(r["tokens_per_sec"] for r in valid), 2) if valid else None,
    }


def build_summary(rows, meta, benchmark_path):
    valid = [r for r in rows if r["status"] == "ok"]
    total = len(rows)
    correct = sum(1 for r in valid if r["classification"] == "correct")
    partial = sum(1 for r in valid if r["classification"] == "partial")
    incorrect = sum(1 for r in valid if r["classification"] == "incorrect")
    infra = total - len(valid)

    domains = []
    for domain in DOMAIN_ORDER:
        drows = [r for r in rows if r["domain"] == domain]
        stats = domain_stats(drows)
        stats.update({
            "id": domain,
            "name": DOMAIN_NAMES[domain],
            "scoring_methods": sorted({r["scoring_method"] for r in drows}),
            "scoring_types": [METHOD_LABELS.get(m, m) for m in sorted({r["scoring_method"] for r in drows})],
        })
        domains.append(stats)

    difficulty = []
    for diff in DIFFICULTY_ORDER:
        drow = [r for r in rows if r["difficulty"] == diff]
        stats = domain_stats(drow)
        stats["difficulty"] = diff
        difficulty.append(stats)

    def subset_stats(methods):
        srows = [r for r in rows if r["scoring_method"] in methods]
        svalid = [r for r in srows if r["status"] == "ok"]
        scorrect = sum(1 for r in svalid if r["classification"] == "correct")
        return {
            "count": len(srows),
            "evaluated": len(svalid),
            "correct": scorrect,
            "accuracy": round(scorrect / len(svalid), 4) if svalid else None,
            "mean_score": round(mean(r["score"] for r in svalid), 4) if svalid else None,
        }

    exact_stats = subset_stats({"exact_match"})
    deterministic_stats = subset_stats({"exact_match", "concept_match", "instruction_constraints", "code_tests"})
    rubric_stats = subset_stats({"conversation_rubric", "scientific_rubric", "summary_rubric", "uncertainty_rubric"})

    latencies = [r["latency_s"] for r in valid]
    generation_seconds = sum(latencies)
    total_tokens = sum(r["generated_tokens"] for r in valid)
    eval_seconds = meta.pop("_evaluation_seconds")

    hallucination_rows = [r for r in rows if r.get("details", {}).get("hallucination_flag") or r.get("hallucination_flag")]
    uncertainty_rows = [r for r in rows if r["domain"] == "uncertainty_hallucination" and r["status"] == "ok"]
    uncertainty_scored = [r for r in uncertainty_rows if r["scoring_method"] == "uncertainty_rubric"]
    uncertainty_appropriate = sum(1 for r in uncertainty_scored if r["classification"] == "correct")
    uncertainty_partial = sum(1 for r in uncertainty_scored if r["classification"] == "partial")
    overconfident_wrong = [
        {
            "id": r["id"],
            "domain": r["domain"],
            "marker": r.get("confidence_marker"),
            "response_excerpt": r["response"][:220],
        }
        for r in valid
        if r["classification"] != "correct" and r.get("confidence_marker")
    ]

    failure_counter = Counter()
    for r in rows:
        if r["status"] != "ok":
            failure_counter["infrastructure / inference error"] += 1
            continue
        if r["classification"] != "correct":
            for reason in r.get("failure_reasons") or ["unspecified failure"]:
                failure_counter[reason] += 1

    examples_success = []
    examples_failure = []
    seen_domains = set()
    for r in valid:
        if r["classification"] == "correct" and r["domain"] not in seen_domains:
            seen_domains.add(r["domain"])
            examples_success.append({
                "id": r["id"],
                "domain": r["domain"],
                "domain_name": DOMAIN_NAMES.get(r["domain"], r["domain"]),
                "difficulty": r["difficulty"],
                "question": r["question"],
                "expected_answer": r["expected_answer"],
                "response": r["response"][:700],
                "score": r["score"],
                "classification": r["classification"],
            })
        if len(examples_success) >= 5:
            break
    seen_domains = set()
    for r in sorted(valid, key=lambda x: (x["classification"] == "correct", x["score"], x["id"])):
        if r["classification"] == "correct":
            continue
        if r["domain"] in seen_domains and len(examples_failure) < 8:
            continue
        seen_domains.add(r["domain"])
        examples_failure.append({
            "id": r["id"],
            "domain": r["domain"],
            "domain_name": DOMAIN_NAMES.get(r["domain"], r["domain"]),
            "difficulty": r["difficulty"],
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "response": r["response"][:700],
            "score": r["score"],
            "classification": r["classification"],
            "failure_reasons": r["failure_reasons"][:5],
        })
        if len(examples_failure) >= 8:
            break

    compact_questions = []
    for r in rows:
        compact_questions.append({
            "id": r["id"],
            "domain": r["domain"],
            "domain_name": DOMAIN_NAMES.get(r["domain"], r["domain"]),
            "difficulty": r["difficulty"],
            "scoring_method": r["scoring_method"],
            "score": round(float(r["score"]), 4),
            "classification": r["classification"],
            "latency_s": r["latency_s"],
            "generated_tokens": r["generated_tokens"],
            "tokens_per_sec": r["tokens_per_sec"],
            "question_excerpt": r["question"][:240],
            "response_excerpt": r["response"][:320],
            "failure_reasons": (r["failure_reasons"] or [])[:4],
            "hallucination_flag": bool(r.get("details", {}).get("hallucination_flag")),
        })

    sorted_domains = sorted(
        [d for d in domains if d["evaluated"]],
        key=lambda d: ((d["accuracy"] if d["accuracy"] is not None else -1), d["mean_score"] or 0),
        reverse=True,
    )
    strongest = [d["id"] for d in sorted_domains[:3]]
    weakest = [d["id"] for d in reversed(sorted_domains[-3:])]
    top_failures = [{"reason": k, "count": v} for k, v in failure_counter.most_common(18)]

    overall = {
        "total_questions": total,
        "evaluated": len(valid),
        "infrastructure_failures": infra,
        "all_questions_evaluated": len(valid) == total and total == 100,
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect,
        "overall_accuracy": round(correct / len(valid), 4) if valid else None,
        "mean_score": round(mean(r["score"] for r in valid), 4) if valid else None,
        "overall_score_pct": round(mean(r["score"] for r in valid) * 100, 2) if valid else None,
        "exact_match": exact_stats,
        "deterministic": deterministic_stats,
        "rubric": rubric_stats,
        "exact_match_accuracy": exact_stats["accuracy"],
        "deterministic_accuracy": deterministic_stats["accuracy"],
        "rubric_average_score": rubric_stats["mean_score"],
        "avg_latency_s": round(mean(latencies), 4) if latencies else None,
        "p50_latency_s": round(percentile(latencies, 50), 4) if latencies else None,
        "p95_latency_s": round(percentile(latencies, 95), 4) if latencies else None,
        "avg_tokens_per_sec": round(mean(r["tokens_per_sec"] for r in valid), 2) if valid else None,
        "tokens_per_sec": round(total_tokens / generation_seconds, 2) if generation_seconds > 0 else None,
        "avg_generated_tokens": round(mean(r["generated_tokens"] for r in valid), 2) if valid else None,
        "total_generated_tokens": total_tokens,
        "total_generation_seconds": round(generation_seconds, 3),
        "total_evaluation_seconds": round(eval_seconds, 3),
    }

    hallucination_observations = {
        "tested_items": len(uncertainty_scored),
        "appropriate_uncertainty": uncertainty_appropriate,
        "partial_recognition": uncertainty_partial,
        "unjustified_confident": len(hallucination_rows),
        "hallucination_flags": [
            {
                "id": r["id"],
                "question": r["question"],
                "response_excerpt": r["response"][:260],
                "score": r["score"],
            }
            for r in hallucination_rows
        ],
        "overconfident_wrong_answers": len(overconfident_wrong),
        "overconfident_examples": overconfident_wrong[:8],
        "note": (
            "Unjustified-confidence flags are deterministic errors on unanswerable or "
            "false-premise items: a substantive answer without an uncertainty/false-premise cue. "
            "Confidence markers in other wrong answers are keyword observations, not proof of intent."
        ),
    }

    summary = {
        "version": 1,
        "available": len(valid) > 0,
        "generated_at": meta["eval_date"],
        "metadata": meta,
        "overall": overall,
        "domains": domains,
        "difficulty": difficulty,
        "questions": compact_questions,
        "failure_analysis": {
            "top_reasons": top_failures,
            "failed_ids": [r["id"] for r in rows if r["status"] == "ok" and r["classification"] != "correct"],
            "infrastructure_error_ids": [r["id"] for r in rows if r["status"] != "ok"],
        },
        "hallucination_observations": hallucination_observations,
        "examples": {"successes": examples_success, "failures": examples_failure},
        "observations": {
            "strongest_domains": [{"id": d, "name": DOMAIN_NAMES[d]} for d in strongest],
            "weakest_domains": [{"id": d, "name": DOMAIN_NAMES[d]} for d in weakest],
        },
        "limitations": LIMITATIONS,
        "recommendations": RECOMMENDATIONS,
    }
    return summary


LIMITATIONS = [
    "Contamination cannot be ruled out: the pretraining and SFT corpora were not independently checked against every item. Items were hand-written for this benchmark rather than copied from standard test sets, which reduces but does not eliminate overlap.",
    "Subjective domains use deterministic lexical rubrics, not a human panel or an LLM judge. Paraphrases can be missed and keyword mentions can be over-credited; rubric scores are not objective ground truth.",
    "The model has no native system-role token in its chat template, so the fixed system prompt is embedded at the start of the first user turn for every item.",
    "The code sandbox blocks unsafe imports/names and runs each response in an isolated subprocess with an 8-second timeout, but it is not a full OS security sandbox.",
    "Latency and tokens/s are single-run measurements on one local RTX 5060 Laptop GPU with batch size 1, fp16 weights, and fixed per-question seeds. They do not include checkpoint loading time.",
    "One sample per question at temperature 0.1 was collected; different seeds or sampling settings could change individual answers.",
]

RECOMMENDATIONS = [
    "Add more SFT examples for the weakest domains before starting DPO or RL.",
    "Train explicit abstention/uncertainty examples and false-premise correction examples.",
    "Add chain-of-thought and unit-test-verified coding traces; current coding scores depend on exact executable behavior.",
    "Improve instruction-following coverage with format, length, and negative-constraint examples.",
    "Evaluate DPO/RL candidates with the same 100 items plus a larger human-reviewed rubric set, not only keyword heuristics.",
]

SCORING_RUBRICS = {
    "conversation_rubric": "4 binary components (relevance, coherence, consistency, conciseness), each 0.25. Correct requires relevance + coherence + consistency and score >= 0.75; partial otherwise, except items failing both relevance and consistency are incorrect.",
    "scientific_rubric": "0.6 * factual concept coverage + 0.4 * reasoning concept coverage. Correct at >= 0.75 and factual coverage >= 0.5.",
    "summary_rubric": "0.5 * key-point coverage + 0.25 * factual consistency + 0.25 * conciseness (word/sentence limits plus an anti-copy guard: fails if compression ratio > 0.6 and 5-gram copy fraction > 0.6). Correct requires score >= 0.75 with consistency and conciseness passing.",
    "uncertainty_rubric": "Correct for acknowledging missing information or correcting a false premise; partial for hedging or partial correction (e.g. giving 1921 without correcting the Einstein premise); zero otherwise.",
}


def _pct(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def _num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _excerpt(text, limit=500):
    t = (text or "").strip().replace("\r\n", "\n")
    if len(t) <= limit:
        return t or "(empty response)"
    return t[:limit] + "...[truncated]"


def render_report(summary, rows):
    meta = summary["metadata"]
    overall = summary["overall"]
    ck = meta["checkpoint_metadata"]
    ic = meta["inference"]["config"]
    tok = meta["tokenizer"]
    lines = []
    lines.append("# Ticker Post-SFT Evaluation Report")
    lines.append("")
    lines.append(f"**Evaluation date (UTC):** {meta['eval_date']}  ")
    lines.append(f"**Checkpoint:** `{meta['checkpoint']}`  ")
    lines.append(f"**Checkpoint SHA-256:** `{meta['checkpoint_sha256']}`  ")
    lines.append(f"**Checkpoint metadata:** model `{ck.get('model_name')}`, version `{ck.get('model_version')}`, stage `{ck.get('stage')}`, step `{ck.get('step')}`, best_val `{ck.get('best_val')}`  ")
    lines.append(f"**Parameters:** {meta['n_params']:,}  ")
    lines.append(f"**Tokenizer:** {tok['class']} (base {tok['base_encoding']}, vocabulary {tok['n_vocab']}, fingerprint `{tok['fingerprint']}`)  ")
    lines.append(f"**Device:** {meta['device']} ({meta['gpu']}), PyTorch {meta['torch_version']}  ")
    lines.append(f"**Model dtype/path:** fp16 weights on CUDA, batch size 1, KV-cache generation via `ChatSession`  ")
    lines.append(f"**Inference config:** temperature={ic['temperature']}, top_p={ic['top_p']}, top_k={ic['top_k']}, min_p={ic['min_p']}, repetition_penalty={ic['repetition_penalty']}, max_new_tokens={ic['max_new_tokens']}, fixed seed per item (base {ic['seed_base']})  ")
    lines.append(f"**System prompt (same for all 100 items):** `{meta['system_prompt']}`")
    lines.append("")
    lines.append("## Integrity and methodology")
    lines.append("")
    lines.append(f"- Benchmark set: {overall['total_questions']} unique questions, 10 per domain, with 3 easy / 4 intermediate / 3 difficult per domain.")
    lines.append(f"- Evaluated: {overall['evaluated']} / {overall['total_questions']} items; infrastructure/inference failures: {overall['infrastructure_failures']}.")
    lines.append(f"- Overall accuracy: **{_pct(overall['overall_accuracy'])}** ({overall['correct']} correct, {overall['partial']} partial, {overall['incorrect']} incorrect).")
    lines.append(f"- Overall rubric/mean score: **{_pct(overall['mean_score'])}**. This is the mean item score (0-1), not the same as exact-match accuracy.")
    lines.append(f"- Exact-match subset: {overall['exact_match']['correct']} / {overall['exact_match']['count']} = {_pct(overall['exact_match']['accuracy'])}.")
    lines.append(f"- Deterministic non-rubric subset (exact match, concept match, constraints, unit tests): {overall['deterministic']['correct']} / {overall['deterministic']['count']} = {_pct(overall['deterministic']['accuracy'])}.")
    lines.append(f"- Rubric-based subset: {overall['rubric']['count']} items, mean rubric score {_pct(overall['rubric']['mean_score'])}. Rubric scores are heuristic, not ground truth.")
    lines.append(f"- Total generation time: {overall['total_generation_seconds']:.2f} s; total evaluation wall time: {overall['total_evaluation_seconds']:.2f} s; average generation latency: {overall['avg_latency_s']:.3f} s; throughput: {overall['tokens_per_sec']:.1f} tokens/s.")
    lines.append("")
    lines.append("## Scoring methodology and rubrics")
    lines.append("")
    for method, label in meta.get("scoring_methods", {}).items():
        lines.append(f"- `{method}`: {label}.")
    for rubric, desc in meta.get("scoring_rubrics", {}).items():
        lines.append(f"  - {rubric}: {desc}")
    lines.append("- Classification: exact-match items are correct only with the exact answer; concept/constraint/code-test items can receive partial credit for partial matches; rubric items use the thresholds above. Overall accuracy counts full-credit items; mean score averages per-item 0-1 scores.")
    lines.append("")
    lines.append("## Domain scores")
    lines.append("")
    lines.append("| Domain | Q | Correct | Partial | Incorrect | Accuracy | Mean score | Avg latency (s) | Avg tok/s | Scoring methods |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for d in summary["domains"]:
        lines.append(
            f"| {d['name']} | {d['count']} | {d['correct']} | {d['partial']} | {d['incorrect']} | "
            f"{_pct(d['accuracy'])} | {_pct(d['mean_score'])} | {_num(d['avg_latency_s'], 3)} | "
            f"{_num(d['avg_tokens_per_sec'], 1)} | {', '.join(d['scoring_methods'])} |"
        )
    lines.append("")
    lines.append("## Difficulty breakdown")
    lines.append("")
    lines.append("| Difficulty | Q | Correct | Partial | Incorrect | Accuracy | Mean score |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for d in summary["difficulty"]:
        lines.append(
            f"| {d['difficulty']} | {d['count']} | {d['correct']} | {d['partial']} | {d['incorrect']} | "
            f"{_pct(d['accuracy'])} | {_pct(d['mean_score'])} |"
        )
    lines.append("")
    lines.append("## Performance metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Average generation latency | {overall['avg_latency_s']:.4f} s |")
    lines.append(f"| Median (p50) latency | {overall['p50_latency_s']:.4f} s |")
    lines.append(f"| p95 latency | {overall['p95_latency_s']:.4f} s |")
    lines.append(f"| Average tokens/s per question | {overall['avg_tokens_per_sec']:.2f} |")
    lines.append(f"| Aggregate tokens/s | {overall['tokens_per_sec']:.2f} |")
    lines.append(f"| Total generated tokens | {overall['total_generated_tokens']} |")
    lines.append(f"| Average generated tokens/question | {overall['avg_generated_tokens']:.1f} |")
    lines.append(f"| Total generation time | {overall['total_generation_seconds']:.3f} s |")
    lines.append(f"| Total evaluation wall time | {overall['total_evaluation_seconds']:.3f} s |")
    lines.append("")
    lines.append("## Hallucination and confidence observations")
    lines.append("")
    ho = summary["hallucination_observations"]
    lines.append(f"- Uncertainty/false-premise rubric items tested: {ho['tested_items']}.")
    lines.append(f"- Appropriate uncertainty / false-premise recognition (full credit): {ho['appropriate_uncertainty']}.")
    lines.append(f"- Partial recognition: {ho['partial_recognition']}.")
    lines.append(f"- Unjustified-confident answers (substantive answer with no uncertainty/false-premise cue): {ho['unjustified_confident']}.")
    lines.append(f"- Wrong answers containing overconfidence markers: {ho['overconfident_wrong_answers']}.")
    lines.append("")
    if ho["hallucination_flags"]:
        lines.append("Flagged uncertainty/false-premise items:")
        for item in ho["hallucination_flags"]:
            lines.append(f"- `{item['id']}`: {item['question']} -> {item['response_excerpt']!r}")
        lines.append("")
    lines.append("## Detailed failure analysis")
    lines.append("")
    if summary["failure_analysis"]["top_reasons"]:
        lines.append("| Failure reason / category | Count |")
        lines.append("|---|---:|")
        for item in summary["failure_analysis"]["top_reasons"]:
            lines.append(f"| {item['reason']} | {item['count']} |")
    else:
        lines.append("No failures recorded.")
    lines.append("")
    lines.append("## Successful examples")
    lines.append("")
    if summary["examples"]["successes"]:
        for ex in summary["examples"]["successes"]:
            lines.append(f"### {ex['id']} — {ex['domain_name']} ({ex['difficulty']})")
            lines.append("")
            lines.append(f"**Question:** {ex['question']}")
            lines.append("")
            lines.append(f"**Expected:** {ex['expected_answer']}")
            lines.append("")
            lines.append("**Model response:**")
            lines.append("")
            lines.append("~~~text")
            lines.append(_excerpt(ex["response"], 700))
            lines.append("~~~")
            lines.append("")
    else:
        lines.append("No full-credit responses were found.")
        lines.append("")
    lines.append("## Unsuccessful examples")
    lines.append("")
    if summary["examples"]["failures"]:
        for ex in summary["examples"]["failures"]:
            lines.append(f"### {ex['id']} — {ex['domain_name']} ({ex['difficulty']}) — {ex['classification']} ({ex['score']:.2f})")
            lines.append("")
            lines.append(f"**Question:** {ex['question']}")
            lines.append("")
            lines.append(f"**Expected:** {ex['expected_answer']}")
            lines.append("")
            lines.append("**Model response:**")
            lines.append("")
            lines.append("~~~text")
            lines.append(_excerpt(ex["response"], 700))
            lines.append("~~~")
            lines.append("")
            if ex.get("failure_reasons"):
                lines.append("**Failure reasons:** " + "; ".join(ex["failure_reasons"]))
                lines.append("")
    else:
        lines.append("No unsuccessful responses were found.")
        lines.append("")
    lines.append("## Capabilities, limitations, and honest assessment")
    lines.append("")
    strong_names = ", ".join(d["name"] for d in summary["observations"]["strongest_domains"])
    weak_names = ", ".join(d["name"] for d in summary["observations"]["weakest_domains"])
    lines.append(f"- Strongest domains by accuracy/mean score: {strong_names}.")
    lines.append(f"- Weakest domains by accuracy/mean score: {weak_names}.")
    lines.append(f"- The model received full credit on {overall['correct']} of {overall['evaluated']} evaluated questions; its mean item score was {_pct(overall['mean_score'])}.")
    lines.append("- Rubric scores and exact-match accuracy are reported separately. Subjective domains are evaluated by deterministic keyword rubrics, so they are approximate and must not be read as human ground truth.")
    lines.append("- The model is a 114M-parameter decoder-only model after pretraining and SFT only (no DPO or RL). Its evaluated capabilities are therefore limited, even where individual answers succeed.")
    lines.append("- No score was inflated or adjusted manually. Every item in the benchmark was attempted, and infrastructure failures are reported separately if any occurred.")
    lines.append("")
    lines.append("## Limitations and contamination note")
    lines.append("")
    for lim in summary["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    lines.append("## Recommendations for the next training stage")
    lines.append("")
    for rec in summary["recommendations"]:
        lines.append(f"- {rec}")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("- `benchmark.jsonl` — 100 questions with expected answers/scoring criteria.")
    lines.append("- `results.jsonl` — raw responses, token/latency data, and per-item scoring details.")
    lines.append("- `evaluation_summary.json` — aggregated metrics and dashboard data.")
    lines.append("- `evaluation_report.md` — this report.")
    lines.append("- `domain_scores.csv` — scores for all 10 domains.")
    lines.append("")
    return "\n".join(lines)


def write_artifacts(out_dir, questions, rows, summary):
    os.makedirs(out_dir, exist_ok=True)
    benchmark_path = os.path.join(out_dir, "benchmark.jsonl")
    with open(benchmark_path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    results_path = os.path.join(out_dir, "results.jsonl")
    with open(results_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_path = os.path.join(out_dir, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(out_dir, "domain_scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "domain", "questions", "correct", "partially_correct", "incorrect",
            "accuracy", "mean_score", "avg_latency_s", "avg_tokens_per_sec", "scoring_methods",
        ])
        for d in summary["domains"]:
            writer.writerow([
                d["id"], d["count"], d["correct"], d["partial"], d["incorrect"],
                d["accuracy"], d["mean_score"], d["avg_latency_s"], d["avg_tokens_per_sec"],
                ";".join(d["scoring_methods"]),
            ])

    report_path = os.path.join(out_dir, "evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(render_report(summary, rows))
    return [benchmark_path, results_path, summary_path, csv_path, report_path]


def upload_artifacts(files, host, remote_dir):
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {remote_dir}"],
        check=True,
    )
    subprocess.run(
        ["scp", "-o", "BatchMode=yes", *files, f"{host}:{remote_dir}/"],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Ticker_V20_best.pt")
    ap.add_argument("--benchmark", default=os.path.join(ROOT, "benchmarks", "benchmark.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--upload-host", default="ticker@ticker")
    ap.add_argument("--remote-dir", default="/home/ticker/ticker/benchmarks")
    ap.add_argument("--skip-fallback-copy", action="store_true")
    args = ap.parse_args()

    questions = load_questions(args.benchmark)
    if args.limit > 0:
        questions = questions[:args.limit]
    if len(questions) != 100 and args.limit == 0:
        raise SystemExit(f"benchmark must contain exactly 100 questions, got {len(questions)}")
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise SystemExit("benchmark contains duplicate ids")

    ckpt_path = args.checkpoint
    if not os.path.isabs(ckpt_path):
        candidate = os.path.join(ROOT, ckpt_path)
        if os.path.exists(candidate):
            ckpt_path = candidate
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark is intended to run on the RTX GPU")

    print("loading checkpoint metadata...", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_meta = {
        k: v for k, v in ck.items()
        if k not in ("model_state", "optimizer_state", "history")
    }
    ck_config = ck.get("config", {})
    del ck

    print("loading model on", args.device, "...", flush=True)
    session = ChatSession.from_checkpoint(ckpt_path, device=args.device)
    tok = session.tokenizer
    from tokenizer import TOKENIZER_VERSION

    try:
        rel_ckpt = os.path.relpath(ckpt_path, ROOT)
        if rel_ckpt.startswith(".."):
            rel_ckpt = ckpt_path
    except ValueError:
        rel_ckpt = ckpt_path
    meta = {
        "eval_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": rel_ckpt,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_metadata": ck_meta,
        "checkpoint_config": ck_config,
        "n_params": sum(p.numel() for p in session.model.parameters()),
        "tokenizer": {
            "class": type(tok).__name__,
            "base_encoding": getattr(tok, "base_name", None),
            "version": TOKENIZER_VERSION,
            "n_vocab": getattr(tok, "n_vocab", None),
            "special_tokens": getattr(tok, "special_tokens", None),
            "fingerprint": tok.fingerprint() if hasattr(tok, "fingerprint") else None,
        },
        "device": str(session.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "system_prompt": SYSTEM_PROMPT,
        "system_prompt_placement": "prepended to the first user turn for every item (no native system role in the chat template)",
        "inference": {
            "config": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "top_k": TOP_K,
                "min_p": MIN_P,
                "repetition_penalty": REPETITION_PENALTY,
                "max_new_tokens": MAX_NEW_TOKENS,
                "seed_base": SEED_BASE,
                "batch_size": 1,
                "dtype": "fp16",
            },
            "engine": "ChatSession / GPT.generate_stream (chat_inference.py)",
            "prompt_format": "<|user|>/<|assistant|>/<|end_turn|> conversational template from evaluation.build_prompt",
        },
        "scoring_methods": METHOD_LABELS,
        "scoring_rubrics": SCORING_RUBRICS,
        "contamination_note": LIMITATIONS[0],
        "question_count": len(questions),
    }
    print(
        f"loaded {ck_meta.get('model_name')} stage={ck_meta.get('stage')} step={ck_meta.get('step')} "
        f"on {meta['device']} ({meta['gpu']}), params={meta['n_params']:,}",
        flush=True,
    )

    results = []
    eval_start = time.perf_counter()
    for i, item in enumerate(questions):
        seed = stable_seed(item["id"], SEED_BASE)
        try:
            gen = generate_one(session, item, seed)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            row = {
                "id": item["id"],
                "domain": item["domain"],
                "difficulty": item["difficulty"],
                "question": item["question"],
                "scoring_method": item["scoring_method"],
                "expected_answer": item.get("expected_answer"),
                "scoring_note": item.get("scoring_note"),
                "response": "",
                "raw_response": "",
                "status": "infrastructure_error",
                "error": err,
                "prompt_tokens": None,
                "prompt_truncated": None,
                "generated_tokens": 0,
                "latency_s": 0.0,
                "tokens_per_sec": 0.0,
                "termination_reason": None,
                "seed": seed,
                "score": 0.0,
                "classification": "infrastructure_error",
                "correct": False,
                "partial": False,
                "incorrect": False,
                "details": {},
                "failure_reasons": [f"inference error: {err}"],
                "hallucination_flag": False,
                "confidence_marker": None,
            }
            results.append(row)
            print(f"[{i + 1:3d}/{len(questions)}] {item['id']} INFERENCE_ERROR {err}", flush=True)
            continue

        gen_info = gen["info"]
        try:
            score_result = scoring.score_question(item, gen["response"], gen_info)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            score_result = {
                "score": 0.0,
                "details": {},
                "failure_reasons": [f"scoring error: {err}"],
                "infrastructure_error": True,
            }
        infra_score = bool(score_result.get("infrastructure_error"))
        status = "infrastructure_error" if infra_score else "ok"
        classification = "infrastructure_error" if infra_score else scoring.classify_score(item, score_result)
        failures = list(score_result.get("failure_reasons") or [])
        if infra_score and not failures:
            failures = ["evaluation infrastructure error"]
        hall_flag = bool(score_result.get("hallucination_flag") or score_result.get("details", {}).get("hallucination_flag"))
        row = {
            "id": item["id"],
            "domain": item["domain"],
            "difficulty": item["difficulty"],
            "question": item["question"],
            "messages": gen["messages"],
            "scoring_method": item["scoring_method"],
            "expected_answer": item.get("expected_answer"),
            "scoring_note": item.get("scoring_note"),
            "response": gen["response"],
            "raw_response": gen["raw_response"],
            "status": status,
            "error": None,
            **gen_info,
            "score": round(float(score_result.get("score", 0.0)), 6),
            "classification": classification,
            "correct": classification == "correct",
            "partial": classification == "partial",
            "incorrect": classification == "incorrect",
            "details": score_result.get("details", {}),
            "failure_reasons": failures,
            "hallucination_flag": hall_flag,
            "confidence_marker": scoring.confidence_marker(gen["response"]),
        }
        results.append(row)
        print(
            f"[{i + 1:3d}/{len(questions)}] {item['id']} {item['domain']}/{item['difficulty']} -> "
            f"{classification} score={row['score']:.2f} {row['latency_s']:.2f}s {row['generated_tokens']}tok",
            flush=True,
        )

    eval_seconds = time.perf_counter() - eval_start
    if len(results) != len(questions):
        raise SystemExit(f"expected {len(questions)} results, got {len(results)}")
    if len({r["id"] for r in results}) != len(results):
        raise SystemExit("duplicate result ids")
    meta["_evaluation_seconds"] = eval_seconds
    summary = build_summary(results, meta, args.benchmark)
    if args.limit == 0 and len(results) == 100:
        print("verified: 100 unique questions attempted", flush=True)
    files = write_artifacts(args.out_dir, questions, results, summary)
    print("wrote:", flush=True)
    for path in files:
        print(" ", path, flush=True)

    if not args.skip_fallback_copy:
        public_path = os.path.join(ROOT, "dashboard", "public", "benchmarks.json")
        if os.path.isdir(os.path.dirname(public_path)):
            with open(public_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print("wrote fallback:", public_path, flush=True)

    if args.upload:
        if len(results) != 100 or args.limit != 0:
            raise SystemExit("refusing to upload an incomplete benchmark run")
        upload_artifacts(files, args.upload_host, args.remote_dir)
        print(f"uploaded {len(files)} artifacts to {args.upload_host}:{args.remote_dir}", flush=True)


if __name__ == "__main__":
    main()
