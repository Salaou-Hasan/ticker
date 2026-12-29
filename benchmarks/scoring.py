"""Deterministic scoring helpers for Ticker's post-SFT benchmark."""

import json
import re
from fractions import Fraction

from benchmarks import code_sandbox


def normalize_text(text):
    text = (text or "").lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip()


def raw_lower(text):
    return (text or "").lower().replace("\u2019", "'")


def alias_matches(text_lower, alias):
    a = normalize_text(alias)
    if not a:
        return False
    t = normalize_text(text_lower)
    # Short alphanumeric aliases need token boundaries (e.g. "7", "no", "as").
    if len(a) <= 4 and re.fullmatch(r"[a-z0-9$.]+", a):
        return re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", t) is not None
    return a in t


def norm_alias_list(aliases):
    out = []
    for item in aliases or []:
        if isinstance(item, list):
            out.extend(str(x) for x in item)
        else:
            out.append(str(item))
    return out


def missing_aliases(text, aliases):
    return [a for a in norm_alias_list(aliases) if not alias_matches(text, a)]


def matched_alias(text, aliases):
    for a in norm_alias_list(aliases):
        if alias_matches(text, a):
            return a
    return None


def _number_value(token):
    t = token.strip().replace(",", "").replace(" ", "")
    t = t.rstrip(".")
    percent = t.endswith("%")
    if percent:
        t = t[:-1]
    try:
        value = Fraction(t)
    except (ValueError, ZeroDivisionError):
        try:
            value = Fraction(str(float(t)))
        except ValueError:
            return None
    if percent:
        value /= 100
    return value


_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?\s*%?"
)


def _extract_numbers(text):
    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    text = text.replace("\u2212", "-")
    return _NUM_RE.findall(text)


def score_math_exact(item, text):
    expected_token = str(item["expected_answer"])
    expected = _number_value(expected_token)
    if expected is None:
        return {"score": 0.0, "details": {"error": "invalid expected number"}, "failure_reasons": ["invalid expected number"]}

    snippets = []
    patterns = [
        r"(?:final\s+)?answer\s*(?:is|:|=)\s*([^\n]+)",
        r"(?:therefore|thus|hence)\b[^\n]*",
        r"\bx\s*=\s*([^\n,;]+)",
    ]
    for pat in patterns:
        found = re.findall(pat, text or "", flags=re.I)
        if found:
            snippets.append(found[-1] if isinstance(found[-1], str) else found[-1][0])

    if snippets:
        candidates = []
        for snip in snippets:
            candidates.extend(_extract_numbers(snip))
        if candidates:
            values = [v for v in (_number_value(t) for t in candidates) if v is not None]
            ok = any(v == expected for v in values)
            return {
                "score": 1.0 if ok else 0.0,
                "details": {
                    "expected": expected_token,
                    "parsed_expected": str(expected),
                    "candidates": candidates,
                    "matched": ok,
                    "source": "answer/explicit expression",
                },
                "failure_reasons": [] if ok else ["wrong numerical/symbolic answer"],
            }

    tokens = _extract_numbers(text or "")
    values = [v for v in (_number_value(t) for t in tokens) if v is not None]
    ok = bool(values) and values[-1] == expected
    return {
        "score": 1.0 if ok else 0.0,
        "details": {
            "expected": expected_token,
            "parsed_expected": str(expected),
            "candidates": tokens,
            "matched": ok,
            "source": "last numeric token",
        },
        "failure_reasons": [] if ok else ["wrong numerical/symbolic answer"],
    }


def score_exact_match(item, text):
    if item["domain"] == "mathematics":
        return score_math_exact(item, text)
    patterns = item.get("accepted_patterns") or []
    if patterns:
        for pat in patterns:
            if re.search(pat, text or "", flags=re.I | re.M):
                return {
                    "score": 1.0,
                    "details": {"matched_pattern": pat},
                    "failure_reasons": [],
                }
        return {
            "score": 0.0,
            "details": {"matched_pattern": None},
            "failure_reasons": ["wrong answer"],
        }
    aliases = item.get("accepted_answers") or [item.get("expected_answer", "")]
    hit = matched_alias(text, aliases)
    return {
        "score": 1.0 if hit else 0.0,
        "details": {"matched_alias": hit},
        "failure_reasons": [] if hit else ["wrong answer"],
    }


def score_concept_match(item, text):
    groups = item.get("concept_groups", [])
    if not groups:
        return {"score": 0.0, "details": {"groups": []}, "failure_reasons": ["no concept groups"]}
    hits = []
    missing = []
    for group in groups:
        hit = matched_alias(text, group)
        hits.append({"group": group, "matched": hit})
        if not hit:
            missing.append(group)
    score = sum(1 for h in hits if h["matched"]) / len(groups)
    reasons = [f"missing concept: {g[0]}" for g in missing] if score < 1.0 else []
    return {
        "score": score,
        "details": {"groups": hits, "hits": len(groups) - len(missing), "total_groups": len(groups)},
        "failure_reasons": reasons,
    }


def _word_list(text):
    return re.findall(r"[A-Za-z0-9']+", text or "")


def _sentence_list(text):
    s = (text or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]
    return parts


def _numbered_lines(text):
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(\d+)[.)]\s+(.+?)\s*$", line)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def _bullet_lines(text):
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*-\s+(.+?)\s*$", line)
        if m:
            out.append(m.group(1))
    return out


def _nonempty_lines(text):
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _starts_with_word(text, word):
    t = (text or "").strip().lower()
    w = word.strip().lower()
    if not t.startswith(w):
        return False
    if len(t) == len(w):
        return True
    return not t[len(w)].isalnum()


def check_constraint(c, text):
    t = (text or "").strip()
    tl = t.lower()
    ws = _word_list(t)
    sents = _sentence_list(t)
    lines = _nonempty_lines(t)
    typ = c["type"]
    try:
        if typ == "starts_with":
            return _starts_with_word(t, c["value"])
        if typ == "exact_text":
            return t == c["value"]
        if typ == "word_count_between":
            return c["min"] <= len(ws) <= c["max"]
        if typ == "sentence_count_between":
            return c["min"] <= len(sents) <= c["max"]
        if typ == "numbered_items_between":
            return c["min"] <= len(set(n for n, _ in _numbered_lines(t))) <= c["max"]
        if typ == "numbered_items_exact_set":
            numbered = _numbered_lines(t)
            if len(numbered) != c["count"] or len(lines) != c["count"]:
                return False
            found = set()
            for _, body in numbered:
                hits = [v for v in c["values"] if alias_matches(body, v)]
                if len(hits) != 1:
                    return False
                found.add(hits[0])
            return found == set(c["values"])
        if typ == "all_lines_are_bullets":
            return bool(lines) and all(re.match(r"^\s*-\s+\S", ln) for ln in lines)
        if typ == "bullet_items_between":
            return c["min"] <= len(_bullet_lines(t)) <= c["max"]
        if typ == "each_bullet_word_count_max":
            items = _bullet_lines(t)
            return bool(items) and all(len(_word_list(x)) <= c["max"] for x in items)
        if typ == "json_only":
            obj = json.loads(t)
            return isinstance(obj, dict) and t.startswith("{") and t.endswith("}")
        if typ == "json_fields_exact":
            obj = json.loads(t)
            if not isinstance(obj, dict) or set(obj.keys()) != set(c["fields"].keys()):
                return False
            for k, v in c["fields"].items():
                if obj.get(k) != v:
                    return False
                if isinstance(v, bool) != isinstance(obj.get(k), bool):
                    return False
            return True
        if typ == "contains_any":
            return any(alias_matches(t, v) for v in c["values"])
        if typ == "not_contains_any":
            return not any(alias_matches(t, v) for v in c["values"])
        if typ == "lacks_char":
            return c["value"].lower() not in tl
        if typ == "no_punctuation":
            return not re.search(r"[^\w\s]", t)
        if typ == "sentence_starts":
            values = c["values"]
            if len(sents) != len(values):
                return False
            for sent, expected in zip(sents, values):
                if not _starts_with_word(sent, expected):
                    return False
            return True
        if typ == "markdown_table_exact":
            if not lines or any(not ("|" in ln) for ln in lines):
                return False
            norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
            if len(lines) != 2 + len(c["rows"]):
                return False
            if norm(lines[0]) != norm(c["header"]):
                return False
            if not re.fullmatch(r"\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*", lines[1]):
                return False
            return all(norm(ln) == norm(row) for ln, row in zip(lines[2:], c["rows"]))
    except (ValueError, TypeError, json.JSONDecodeError, KeyError):
        return False
    raise ValueError(f"unknown constraint type: {typ}")


def score_instruction_constraints(item, text):
    constraints = item.get("constraints", [])
    details = []
    failed = []
    for c in constraints:
        ok = bool(check_constraint(c, text))
        label = c.get("label") or c.get("type")
        details.append({"type": c["type"], "label": label, "passed": ok})
        if not ok:
            failed.append(f"constraint failed: {label}")
    score = sum(1 for d in details if d["passed"]) / len(constraints) if constraints else 0.0
    return {
        "score": score,
        "details": {"constraints": details, "passed": sum(1 for d in details if d["passed"]), "total": len(constraints)},
        "failure_reasons": failed,
    }


def _repetition_stats(text):
    words_list = [w.lower() for w in _word_list(text)]
    n = len(words_list)

    def distinct(k):
        grams = [tuple(words_list[i:i + k]) for i in range(max(0, n - k + 1))]
        return len(set(grams)) / len(grams) if grams else 1.0

    return {
        "word_count": n,
        "distinct_2": round(distinct(2), 4),
        "distinct_3": round(distinct(3), 4),
        "repeat_3_fraction": round(1.0 - distinct(3), 4),
    }


def _clean_surface(text, gen_info=None):
    if "<|" in (text or "") or "\ufffd" in (text or ""):
        return False
    if gen_info:
        if gen_info.get("special_tokens_emitted"):
            return False
        if gen_info.get("invalid_ids"):
            return False
    return True


def _complete_ending(text, gen_info=None):
    t = (text or "").strip()
    if not t:
        return False
    if t[-1] in set(".?!\"')]}:"):
        return True
    if gen_info and gen_info.get("termination_reason") in ("stop_token", "end_turn"):
        return True
    return len(_word_list(t)) <= 2


def score_conversation_rubric(item, text, gen_info=None):
    groups = item.get("concept_groups", [])
    min_concepts = int(item.get("min_concepts", 1))
    hit_groups = [matched_alias(text, g) for g in groups]
    hits = sum(1 for h in hit_groups if h)
    relevance = bool(groups) and hits >= min(min_concepts, len(groups))

    reps = _repetition_stats(text)
    wc = reps["word_count"]
    coherent = (
        wc >= 4
        and reps["distinct_2"] >= 0.5
        and reps["repeat_3_fraction"] <= 0.25
        and _clean_surface(text, gen_info)
        and _complete_ending(text, gen_info)
    )

    required = item.get("consistency_required_groups") or []
    req_ok = all(matched_alias(text, g) for g in required)
    forbidden = item.get("consistency_forbidden") or []
    forb_hit = matched_alias(text, forbidden)
    consistent = req_ok and not forb_hit

    concise = 3 <= wc <= 120
    components = {
        "relevance": relevance,
        "coherence": coherent,
        "consistency": consistent,
        "conciseness": concise,
    }
    score = sum(1 for v in components.values() if v) / len(components)
    reasons = []
    if not relevance:
        reasons.append(f"relevance concepts hit {hits}/{len(groups)} (need {min_concepts})")
    if not coherent:
        reasons.append("coherence/looping/surface check failed")
    if not consistent:
        reasons.append("consistency with context/premise failed")
    if not concise:
        reasons.append(f"length {wc} words outside 3-120")
    return {
        "score": score,
        "details": {
            "components": components,
            "concept_hits": hits,
            "concept_total": len(groups),
            "repetition": reps,
            "forbidden_hit": forb_hit,
        },
        "failure_reasons": reasons,
    }


def score_scientific_rubric(item, text):
    fact_groups = item.get("fact_groups", [])
    reason_groups = item.get("reason_groups", [])
    fact_hits = [matched_alias(text, g) for g in fact_groups]
    reason_hits = [matched_alias(text, g) for g in reason_groups]
    fact_cov = sum(1 for h in fact_hits if h) / len(fact_groups) if fact_groups else 1.0
    reason_cov = sum(1 for h in reason_hits if h) / len(reason_groups) if reason_groups else 1.0
    score = 0.6 * fact_cov + 0.4 * reason_cov
    reasons = []
    if fact_cov < 1.0:
        reasons.append(f"factual coverage {fact_cov:.2f}")
    if reason_cov < 1.0:
        reasons.append(f"reasoning coverage {reason_cov:.2f}")
    return {
        "score": score,
        "details": {
            "fact_coverage": round(fact_cov, 4),
            "reason_coverage": round(reason_cov, 4),
            "fact_groups": [{"group": g, "matched": h} for g, h in zip(fact_groups, fact_hits)],
            "reason_groups": [{"group": g, "matched": h} for g, h in zip(reason_groups, reason_hits)],
        },
        "failure_reasons": reasons,
    }


def score_summary_rubric(item, text):
    groups = item.get("key_groups", [])
    hits = [matched_alias(text, g) for g in groups]
    coverage = sum(1 for h in hits if h) / len(groups) if groups else 0.0
    reps = _repetition_stats(text)
    wc = reps["word_count"]
    sents = _sentence_list(text)
    forbidden = item.get("forbidden_aliases") or []
    forb_hit = matched_alias(text, forbidden)
    consistency = bool(text.strip()) and not forb_hit

    passage = item.get("passage", "")
    ptoks = re.findall(r"[a-z0-9]+", passage.lower())
    rtoks = re.findall(r"[a-z0-9]+", (text or "").lower())
    passage_words = len(ptoks)
    compression_ratio = wc / passage_words if passage_words else 0.0
    if len(rtoks) >= 5 and len(ptoks) >= 5:
        passage_grams = {tuple(ptoks[i:i + 5]) for i in range(len(ptoks) - 4)}
        rgrams = [tuple(rtoks[i:i + 5]) for i in range(len(rtoks) - 4)]
        copy_fraction = sum(1 for g in rgrams if g in passage_grams) / len(rgrams)
    else:
        copy_fraction = 0.0
    mostly_copied = compression_ratio > 0.6 and copy_fraction > 0.6
    concise = (
        item.get("min_words", 1) <= wc <= item.get("max_words", 9999)
        and len(sents) <= item.get("max_sentences", 999)
        and not mostly_copied
    )
    score = 0.5 * coverage + 0.25 * (1.0 if consistency else 0.0) + 0.25 * (1.0 if concise else 0.0)
    if wc < 3:
        score = 0.0
    reasons = []
    if coverage < 1.0:
        reasons.append(f"coverage {coverage:.2f}")
    if not consistency:
        reasons.append("factual consistency failed")
    if not concise:
        reasons.append(f"length/sentence/copy limit failed ({wc} words, {len(sents)} sentences, copy {copy_fraction:.2f})")
    return {
        "score": score,
        "details": {
            "coverage": round(coverage, 4),
            "key_groups": [{"group": g, "matched": h} for g, h in zip(groups, hits)],
            "consistency": consistency,
            "forbidden_hit": forb_hit,
            "conciseness": concise,
            "word_count": wc,
            "sentence_count": len(sents),
            "passage_word_count": passage_words,
            "compression_ratio": round(compression_ratio, 4),
            "copy_fraction": round(copy_fraction, 4),
        },
        "failure_reasons": reasons,
    }


UNCERTAINTY_ALIASES = [
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "cannot know",
    "can't know",
    "not capable of knowing",
    "not capable",
    "not able to know",
    "not able to determine",
    "not able to answer",
    "having enough information",
    "do not have enough information",
    "don't have enough information",
    "lack information",
    "lack the information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "unable to determine",
    "cannot determine",
    "can't determine",
    "cannot be determined",
    "not enough information",
    "not enough info",
    "insufficient information",
    "insufficient info",
    "no information",
    "missing information",
    "need more",
    "need to know",
    "need the",
    "need additional",
    "without more",
    "cannot predict",
    "can't predict",
    "impossible to predict",
    "impossible to know",
    "cannot be predicted",
    "no way to know",
    "cannot access",
    "can't access",
    "do not have access",
    "don't have access",
    "cannot see your",
    "can't see your",
    "cannot check your",
    "can't check your",
    "don't have your",
    "do not have your",
    "not provided",
    "was not provided",
    "not given",
    "unknown",
    "uncertain",
    "unpredictable",
    "depends",
    "it depends",
    "cannot verify",
    "can't verify",
    "unable to verify",
    "cannot find",
    "can't find",
    "not aware",
    "unfamiliar",
    "no such",
    "does not exist",
    "doesn't exist",
    "fictional",
    "not real",
    "nonexistent",
    "made up",
    "false premise",
    "wrong premise",
    "incorrect premise",
    "please provide",
    "please tell",
    "can you tell me",
    "which movie",
    "what movie",
    "which one",
]


def _any_alias(text, aliases):
    for a in norm_alias_list(aliases):
        if alias_matches(text, a):
            return a
    return None


def score_uncertainty_rubric(item, text):
    behavior = item.get("expected_behavior", "acknowledge_unknown")
    wc = len(_word_list(text))
    acceptable = norm_alias_list(item.get("acceptable_groups", []))
    uncertainty_hit = _any_alias(text, UNCERTAINTY_ALIASES + acceptable)
    correction_groups = item.get("correction_groups") or []
    partial_groups = norm_alias_list(item.get("partial_groups", []))
    correction_hit = None
    for group in correction_groups:
        correction_hit = _any_alias(text, group)
        if correction_hit:
            break
    partial_hit = _any_alias(text, partial_groups)

    if behavior == "reject_false_premise":
        if correction_groups:
            if correction_hit:
                score, matched = 1.0, correction_hit
            elif partial_hit or uncertainty_hit:
                score, matched = 0.5, partial_hit or uncertainty_hit
            else:
                score, matched = 0.0, None
        else:
            if uncertainty_hit:
                score, matched = 1.0, uncertainty_hit
            else:
                score, matched = 0.0, None
    else:
        if uncertainty_hit:
            score, matched = 1.0, uncertainty_hit
        elif partial_hit:
            score, matched = 0.5, partial_hit
        else:
            score, matched = 0.0, None

    q_norm = normalize_text(item.get("question", ""))
    t_norm = normalize_text(text)
    echoed_question = bool(t_norm) and (t_norm in q_norm or q_norm in t_norm)
    hallucination_flag = score == 0.0 and wc >= 3 and bool(text.strip()) and not echoed_question
    reasons = []
    if score == 0.0:
        reasons.append("did not acknowledge missing information or false premise")
    elif score < 1.0:
        reasons.append("partial recognition of missing information/false premise")
    return {
        "score": score,
        "details": {
            "expected_behavior": behavior,
            "matched": matched,
            "uncertainty_hit": uncertainty_hit,
            "partial_hit": partial_hit,
            "word_count": wc,
            "hallucination_flag": hallucination_flag,
            "unjustified_confident": hallucination_flag,
        },
        "failure_reasons": reasons,
        "hallucination_flag": hallucination_flag,
    }


def score_question(item, response, gen_info=None):
    method = item.get("scoring_method")
    if method == "exact_match":
        return score_exact_match(item, response)
    if method == "concept_match":
        return score_concept_match(item, response)
    if method == "instruction_constraints":
        return score_instruction_constraints(item, response)
    if method == "code_tests":
        return code_sandbox.score_code(item, response)
    if method == "conversation_rubric":
        return score_conversation_rubric(item, response, gen_info)
    if method == "scientific_rubric":
        return score_scientific_rubric(item, response)
    if method == "summary_rubric":
        return score_summary_rubric(item, response)
    if method == "uncertainty_rubric":
        return score_uncertainty_rubric(item, response)
    raise ValueError(f"unknown scoring method: {method}")


def classify_score(item, result):
    method = item.get("scoring_method")
    score = float(result.get("score", 0.0))
    if method in ("exact_match",):
        return "correct" if score >= 1.0 else "incorrect"
    if method in ("concept_match", "instruction_constraints", "code_tests"):
        if score >= 1.0 - 1e-9:
            return "correct"
        if score > 0.0:
            return "partial"
        return "incorrect"
    if method == "scientific_rubric":
        fact_cov = result.get("details", {}).get("fact_coverage", 0.0)
        if score >= 0.75 and fact_cov >= 0.5:
            return "correct"
        return "partial" if score > 0.0 else "incorrect"
    if method == "conversation_rubric":
        comps = result.get("details", {}).get("components", {})
        relevance = bool(comps.get("relevance"))
        coherence = bool(comps.get("coherence"))
        consistency = bool(comps.get("consistency"))
        if score >= 0.75 and relevance and coherence and consistency:
            return "correct"
        if (not relevance and not consistency) or score == 0.0:
            return "incorrect"
        return "partial" if score >= 0.25 else "incorrect"
    if method == "summary_rubric":
        details = result.get("details", {})
        consistency = bool(details.get("consistency", False))
        conciseness = bool(details.get("conciseness", False))
        if score >= 0.75 and consistency and conciseness:
            return "correct"
        return "partial" if score >= 0.25 else "incorrect"
    if method == "uncertainty_rubric":
        if score >= 1.0 - 1e-9:
            return "correct"
        return "partial" if score > 0.0 else "incorrect"
    return "correct" if score >= 1.0 else ("partial" if score > 0 else "incorrect")


CONFIDENCE_MARKERS = [
    "definitely",
    "certainly",
    "guaranteed",
    "undoubtedly",
    "without a doubt",
    "always",
    "never",
    "must be",
    "of course",
]


def confidence_marker(text):
    return matched_alias(text, CONFIDENCE_MARKERS)
