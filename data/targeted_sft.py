"""Deterministic, verified synthetic SFT data for Ticker's targeted mix.

Every example produced here is checked before it is yielded:

* instruction-following examples pass a local constraint checker;
* coding examples are executed against unit tests;
* math/logic answers are computed or solved programmatically;
* summarization examples meet compression/anti-copy limits;
* uncertainty/memory/reading examples are checked for the required behavior.

The module uses only the Python standard library so the Kaggle notebook can
import it directly (``data_prep.py`` does this during SFT cache construction).
"""

import builtins
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter
from fractions import Fraction

DEFAULT_SEED = 1337

CATEGORIES = (
    "instruction_following",
    "coding_programming",
    "mathematics",
    "logical_reasoning",
    "scientific_reasoning",
    "general_knowledge",
    "summarization",
    "uncertainty_hallucination",
    "multi_turn_memory",
    "reading_comprehension",
    "compositional",
)


def _conv(user, assistant):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def _norm(s):
    return " ".join((s or "").strip().lower().split())


def _conv_key(conv):
    return "\n".join(f"{m['role']}:{_norm(m['content'])}" for m in conv)


def answer_hash(text):
    """Stable short hash used to verify fact-bank answers without duplication."""
    payload = (text or "").strip().encode("utf-8")
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def _words(text):
    return re.findall(r"[A-Za-z0-9']+", text or "")


def _sentences(text):
    s = (text or "").strip()
    if not s:
        return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]


def _ngrams(text, n=5):
    toks = _norm(text).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def summary_metrics(source, summary):
    """Return compression ratio, 5-gram copy fraction, sentence and word counts."""
    src_words = _norm(source).split()
    sum_words = _norm(summary).split()
    compression = len(sum_words) / max(1, len(src_words))
    sum_grams = _ngrams(summary, 5)
    src_grams = _ngrams(source, 5)
    copy_fraction = (len(sum_grams & src_grams) / len(sum_grams)) if sum_grams else 0.0
    return {
        "compression_ratio": compression,
        "copy_fraction": copy_fraction,
        "sentence_count": len(_sentences(summary)),
        "word_count": len(_words(summary)),
    }


def check_constraints(text, constraints):
    """Reusable deterministic constraint verifier for generated instruction data."""
    text = (text or "").strip()
    for c in constraints:
        kind = c["type"]
        if kind == "exact_words":
            if len(_words(text)) != c["n"]:
                return False
        elif kind == "range_words":
            n = len(_words(text))
            if not (c["min"] <= n <= c["max"]):
                return False
        elif kind == "max_words":
            if len(_words(text)) > c["n"]:
                return False
        elif kind == "exact_sentences":
            if len(_sentences(text)) != c["n"]:
                return False
        elif kind == "starts_with":
            if not text.lower().startswith(c["phrase"].lower()):
                return False
        elif kind == "ends_with":
            if not text.lower().rstrip(".!?").endswith(c["phrase"].lower().rstrip(".!?")):
                return False
        elif kind == "includes":
            if c["phrase"].lower() not in text.lower():
                return False
        elif kind == "excludes_word":
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(c["word"]) + r"(?![A-Za-z0-9])", text, re.I):
                return False
        elif kind == "excludes_letter":
            if c["letter"].lower() in text.lower():
                return False
        elif kind == "lowercase":
            if text != text.lower():
                return False
        elif kind == "no_punctuation":
            if re.search(r"[^\w\s]", text):
                return False
        elif kind == "exact_text":
            if text != c["text"]:
                return False
        elif kind == "json_only":
            try:
                parsed = json.loads(text)
            except Exception:
                return False
            if not isinstance(parsed, dict) or parsed != c["obj"]:
                return False
        elif kind == "numbered_items":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if len(lines) != len(c["items"]):
                return False
            found = []
            for i, ln in enumerate(lines, 1):
                m = re.match(r"^" + str(i) + r"[.)]\s+(.+)$", ln)
                if not m:
                    return False
                found.append(_norm(m.group(1)).rstrip("."))
            expected = [_norm(x) for x in c["items"]]
            if len(set(found)) != len(set(expected)) or set(found) != set(expected):
                return False
        elif kind == "bullets":
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if len(lines) != c["n"] or not all(ln.startswith("- ") for ln in lines):
                return False
            if any(len(_words(ln[2:])) > c.get("max_words_per_item", 99) for ln in lines):
                return False
        elif kind == "markdown_table":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if len(lines) != len(c["rows"]) + 2:
                return False
            if "|" not in lines[0] or not re.match(r"^\|?[\s:-]+\|[\s|:-]*$", lines[1]):
                return False
            for row, line in zip(c["rows"], lines[2:]):
                cells = [x.strip() for x in line.strip("|").split("|")]
                if cells != list(row):
                    return False
        else:
            return False
    return True


def _unique_examples(candidates):
    """Yield unique-by-conversation examples from a (conv, meta) generator."""
    seen = set()
    for conv, meta in candidates:
        key = _conv_key(conv)
        if key in seen:
            continue
        seen.add(key)
        yield conv, meta


def _iter_category(category, limit, seed):
    if category == "instruction_following":
        return _iter_instruction(seed, limit)
    if category == "coding_programming":
        return _iter_coding(seed, limit)
    if category == "mathematics":
        return _iter_math(seed, limit)
    if category == "logical_reasoning":
        return _iter_logic(seed, limit)
    if category == "scientific_reasoning":
        return _iter_science(seed, limit)
    if category == "general_knowledge":
        return _iter_general_knowledge(seed, limit)
    if category == "summarization":
        return _iter_summarization(seed, limit)
    if category == "uncertainty_hallucination":
        return _iter_uncertainty(seed, limit)
    if category == "multi_turn_memory":
        return _iter_memory(seed, limit)
    if category == "reading_comprehension":
        return _iter_reading(seed, limit)
    if category == "compositional":
        return _iter_compositional(seed, limit)
    raise ValueError(f"Unknown targeted SFT category: {category}")


def _template_family(category, conv, meta):
    """Coarse generator family used for family-held-out generalization splits."""
    meta = meta or {}
    prompt = (conv[0].get("content") if conv else "") or ""
    answer = (conv[-1].get("content") if conv else "") or ""
    if category == "instruction_following":
        cts = sorted({c.get("type", "?") for c in meta.get("constraints") or []})
        return "if_" + ("_".join(cts) if cts else "unknown")
    if category == "coding_programming":
        fn = meta.get("function_name") or "unknown"
        if meta.get("verifier") == "fixed_catalog":
            return "code_catalog_" + fn
        return "code_" + re.sub(r"_.*$", "", fn)
    if category == "mathematics":
        low = prompt.lower()
        if "solve for x" in low:
            return "math_linear_equation"
        if "probability" in low or "marble" in low:
            return "math_probability"
        if "simple interest" in low:
            return "math_interest"
        if "percent increase" in low or "after a" in low and "increase" in low:
            return "math_percent_increase"
        if "sale price" in low or "discount" in low:
            return "math_discount"
        if "% of" in low or "percent of" in low:
            return "math_percent"
        if "triangle" in low and "area" in low:
            return "math_triangle_area"
        if "rectangle" in low and "area" in low:
            return "math_rectangle_area"
        if "rectangle" in low and "perimeter" in low:
            return "math_rectangle_perimeter"
        if "average" in low:
            return "math_average"
        if "sequence" in low or "pattern" in low:
            return "math_sequence"
        if "miles per hour" in low and "how far" in low:
            return "math_distance"
        if "how many hours" in low or "hours does the trip" in low:
            return "math_time"
        if "apples cost" in low or "cost" in low and "each" in low:
            return "math_unit_price"
        if "delivery fee" in low or "total cost" in low:
            return "math_word_cost"
        if "boxes" in low and "in all" in low or "are in" in low and "box" in low:
            return "math_word_multiplication"
        if "gave away" in low or "left" in low:
            return "math_word_subtraction"
        if "buys" in low or "have now" in low:
            return "math_word_addition"
        if "fraction" in low:
            return "math_fraction_addition"
        if "+" in prompt:
            return "math_addition"
        if "-" in prompt:
            return "math_subtraction"
        if "*" in prompt or "multiply" in low or "product" in low:
            return "math_multiplication"
        if "/" in prompt or "divide" in low:
            return "math_division"
        return "math_other"
    if category == "logical_reasoning":
        low = prompt.lower()
        if "sit" in low and "row" in low:
            return "logic_seating"
        if "knight" in low or "knave" in low:
            return "logic_knights"
        if low.startswith("all ") or "can we conclude" in low or "can any" in low:
            return "logic_syllogism"
        if "pattern" in low:
            return "logic_sequence"
        if "day of the week" in low:
            return "logic_day"
        return "logic_ordering"
    if category == "scientific_reasoning":
        # Keep a concept-level family so contextual paraphrases stay together.
        return "science_" + str(meta.get("answer_hash") or answer_hash(_norm(answer)))[:16]
    if category == "general_knowledge":
        low = prompt.lower()
        if "larger by" in low or "ranks higher" in low:
            return "gk_ranking"
        return "gk_fact_" + str(meta.get("answer_hash") or answer_hash(_norm(answer)))[:16]
    if category == "summarization":
        low = prompt.lower()
        if "volunteers" in low:
            return "sum_repair"
        if "students at" in low:
            return "sum_school"
        if "opened a new" in low:
            return "sum_venue"
        if "weather" in low or "storm" in low or "rain" in low:
            return "sum_weather"
        if "library" in low or "book" in low:
            return "sum_library"
        return "sum_other"
    if category == "uncertainty_hallucination":
        beh = meta.get("expected_behavior")
        if beh == "reject_false_premise":
            return "unc_false_premise"
        if beh == "answer":
            return "unc_answer_control"
        low = prompt.lower()
        if "study" in low or "verify" in " ".join(meta.get("must_include") or []).lower():
            return "unc_unverifiable"
        if "best" in low:
            return "unc_subjective"
        if "temperature" in low and "will" in low:
            return "unc_future"
        if any(w in low for w in ["my phone", "home address", "date of birth", "mother", "bank", "email", "password"]):
            return "unc_private"
        return "unc_underdetermined"
    if category == "multi_turn_memory":
        low = prompt.lower()
        if meta.get("expected_behavior") == "ask_missing":
            return "mem_missing"
        if "allergic" in low:
            return "mem_allergy"
        if "moved to" in low or "actually" in low:
            return "mem_update"
        if "code" in low:
            return "mem_code"
        if "year" in low or "old" in low:
            return "mem_age"
        if "live in" in low:
            return "mem_profile"
        return "mem_name"
    if category == "reading_comprehension":
        if meta.get("expected_behavior") == "not_stated":
            return "rc_not_stated"
        low = prompt.lower()
        if "if it rains" in low and "what should visitors bring" in low:
            return "rc_multihop"
        if "separately" in low:
            return "rc_distractor"
        if "price of" in low:
            return "rc_paraphrase_price"
        if "what time does it end" in low or "lasts" in low:
            return "rc_inference_duration"
        if "shop" in low or "discount" in low:
            return "rc_shop"
        if "planted" in low or "garden" in low:
            return "rc_garden"
        if "coach" in low or "team" in low or "game" in low:
            return "rc_team"
        if "meeting" in low or "residents" in low:
            return "rc_meeting"
        if "answer with only" in low:
            return "rc_exact"
        if "organized a" in low:
            return "rc_event"
        return "rc_other"
    if category == "compositional":
        return meta.get("family") or "comp_" + meta.get("subtype", "unknown")
    return category


def iter_targeted(category, limit, seed=DEFAULT_SEED, with_meta=False):
    """Yield verified examples for one category (optionally with verifier metadata)."""
    unique = _unique_examples(_iter_category(category, limit, seed))
    n = 0
    for conv, meta in unique:
        meta = dict(meta or {})
        meta.setdefault("family", _template_family(category, conv, meta))
        yield (conv, meta) if with_meta else conv
        n += 1
        if n >= limit:
            break


def generate_examples(category, count, seed=DEFAULT_SEED):
    """Return up to ``count`` verified conversations for a targeted category."""
    return list(iter_targeted(category, count, seed=seed, with_meta=False))


# ---------------------------------------------------------------------------
# Instruction following / constraints
# ---------------------------------------------------------------------------

_ADJ = ["calm", "bright", "quiet", "gentle", "warm", "cool", "soft", "fresh", "clear", "simple",
        "happy", "tidy", "brave", "kind", "lively", "steady", "sunny", "smooth", "clean", "cheerful"]
_ANIMALS = ["cat", "dog", "fox", "owl", "bear", "rabbit", "horse", "dolphin", "eagle", "turtle",
            "penguin", "tiger", "whale", "frog", "deer", "wolf", "sparrow", "otter", "panda", "goat"]
_VERBS = ["sleeps", "waits", "drifts", "shines", "rests", "hums", "rises", "floats", "turns", "sings",
          "walks", "looks", "moves", "glows", "plays"]
_ADVERBS = ["softly", "quietly", "slowly", "brightly", "gently", "happily", "calmly", "safely",
            "evenly", "steadily"]
_PLACES = ["park", "library", "beach", "market", "museum", "garden", "station", "harbor", "forest",
           "village", "island", "bridge", "cafe", "school", "theater", "meadow", "courtyard", "hill"]
_OBJECTS = ["lamp", "chair", "table", "bicycle", "guitar", "clock", "mirror", "camera", "backpack",
            "umbrella", "kettle", "lantern", "pillow", "notebook", "plant", "basket", "scarf", "bench"]
_ACTIVITIES = ["reading", "cooking", "walking", "painting", "gardening", "singing", "swimming",
               "cycling", "baking", "writing", "fishing", "camping", "drawing", "dancing"]
_TOPIC_WORDS = ["autumn", "morning", "rain", "music", "friendship", "travel", "learning", "health",
                "nature", "city life", "the ocean", "a garden", "a library", "the weather", "teamwork",
                "patience", "curiosity", "exercise", "sleep", "reading"]


def _topic(rng):
    style = rng.randrange(5)
    if style == 0:
        return f"a {rng.choice(_ADJ)} {rng.choice(_ANIMALS)}"
    if style == 1:
        return f"the {rng.choice(_ADJ)} {rng.choice(_PLACES)}"
    if style == 2:
        return f"{rng.choice(_ACTIVITIES)} in the {rng.choice(_PLACES)}"
    if style == 3:
        return f"a {rng.choice(_OBJECTS)} in the {rng.choice(_PLACES)}"
    return rng.choice(_TOPIC_WORDS)


def _sentence_detail(rng):
    adj, adj2 = rng.choice(_ADJ), rng.choice(_ADJ)
    animal, verb, adv = rng.choice(_ANIMALS), rng.choice(_VERBS), rng.choice(_ADVERBS)
    place, obj = rng.choice(_PLACES), rng.choice(_OBJECTS)
    frames = [
        f"The {adj} {animal} {verb}.",
        f"The {adj} {animal} {verb} {adv}.",
        f"The {adj} {animal} {verb} near the {obj}.",
        f"The {adj} {animal} {verb} in the {place}.",
        f"The {adj} {animal} {verb} in the {adj2} {place}.",
        f"The {adj} {animal} {verb} {adv} near the {adj2} {obj}.",
        f"The {adj} {animal} {verb} beside the {adj2} {place}.",
    ]
    return rng.choice(frames), f"the {adj} {animal}"


def _sentence(rng):
    return _sentence_detail(rng)[0]


def _instr_exact_words(rng):
    sent, topic = _sentence_detail(rng)
    n = len(_words(sent))
    prompt = rng.choice([
        f"Write one sentence about {topic} that is exactly {n} words long.",
        f"Give me a single sentence about {topic} with exactly {n} words.",
        f"Reply with one sentence about {topic} containing exactly {n} words.",
    ])
    return prompt, sent, [{"type": "exact_words", "n": n}, {"type": "exact_sentences", "n": 1}]


def _instr_word_range(rng):
    sent, topic = _sentence_detail(rng)
    n = len(_words(sent))
    lo, hi = max(2, n - 1), n + rng.randrange(1, 4)
    prompt = rng.choice([
        f"Write one sentence about {topic} using between {lo} and {hi} words.",
        f"Give a sentence about {topic} that has {lo} to {hi} words.",
        f"Write about {topic} in one sentence of {lo}-{hi} words.",
    ])
    return prompt, sent, [{"type": "range_words", "min": lo, "max": hi},
                          {"type": "exact_sentences", "n": 1}]


def _instr_sentence_count(rng):
    n = rng.randrange(1, 5)
    subj = f"{rng.choice(_ADJ)} {rng.choice(_ACTIVITIES)} in the {rng.choice(_PLACES)}"
    fillers = [
        f"{subj.capitalize()} can be a useful part of daily life.",
        f"It often helps people stay focused and calm.",
        f"Many people enjoy it because it is simple and rewarding.",
        f"With a little practice, it becomes easier and more fun.",
        f"It works best when done with care and patience.",
        f"Friends can share the activity and learn together.",
        f"A short session each day can build a steady habit.",
        f"It also gives people a chance to relax and reset.",
    ]
    picked = rng.sample(fillers, n)
    answer = " ".join(picked)
    prompt = rng.choice([
        f"Write exactly {n} sentence{'s' if n != 1 else ''} about {subj}.",
        f"In exactly {n} sentence{'s' if n != 1 else ''}, describe {subj}.",
        f"Give me {n} sentence{'s' if n != 1 else ''} on the topic of {subj}.",
    ])
    return prompt, answer, [{"type": "exact_sentences", "n": n}]


def _instr_starts_with(rng):
    sent, topic = _sentence_detail(rng)
    phrase = rng.choice(["Green", "Today", "In the", "The best", "Small steps", "Every day",
                         "With care", "On the", "A simple", "Most people"])
    rest = sent[0].lower() + sent[1:]
    answer = f"{phrase} {rest}"
    if not answer.endswith("."):
        answer += "."
    prompt = rng.choice([
        f"Write one sentence about {topic} that starts with '{phrase}'.",
        f"Give a single sentence about {topic} beginning with the words '{phrase}'.",
        f"Compose one sentence about {topic}; it must start with '{phrase}'.",
    ])
    return prompt, answer, [{"type": "starts_with", "phrase": phrase},
                            {"type": "exact_sentences", "n": 1}]


def _instr_includes(rng):
    topic = rng.choice(["daily life", "the outdoors", "a healthy routine", "teamwork", "a calm morning"])
    phrase = rng.choice(["fresh air", "a good idea", "with care", "each morning", "near the river",
                         "for everyone", "in small steps", "a clear plan", "quiet moments", "extra help"])
    before = rng.choice(["People enjoy", "We value", "The plan needs", "It brings", "They share",
                         "You can find", "This offers", "Everyone likes"])
    after = rng.choice(["in daily life", "when working together", "during the week", "at home",
                        "in the community", "for a healthy routine"])
    answer = f"{before} {phrase} {after}."
    prompt = rng.choice([
        f"Write one sentence about {topic} that includes the phrase '{phrase}'.",
        f"Give a sentence about {topic} containing the words '{phrase}'.",
        f"Write one sentence on {topic} and include the exact phrase '{phrase}'.",
    ])
    return prompt, answer, [{"type": "includes", "phrase": phrase},
                            {"type": "exact_sentences", "n": 1}]


def _instr_excludes_word(rng):
    word = rng.choice(["very", "really", "always", "never", "thing", "good", "nice", "big", "small",
                       "fast", "easy", "hard", "best", "always"])
    sent, topic = _sentence_detail(rng)
    if re.search(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", sent, re.I):
        sent = f"The {rng.choice(_ADJ)} {rng.choice(_ANIMALS)} rests near the {rng.choice(_OBJECTS)}."
        topic = "a calm animal"
    prompt = rng.choice([
        f"Write one sentence about {topic} without using the word '{word}'.",
        f"Give me a single sentence about {topic} that avoids the word '{word}'.",
        f"Describe {topic} in one sentence, but do not use the word '{word}'.",
    ])
    return prompt, sent, [{"type": "excludes_word", "word": word},
                          {"type": "exact_sentences", "n": 1}]


def _instr_excludes_letter(rng):
    letter = rng.choice(["x", "z", "q", "j", "k", "v"])
    tries = 0
    sent = ""
    topic = "a calm animal"
    while tries < 30:
        tries += 1
        cand, cand_topic = _sentence_detail(rng)
        if letter not in cand.lower():
            sent = cand
            topic = cand_topic
            break
    if not sent:
        sent = "The calm owl rests near the pond."
    if letter in sent.lower():
        return None
    prompt = rng.choice([
        f"Write one sentence about {topic} without using the letter '{letter}'.",
        f"Give a single sentence about {topic} that contains no letter '{letter}'.",
    ])
    return prompt, sent, [{"type": "excludes_letter", "letter": letter},
                          {"type": "exact_sentences", "n": 1}]


def _instr_lowercase(rng):
    sent = _sentence(rng)
    prompt = rng.choice([
        f"Rewrite this sentence using lowercase letters only: '{sent}'",
        f"Repeat this sentence in lowercase only: {sent}",
        f"Convert the following sentence to lowercase only: \"{sent}\"",
    ])
    return prompt, sent.lower(), [{"type": "lowercase"}]


def _instr_no_punctuation(rng):
    sent = _sentence(rng)
    answer = re.sub(r"[^\w\s]", "", sent)
    prompt = rng.choice([
        f"Rewrite this sentence with no punctuation: {sent}",
        f"Copy this sentence using words only and no punctuation marks: \"{sent}\"",
        f"Answer with the following sentence without any punctuation: {sent}",
    ])
    return prompt, answer, [{"type": "no_punctuation"}]


def _instr_exact_text(rng):
    pool = ["river", "window", "garden", "quiet", "bright", "simple", "morning", "lantern", "meadow",
            "silver", "gentle", "steady", "bridge", "island", "cloud", "paper", "pencil", "candle",
            "travel", "music", "coffee", "basket", "planet", "forest"]
    n = rng.randrange(2, 6)
    phrase = " ".join(rng.choice(pool) for _ in range(n))
    prompt = rng.choice([
        f"Repeat this exact text and nothing else: {phrase}",
        f"Reply with only this exact phrase: \"{phrase}\"",
        f"Copy the following text exactly, with no extra words: {phrase}",
    ])
    return prompt, phrase, [{"type": "exact_text", "text": phrase}]


def _instr_only_word(rng):
    word = rng.choice(["yes", "no", "blue", "green", "hello", "thanks", "ready", "apple", "river",
                       "quiet", "seven", "orange", "winter", "planet", "simple", "silver", "garden",
                       "today", "light", "music", "paper", "stone", "candle", "shadow", "window"])
    prompt = rng.choice([
        f"Reply with only the word '{word}'.",
        f"Answer using only this single word: {word}",
        f"Output the word '{word}' and nothing else.",
    ])
    return prompt, word, [{"type": "exact_text", "text": word}]


def _instr_json(rng):
    keys = ["name", "type", "color", "count", "active", "city", "item", "level", "status", "value"]
    chosen = rng.sample(keys, rng.randrange(2, 5))
    obj = {}
    for k in chosen:
        if k == "active":
            obj[k] = rng.choice([True, False])
        elif k in ("count", "level", "value"):
            obj[k] = rng.randrange(0, 25)
        else:
            obj[k] = rng.choice(["Ticker", "assistant", "green", "blue", "Paris", "Tokyo", "ready",
                                 "open", "calm", "river", "paper", "seven", "light"])
    parts = ", ".join(f"{k} is {json.dumps(v) if isinstance(v, bool) else v}" for k, v in obj.items())
    prompt = rng.choice([
        f"Return only a valid JSON object with these values: {parts}.",
        f"Output a JSON object and nothing else. Fields: {parts}.",
        f"Write a valid JSON object using these fields: {parts}.",
    ])
    answer = json.dumps(obj, separators=(",", ":"))
    return prompt, answer, [{"type": "json_only", "obj": obj}]


def _instr_numbered_list(rng):
    groups = {
        "colors": ["red", "blue", "yellow", "green", "orange", "purple", "white", "black", "pink", "brown"],
        "fruits": ["apple", "banana", "orange", "pear", "peach", "grape", "mango", "cherry", "plum", "melon"],
        "animals": ["cat", "dog", "fox", "owl", "bear", "rabbit", "horse", "turtle", "penguin", "whale"],
        "planets": ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
        "days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "numbers": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"],
    }
    group = rng.choice(list(groups))
    items = rng.sample(groups[group], rng.randrange(3, min(6, len(groups[group]) + 1)))
    prompt = rng.choice([
        f"Give a numbered list with exactly these items, one per line: {', '.join(items)}.",
        f"Create a numbered list containing one line for each of these: {', '.join(items)}.",
        f"List these as a numbered list, one item per line: {', '.join(items)}.",
    ])
    answer = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
    return prompt, answer, [{"type": "numbered_items", "items": items}]


def _instr_bullets(rng):
    n = rng.randrange(3, 6)
    subj = f"{rng.choice(_ADJ)} {rng.choice(_ACTIVITIES)}"
    place = rng.choice(_PLACES)
    templates = [
        "Plan a short session for {subj}.",
        "Choose a quiet spot near the {place}.",
        "Bring one useful item and keep it simple.",
        "Take a brief break when you need one.",
        "Write down one thing you learned today.",
        "Invite a friend to join if they want.",
        "Keep the pace steady and comfortable.",
        "Finish with a few minutes of rest.",
    ]
    items = rng.sample(templates, n)
    answer = "\n".join("- " + t.format(subj=subj, place=place) for t in items)
    topic = f"{subj} in the {place}"
    prompt = rng.choice([
        f"Give exactly {n} bullet points about {topic}. Each line must start with '- '.",
        f"Write {n} short bullet points on {topic}, using '- ' at the start of every line.",
        f"List exactly {n} tips about {topic} as Markdown bullets ('- ' lines).",
    ])
    return prompt, answer, [{"type": "bullets", "n": n, "max_words_per_item": 12}]


def _instr_markdown_table(rng):
    headers_pool = [("Name", "Value"), ("City", "Country"), ("Item", "Count"), ("Color", "Number"),
                    ("Animal", "Sound"), ("Planet", "Rank"), ("Day", "Activity")]
    h1, h2 = rng.choice(headers_pool)
    vp = {
        "Name": ["Alex", "Maya", "Leo", "Nora", "Sam", "Iris", "Owen", "Zoe"],
        "Value": ["10", "20", "30", "40", "50", "60", "70", "80"],
        "City": ["Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Delhi", "Rome", "Seoul"],
        "Country": ["France", "Japan", "Peru", "Egypt", "Norway", "India", "Italy", "Korea"],
        "Item": ["pen", "book", "lamp", "cup", "bag", "clock", "chair", "plant"],
        "Count": ["2", "3", "4", "5", "6", "7", "8", "9"],
        "Color": ["red", "blue", "green", "yellow", "orange", "purple", "pink", "brown"],
        "Number": ["1", "2", "3", "4", "5", "6", "7", "8"],
        "Animal": ["cat", "dog", "fox", "owl", "bear", "deer", "frog", "whale"],
        "Sound": ["meow", "bark", "howl", "hoot", "growl", "bleat", "croak", "song"],
        "Planet": ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
        "Rank": ["1", "2", "3", "4", "5", "6", "7", "8"],
        "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Today"],
        "Activity": ["read", "walk", "cook", "draw", "sing", "swim", "bake", "write"],
    }
    n = rng.randrange(2, 5)
    left = rng.sample(vp[h1], n)
    right = rng.sample(vp[h2], n)
    rows = list(zip(left, right))
    rows_text = "; ".join(f"{a}, {b}" for a, b in rows)
    prompt = rng.choice([
        f"Create a Markdown table with columns {h1} and {h2} and these {n} data rows: {rows_text}.",
        f"Make a Markdown table with header row {h1} | {h2} and {n} rows: {rows_text}.",
        f"Write a Markdown table with exactly {n} data rows using columns {h1} and {h2}: {rows_text}.",
    ])
    lines = [f"| {h1} | {h2} |", "| --- | --- |"] + [f"| {a} | {b} |" for a, b in rows]
    answer = "\n".join(lines)
    return prompt, answer, [{"type": "markdown_table", "rows": rows}]


def _instr_multiturn(rng):
    sent = _sentence(rng)
    mode = rng.choice(["lowercase", "no_punctuation", "repeat"])
    if mode == "lowercase":
        answer2 = sent.lower()
        constraint = {"type": "lowercase"}
        prompt2 = "Now rewrite that sentence in lowercase only."
    elif mode == "no_punctuation":
        answer2 = re.sub(r"[^\w\s]", "", sent)
        constraint = {"type": "no_punctuation"}
        prompt2 = "Now rewrite it with no punctuation."
    else:
        answer2 = sent
        constraint = {"type": "exact_text", "text": sent}
        prompt2 = "Now repeat that exact sentence and nothing else."
    conv = [
        {"role": "user", "content": f"Write one sentence about {_topic(rng)}."},
        {"role": "assistant", "content": sent},
        {"role": "user", "content": prompt2},
        {"role": "assistant", "content": answer2},
    ]
    return conv, [constraint]


def _instr_combined(rng):
    """Multi-constraint examples that force constraint composition."""
    subj = f"{rng.choice(_ADJ)} {rng.choice(_ACTIVITIES)} in the {rng.choice(_PLACES)}"
    phrase = rng.choice(["with care", "small steps", "a clear plan", "quiet moments", "fresh air"])
    mode = rng.randrange(4)
    if mode == 0:
        starter = rng.choice(["Today", "In short", "Of course", "At home", "For us"])
        answer = f"{starter}, {phrase} help {subj}."
        constraints = [{"type": "starts_with", "phrase": starter},
                       {"type": "includes", "phrase": phrase},
                       {"type": "exact_sentences", "n": 1}]
        prompt = (f"Write one sentence about {subj} that starts with '{starter}' "
                  f"and includes the phrase '{phrase}'.")
    elif mode == 1:
        word = rng.choice(["very", "really", "always", "never", "easy", "hard", "best"])
        answer = f"Use {phrase}. Keep {subj} simple."
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", answer, re.I):
            return None
        constraints = [{"type": "exact_sentences", "n": 2},
                       {"type": "includes", "phrase": phrase},
                       {"type": "excludes_word", "word": word}]
        prompt = (f"Write exactly two sentences about {subj}. Include '{phrase}' "
                  f"and do not use the word '{word}'.")
    elif mode == 2:
        answer = f"{phrase} make {subj} calmer"
        constraints = [{"type": "lowercase"}, {"type": "no_punctuation"},
                       {"type": "includes", "phrase": phrase}]
        prompt = (f"Write one sentence about {subj} using lowercase letters only, "
                  f"no punctuation, and include '{phrase}'.")
    else:
        answer = f"{subj.capitalize()} feels calm. {phrase.capitalize()} help."
        constraints = [{"type": "exact_sentences", "n": 2},
                       {"type": "max_words", "n": 12}]
        prompt = (f"Describe {subj} in exactly two sentences using at most 12 words total.")
    return prompt, answer, constraints


_INSTR_FAMILIES = [
    _instr_exact_words, _instr_word_range, _instr_sentence_count, _instr_starts_with,
    _instr_includes, _instr_excludes_word, _instr_excludes_letter, _instr_lowercase,
    _instr_no_punctuation, _instr_exact_text, _instr_only_word, _instr_json,
    _instr_numbered_list, _instr_bullets, _instr_markdown_table, _instr_combined,
    _instr_combined,
]


def _iter_instruction(seed, limit):
    rng = random.Random(seed * 1009 + 11)
    attempts = 0
    max_attempts = max(3000, limit * 40)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.08:
            conv, constraints = _instr_multiturn(rng)
            if not check_constraints(conv[-1]["content"], constraints):
                continue
            yield conv, {"verifier": "constraint_checker", "constraints": constraints}
            produced += 1
            continue
        fn = _INSTR_FAMILIES[rng.randrange(len(_INSTR_FAMILIES))]
        out = fn(rng)
        if out is None:
            continue
        prompt, answer, constraints = out
        if not check_constraints(answer, constraints):
            continue
        yield _conv(prompt, answer), {"verifier": "constraint_checker", "constraints": constraints}
        produced += 1


# ---------------------------------------------------------------------------
# Coding (unit-test verified)
# ---------------------------------------------------------------------------

_CODE_PROMPT_TEMPLATES = [
    "Write a Python function `{fn}` that {desc}.",
    "Implement a Python function `{fn}` that {desc}.",
    "Create a Python function named `{fn}` that {desc}.",
    "Write Python code for a function `{fn}` that {desc}.",
    "Define a Python function `{fn}` that {desc}.",
    "Write a short Python function `{fn}` that {desc}.",
    "Implement `{fn}` in Python so that it {desc}.",
    "Please write Python code defining `{fn}`, which {desc}.",
    "Write a Python function called `{fn}` that {desc}.",
    "Provide a Python function `{fn}` that {desc}.",
    "Show me a Python function `{fn}` that {desc}.",
    "Write Python code with a function `{fn}` that {desc}.",
]


def _run_code_tests(code, fn_name, tests):
    # Use the ``builtins`` module rather than ``__builtins__``: in imported
    # modules the latter is a dict, so ``hasattr(__builtins__, name)`` would be
    # false for every builtin and silently reject valid solutions.
    safe_builtins = {k: getattr(builtins, k) for k in [
        "abs","all","any","bool","chr","dict","enumerate","filter","float","format",
        "frozenset","int","isinstance","issubclass","iter","len","list","map","max",
        "min","next","ord","pow","print","range","repr","reversed","round","set",
        "slice","sorted","str","sum","tuple","zip","Exception","ValueError","TypeError",
        "KeyError","IndexError","ZeroDivisionError","RuntimeError","StopIteration",
        "AssertionError","AttributeError","ArithmeticError","LookupError","True","False","None"
    ] if hasattr(builtins, k)}
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = (name or "").split(".")[0]
        allowed = {
            "math", "re", "json", "collections", "itertools", "functools",
            "string", "statistics", "decimal", "fractions", "typing", "heapq",
            "bisect", "operator", "numbers",
        }
        if root not in allowed:
            raise ImportError(f"import not allowed: {name}")
        return __import__(name, globals, locals, fromlist, level)
    safe_builtins["__import__"] = _safe_import
    ns = {"__builtins__": safe_builtins}
    try:
        exec(code, ns, ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            return False
        for args, expected in tests:
            got = fn(*args)
            if isinstance(expected, float):
                if not isinstance(got, (int, float)) or abs(got - expected) > 1e-9:
                    return False
            elif isinstance(expected, bool):
                if got is not expected:
                    return False
            elif got != expected:
                return False
        return True
    except Exception:
        return False


def _code_candidate(rng, fn, desc, code, tests):
    prompt = rng.choice(_CODE_PROMPT_TEMPLATES).format(fn=fn, desc=desc)
    answer = f"```python\n{code.strip()}\n```"
    if not _run_code_tests(code, fn, tests):
        return None
    return prompt, answer, {"verifier": "unit_tests", "function_name": fn,
                            "tests": [{"args": list(a), "expected": e} for a, e in tests]}


def _code_fixed_catalog(rng):
    catalog = [
        ("is_even", "returns True if n is even and False otherwise",
         "def is_even(n):\n    return n % 2 == 0",
         [((0,), True), ((2,), True), ((3,), False), ((-4,), True)]),
        ("is_prime", "returns True if n is a prime number and False otherwise",
         "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
         [((1,), False), ((2,), True), ((9,), False), ((13,), True), ((17,), True)]),
        ("factorial", "returns the factorial of a non-negative integer n",
         "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
         [((0,), 1), ((1,), 1), ((5,), 120), ((7,), 5040)]),
        ("fibonacci", "returns the n-th Fibonacci number where fibonacci(0) is 0 and fibonacci(1) is 1",
         "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
         [((0,), 0), ((1,), 1), ((6,), 8), ((10,), 55)]),
        ("gcd", "returns the greatest common divisor of two non-negative integers a and b",
         "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
         [((12, 18), 6), ((7, 13), 1), ((0, 5), 5), ((24, 36), 12)]),
        ("sum_digits", "returns the sum of the decimal digits of n",
         "def sum_digits(n):\n    return sum(int(ch) for ch in str(abs(n)))",
         [((0,), 0), ((123,), 6), ((908,), 17), ((-45,), 9)]),
        ("reverse_string", "returns the string s reversed",
         "def reverse_string(s):\n    return s[::-1]",
         [(("",), ""), (("abc",), "cba"), (("hello world",), "dlrow olleh")]),
        ("count_vowels", "returns the number of vowels (a, e, i, o, u) in s, ignoring case",
         "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')",
         [(("",), 0), (("fly",), 0), (("Hello",), 2), (("AEIOU",), 5), (("mixed Case",), 4)]),
        ("is_palindrome", "returns True if s reads the same forwards and backwards, ignoring case",
         "def is_palindrome(s):\n    t = s.lower()\n    return t == t[::-1]",
         [(("",), True), (("level",), True), (("Hello",), False), (("RaceCar",), True)]),
        ("capitalize_words", "returns s with the first letter of each word capitalized",
         "def capitalize_words(s):\n    return ' '.join(word.capitalize() for word in s.split())",
         [(("hello world",), "Hello World"), (("python",), "Python"), (("a b c",), "A B C")]),
        ("word_count", "returns the number of whitespace-separated words in s",
         "def word_count(s):\n    return len(s.split())",
         [(("",), 0), (("one two three",), 3), (("  many   spaces  ",), 2)]),
        ("second_largest", "returns the second largest distinct number in a list of numbers",
         "def second_largest(numbers):\n    unique = sorted(set(numbers), reverse=True)\n    return unique[1] if len(unique) > 1 else None",
         [(([1, 2, 3],), 2), (([5, 5, 2, 9],), 5), (([4, 4],), None), (([-1, -2, -3],), -2)]),
        ("unique_in_order", "returns a new list with duplicates removed while preserving first-seen order",
         "def unique_in_order(items):\n    out = []\n    seen = set()\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            out.append(item)\n    return out",
         [(([1, 2, 1, 3, 2],), [1, 2, 3]), (([],), []), ((["a", "b", "a"],), ["a", "b"])]),
        ("flatten_list", "returns a flat list containing all non-list items from a nested list",
         "def flatten_list(items):\n    out = []\n    for item in items:\n        if isinstance(item, list):\n            out.extend(flatten_list(item))\n        else:\n            out.append(item)\n    return out",
         [(([1, [2, 3], [[4]], 5],), [1, 2, 3, 4, 5]), (([],), []), (([[1, 2]],), [1, 2])]),
        ("merge_sorted", "returns a sorted list containing all elements from sorted lists a and b",
         "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out",
         [(([1, 3, 5], [2, 4]), [1, 2, 3, 4, 5]), (([], [1]), [1]), (([2, 2], [2]), [2, 2, 2])]),
        ("balanced_parentheses", "returns True if every opening parenthesis in s has a matching closing parenthesis in the correct order",
         "def balanced_parentheses(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0",
         [(("()",), True), (("(())",), True), (("(()",), False), ((")(",), False), (("",), True)]),
        ("best_student", "takes a list of dictionaries with 'name' and 'score' keys and returns the name with the highest score (first on ties)",
         "def best_student(records):\n    if not records:\n        return None\n    best = records[0]\n    for rec in records[1:]:\n        if rec['score'] > best['score']:\n            best = rec\n    return best['name']",
         [(([{"name": "A", "score": 80}, {"name": "B", "score": 95}],), "B"),
          (([{"name": "A", "score": 90}, {"name": "B", "score": 90}],), "A"),
          (([],), None)]),
        ("word_frequencies", "returns a dictionary mapping each lowercase word in s to its count",
         "def word_frequencies(text):\n    counts = {}\n    for word in text.lower().split():\n        counts[word] = counts.get(word, 0) + 1\n    return counts",
         [(("a b a",), {"a": 2, "b": 1}), (("",), {}), (("One one two",), {"one": 2, "two": 1})]),
        ("running_total", "returns a list where each element is the sum of the input numbers up to that position",
         "def running_total(numbers):\n    out = []\n    total = 0\n    for n in numbers:\n        total += n\n        out.append(total)\n    return out",
         [(([1, 2, 3],), [1, 3, 6]), (([],), []), (([-1, 1],), [-1, 0])]),
        ("average", "returns the arithmetic mean of a non-empty list of numbers",
         "def average(numbers):\n    return sum(numbers) / len(numbers)",
         [(([1, 2, 3],), 2.0), (([10],), 10.0), (([2, 4, 6, 8],), 5.0)]),
    ]
    fn, desc, code, tests = rng.choice(catalog)
    prompt = rng.choice(_CODE_PROMPT_TEMPLATES).format(fn=fn, desc=desc)
    answer = f"```python\n{code}\n```"
    if not _run_code_tests(code, fn, tests):
        return None
    return prompt, answer, {
        "verifier": "fixed_catalog",
        "function_name": fn,
        "tests": [{"args": list(a), "expected": e} for a, e in tests],
    }


def _coding_candidate(rng):
    kind = rng.randrange(19)
    if kind == 0:
        k = rng.randrange(-30, 51)
        fn = f"add_{str(k).replace('-', 'minus_')}"
        desc = f"returns x plus {k}"
        code = f"def {fn}(x):\n    return x + {k}"
        tests = [((rng.randrange(-20, 20),),) for _ in range(3)]
        tests = [(args, args[0] + k) for (args,) in tests]
        return _code_candidate(rng, fn, desc, code, tests)
    if kind == 1:
        k = rng.randrange(2, 21)
        fn = f"multiply_by_{k}"
        desc = f"returns x multiplied by {k}"
        code = f"def {fn}(x):\n    return x * {k}"
        raw = [rng.randrange(-10, 15) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [( (x,), x * k) for x in raw])
    if kind == 2:
        a, b = rng.randrange(2, 21), rng.randrange(-20, 31)
        fn = f"linear_{a}_{str(b).replace('-', 'm')}"
        desc = f"returns {a} * x + {b}"
        code = f"def {fn}(x):\n    return {a} * x + {b}"
        vals = [rng.randrange(-8, 12) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((x,), a * x + b) for x in vals])
    if kind == 3:
        k = rng.randrange(1, 41)
        fn = f"subtract_{k}"
        desc = f"returns x minus {k}"
        code = f"def {fn}(x):\n    return x - {k}"
        vals = [rng.randrange(-5, 25) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((x,), x - k) for x in vals])
    if kind == 4:
        pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 75])
        fn = f"apply_{pct}_percent_discount"
        desc = f"returns price after a {pct}% discount, rounded to 2 decimal places"
        code = f"def {fn}(price):\n    return round(price * (1 - {pct} / 100), 2)"
        vals = [rng.randrange(10, 200) + 0.5 for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((p,), round(p * (1 - pct / 100), 2)) for p in vals])
    if kind == 5:
        pct = rng.choice([5, 8, 10, 12, 15, 20, 25, 30])
        fn = f"add_{pct}_percent_tax"
        desc = f"returns price with {pct}% tax added, rounded to 2 decimal places"
        code = f"def {fn}(price):\n    return round(price * (1 + {pct} / 100), 2)"
        vals = [rng.randrange(10, 300) + 0.25 for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((p,), round(p * (1 + pct / 100), 2)) for p in vals])
    if kind == 6:
        lo, hi = rng.randrange(-30, 1), rng.randrange(1, 41)
        fn = f"clamp_{str(lo).replace('-', 'm')}_{hi}"
        desc = f"returns x limited to the range from {lo} to {hi}"
        code = f"def {fn}(x):\n    if x < {lo}:\n        return {lo}\n    if x > {hi}:\n        return {hi}\n    return x"
        vals = [lo - 5, (lo + hi) // 2, hi + 7]
        return _code_candidate(rng, fn, desc, code, [((x,), min(max(x, lo), hi)) for x in vals])
    if kind == 7:
        threshold = rng.randrange(-10, 41)
        fn = f"sum_above_{str(threshold).replace('-', 'm')}"
        desc = f"returns the sum of all numbers in a list that are greater than {threshold}"
        code = f"def {fn}(numbers):\n    return sum(n for n in numbers if n > {threshold})"
        lists = [[rng.randrange(-10, 40) for _ in range(rng.randrange(3, 7))] for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((xs,), sum(x for x in xs if x > threshold)) for xs in lists])
    if kind == 8:
        k = rng.randrange(2, 21)
        fn = f"count_multiples_of_{k}"
        desc = f"returns how many numbers in a list are divisible by {k}"
        code = f"def {fn}(numbers):\n    return sum(1 for n in numbers if n % {k} == 0)"
        lists = [[rng.randrange(-20, 50) for _ in range(rng.randrange(3, 8))] for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((xs,), sum(1 for x in xs if x % k == 0)) for xs in lists])
    if kind == 9:
        threshold = rng.randrange(-10, 31)
        fn = f"values_above_{str(threshold).replace('-', 'm')}"
        desc = f"returns a new list containing only the numbers greater than {threshold}"
        code = f"def {fn}(numbers):\n    return [n for n in numbers if n > {threshold}]"
        lists = [[rng.randrange(-10, 30) for _ in range(rng.randrange(2, 7))] for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((xs,), [x for x in xs if x > threshold]) for xs in lists])
    if kind == 10:
        k = rng.randrange(2, 16)
        fn = f"scale_by_{k}"
        desc = f"returns a new list where every number in the input list is multiplied by {k}"
        code = f"def {fn}(numbers):\n    return [n * {k} for n in numbers]"
        lists = [[rng.randrange(-8, 12) for _ in range(rng.randrange(2, 6))] for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((xs,), [x * k for x in xs]) for xs in lists])
    if kind == 11:
        n = rng.randrange(1, 16)
        fn = f"take_last_{n}"
        desc = f"returns a list containing the last {n} items of the input list"
        code = f"def {fn}(items):\n    return items[-{n}:]"
        lists = [[rng.randrange(0, 20) for _ in range(rng.randrange(1, 8))] for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((xs,), xs[-n:]) for xs in lists])
    if kind == 12:
        k = rng.randrange(2, 10)
        fn = f"repeat_text_{k}"
        desc = f"returns the string text repeated {k} times"
        code = f"def {fn}(text):\n    return text * {k}"
        vals = [rng.choice(["ab", "hi", "go", "x", "no"]) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((s,), s * k) for s in vals])
    if kind == 13:
        ch = rng.choice("abcdefghijklmnopqrstuvwxyz")
        fn = f"count_letter_{ch}"
        desc = f"returns how many times the letter '{ch}' appears in text"
        code = f"def {fn}(text):\n    return text.count('{ch}')"
        vals = [rng.choice(["banana", "hello world", "mississippi", "aabbcc", "xyz"]) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((s,), s.count(ch)) for s in vals])
    if kind == 14:
        ch = rng.choice("abcdefghijklmnopqrstuvwxyz")
        fn = f"remove_letter_{ch}"
        desc = f"returns text with every '{ch}' removed"
        code = f"def {fn}(text):\n    return text.replace('{ch}', '')"
        vals = [rng.choice(["banana", "hello world", "letter", "pepper", "zebra"]) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((s,), s.replace(ch, "")) for s in vals])
    if kind == 15:
        a, b = rng.sample("abcdefghijklmnopqrstuvwxyz", 2)
        fn = f"replace_{a}_with_{b}"
        desc = f"returns text with every '{a}' replaced by '{b}'"
        code = f"def {fn}(text):\n    return text.replace('{a}', '{b}')"
        vals = [rng.choice(["banana", "hello world", "apple", "letter", "zebra"]) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((s,), s.replace(a, b)) for s in vals])
    if kind == 16:
        k = rng.randrange(1, 51)
        fn = f"shift_text_{k}"
        desc = f"returns text with each English letter shifted forward by {k} places in the alphabet, preserving case and non-letter characters"
        code = (f"def {fn}(text):\n"
                "    out = []\n"
                "    for ch in text:\n"
                "        if ch.isalpha():\n"
                "            base = ord('a') if ch.islower() else ord('A')\n"
                f"            out.append(chr((ord(ch) - base + {k}) % 26 + base))\n"
                "        else:\n"
                "            out.append(ch)\n"
                "    return ''.join(out)")
        vals = [rng.choice(["abc", "Hello, World!", "xyz", "data 123"]) for _ in range(3)]
        def shift(s):
            parts = []
            for ch in s:
                if ch.isalpha():
                    base = ord('a') if ch.islower() else ord('A')
                    parts.append(chr((ord(ch) - base + k) % 26 + base))
                else:
                    parts.append(ch)
            return "".join(parts)
        return _code_candidate(rng, fn, desc, code, [((s,), shift(s)) for s in vals])
    if kind == 17:
        n = rng.randrange(1, 31)
        fn = f"truncate_to_{n}"
        desc = f"returns at most the first {n} characters of text"
        code = f"def {fn}(text):\n    return text[:{n}]"
        vals = [rng.choice(["abcdefghij", "cat", "hello world", ""]) for _ in range(3)]
        return _code_candidate(rng, fn, desc, code, [((s,), s[:n]) for s in vals])
    # kind == 18: pad_left with width and char
    width = rng.randrange(2, 21)
    ch = rng.choice(["-", "0", ".", "_"])
    fn = f"pad_left_with_{'zero' if ch == '0' else 'dash' if ch == '-' else 'dot' if ch == '.' else 'underscore'}_{width}"
    desc = f"returns text padded on the left with '{ch}' characters until it is at least {width} characters long"
    code = f"def {fn}(text):\n    return text.rjust({width}, '{ch}')"
    vals = [rng.choice(["7", "hi", "abcdef", "x"]) for _ in range(3)]
    return _code_candidate(rng, fn, desc, code, [((s,), s.rjust(width, ch)) for s in vals])


def _iter_coding(seed, limit):
    rng = random.Random(seed * 1013 + 17)
    attempts = 0
    max_attempts = max(4000, limit * 60)
    produced = 0
    raw_target = max(limit * 4, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.12:
            out = _code_fixed_catalog(rng)
        else:
            out = _coding_candidate(rng)
        if out is None:
            continue
        prompt, answer, meta = out
        yield _conv(prompt, answer), meta
        produced += 1


# ---------------------------------------------------------------------------
# Mathematics
# ---------------------------------------------------------------------------

_MATH_NAMES = ["Mia", "Leo", "Nora", "Owen", "Maya", "Sam", "Iris", "Zoe", "Alex", "Liam", "Ava",
               "Noah", "Ella", "Lucas", "Ruby", "Finn", "Jade", "Milo", "Lena", "Theo"]
_MATH_ITEMS = ["apples", "pencils", "books", "stickers", "marbles", "cookies", "tickets", "coins",
               "cups", "plants", "cards", "buttons"]
_PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]


def _math_answer(worked, ans):
    return f"{worked} The answer is {ans}."


def _math_candidate(rng):
    kind = rng.randrange(25)
    if kind == 0:
        a, b = rng.randrange(1, 150), rng.randrange(1, 150)
        q = rng.choice([f"What is {a} + {b}?", f"Compute {a} + {b}.", f"Find the sum of {a} and {b}."])
        return q, _math_answer(f"{a} + {b} = {a + b}.", a + b)
    if kind == 1:
        a = rng.randrange(10, 200)
        b = rng.randrange(1, a)
        q = rng.choice([f"What is {a} - {b}?", f"Compute {a} - {b}.", f"Find {a} minus {b}."])
        return q, _math_answer(f"{a} - {b} = {a - b}.", a - b)
    if kind == 2:
        a, b = rng.randrange(2, 25), rng.randrange(2, 25)
        q = rng.choice([f"What is {a} * {b}?", f"Multiply {a} by {b}.", f"Find the product of {a} and {b}."])
        return q, _math_answer(f"{a} * {b} = {a * b}.", a * b)
    if kind == 3:
        b, q = rng.randrange(2, 13), rng.randrange(2, 20)
        a = b * q
        return f"What is {a} / {b}?", _math_answer(f"{a} / {b} = {q}.", q)
    if kind == 4:
        a, b, c = rng.randrange(1, 15), rng.randrange(2, 12), rng.randrange(2, 12)
        ans = a + b * c
        return f"Compute {a} + {b} * {c}.", _math_answer(f"First {b} * {c} = {b * c}, then {a} + {b * c} = {ans}.", ans)
    if kind == 5:
        a, b, c = rng.randrange(1, 20), rng.randrange(1, 15), rng.randrange(2, 10)
        ans = (a + b) * c
        return f"Compute ({a} + {b}) * {c}.", _math_answer(f"{a} + {b} = {a + b}, and {a + b} * {c} = {ans}.", ans)
    if kind == 6:
        pct = rng.choice([10, 20, 25, 50, 75, 5, 15, 30, 40])
        unit = 20 if pct in (10, 20, 30, 40, 15, 5, 75, 25, 50) else 20
        n = unit * rng.randrange(1, 15)
        ans = Fraction(n * pct, 100)
        ans_text = str(ans.numerator) if ans.denominator == 1 else f"{ans.numerator}/{ans.denominator}"
        return f"What is {pct}% of {n}?", _math_answer(f"{pct}% of {n} = {ans_text}.", ans_text)
    if kind == 7:
        pct = rng.choice([10, 20, 25, 50])
        price = 20 * rng.randrange(1, 20)
        ans = price * (100 - pct) // 100
        return f"A jacket costs ${price}. It is on sale for {pct}% off. What is the sale price in dollars?", _math_answer(f"The discount is ${price * pct // 100}, so the sale price is ${ans}.", ans)
    if kind == 8:
        a = rng.randrange(2, 10)
        x = rng.randrange(-12, 15)
        b = rng.randrange(-20, 20)
        c = a * x + b
        return f"Solve for x: {a}x + {b} = {c}.", _math_answer(f"{a}x = {c} - ({b}) = {c - b}, so x = {x}.", x)
    if kind == 9:
        unit = rng.randrange(2, 15)
        a = rng.randrange(2, 7)
        c = rng.randrange(1, 10)
        b = unit * a
        ans = unit * c
        return f"If {a} apples cost ${b}, how much do {c} apples cost in dollars?", _math_answer(f"One apple costs ${unit}, so {c} apples cost ${ans}.", ans)
    if kind == 10:
        l, w = rng.randrange(2, 25), rng.randrange(2, 25)
        if rng.random() < 0.5:
            return f"A rectangle has length {l} cm and width {w} cm. What is its area in square centimeters?", _math_answer(f"Area = length * width = {l} * {w} = {l * w} square cm.", l * w)
        return f"A rectangle has length {l} cm and width {w} cm. What is its perimeter in centimeters?", _math_answer(f"Perimeter = 2 * ({l} + {w}) = {2 * (l + w)} cm.", 2 * (l + w))
    if kind == 11:
        base = 2 * rng.randrange(2, 20)
        height = rng.randrange(2, 30)
        ans = base * height // 2
        return f"A triangle has base {base} cm and height {height} cm. What is its area in square centimeters?", _math_answer(f"Area = 1/2 * base * height = 1/2 * {base} * {height} = {ans} square cm.", ans)
    if kind == 12:
        mean = rng.randrange(5, 40)
        offsets = rng.sample([-3, -2, -1, 0, 1, 2, 3], 4)
        nums = [mean + o for o in offsets]
        rng.shuffle(nums)
        ans = sum(nums) // len(nums)
        return f"Find the average of {', '.join(map(str, nums))}.", _math_answer(f"The sum is {sum(nums)}, and {sum(nums)} / {len(nums)} = {ans}.", ans)
    if kind == 13:
        a, d = rng.randrange(1, 30), rng.randrange(1, 12)
        terms = [a + i * d for i in range(4)]
        ans = a + 4 * d
        return f"What is the next number in this arithmetic sequence: {', '.join(map(str, terms))}?", _math_answer(f"The sequence increases by {d} each time, so the next number is {ans}.", ans)
    if kind == 14:
        a, r = rng.randrange(1, 8), rng.choice([2, 3, 4])
        terms = [a * (r ** i) for i in range(4)]
        ans = a * (r ** 4)
        return f"What is the next number in this sequence: {', '.join(map(str, terms))}?", _math_answer(f"Each term is multiplied by {r}, so the next number is {ans}.", ans)
    if kind == 15:
        red, blue = rng.randrange(1, 12), rng.randrange(1, 12)
        frac = Fraction(red, red + blue)
        ans = f"{frac.numerator}/{frac.denominator}"
        return f"A bag has {red} red marbles and {blue} blue marbles. If one marble is chosen at random, what is the probability it is red? Give the answer as a fraction in lowest terms.", _math_answer(f"There are {red + blue} marbles in total, so the probability is {red}/{red + blue} = {ans}.", ans)
    if kind == 16:
        speed, time = rng.randrange(20, 80), rng.randrange(1, 8)
        ans = speed * time
        return f"A car travels at a constant speed of {speed} miles per hour for {time} hours. How far does it travel in miles?", _math_answer(f"Distance = speed * time = {speed} * {time} = {ans} miles.", ans)
    if kind == 17:
        speed, time = rng.randrange(20, 70), rng.randrange(1, 8)
        dist = speed * time
        return f"A train travels {dist} miles at a constant speed of {speed} miles per hour. How many hours does the trip take?", _math_answer(f"Time = distance / speed = {dist} / {speed} = {time} hours.", time)
    if kind == 18:
        principal = 100 * rng.randrange(1, 20)
        rate = rng.choice([2, 3, 4, 5, 6, 8, 10])
        time = rng.randrange(1, 6)
        ans = principal * rate * time // 100
        return f"What is the simple interest on ${principal} at {rate}% per year for {time} years?", _math_answer(f"Interest = principal * rate * time = {principal} * {rate}% * {time} = ${ans}.", ans)
    if kind == 19:
        name = rng.choice(_MATH_NAMES)
        item = rng.choice(_MATH_ITEMS)
        a, b = rng.randrange(2, 30), rng.randrange(1, 30)
        ans = a + b
        return f"{name} has {a} {item} and buys {b} more. How many {item} does {name} have now?", _math_answer(f"{a} + {b} = {ans}.", ans)
    if kind == 20:
        item = rng.choice(_MATH_ITEMS)
        boxes, per = rng.randrange(2, 15), rng.randrange(2, 15)
        ans = boxes * per
        return f"A box holds {per} {item}. How many {item} are in {boxes} boxes?", _math_answer(f"{boxes} * {per} = {ans}.", ans)
    if kind == 21:
        name = rng.choice(_MATH_NAMES)
        item = rng.choice(_MATH_ITEMS)
        a, b = rng.randrange(5, 40), rng.randrange(1, 5)
        # ensure positive
        if b > a:
            a, b = b, a
        ans = a - b
        return f"{name} had {a} {item} and gave away {b}. How many {item} are left?", _math_answer(f"{a} - {b} = {ans}.", ans)
    if kind == 22:
        item = rng.choice(_MATH_ITEMS)
        price, count, fee = rng.randrange(2, 20), rng.randrange(2, 9), rng.randrange(1, 10)
        ans = price * count + fee
        return f"A store sells {item} for ${price} each and charges a ${fee} delivery fee. What is the total cost in dollars for {count} {item}?", _math_answer(f"{price} * {count} + {fee} = {ans}.", ans)
    if kind == 23:
        den = rng.randrange(2, 13)
        n1, n2 = rng.randrange(1, den), rng.randrange(1, den)
        frac = Fraction(n1 + n2, den)
        ans = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        return f"What is {n1}/{den} + {n2}/{den}? Give the answer in lowest terms.", _math_answer(f"{n1}/{den} + {n2}/{den} = {n1 + n2}/{den} = {ans}.", ans)
    # kind == 24
    start = rng.randrange(50, 200)
    pct = rng.choice([10, 20, 25, 50])
    ans = start + start * pct // 100
    return f"A number is {start}. What is the number after a {pct}% increase?", _math_answer(f"The increase is {start * pct // 100}, so the new number is {ans}.", ans)


def _iter_math(seed, limit):
    rng = random.Random(seed * 1019 + 23)
    attempts = 0
    max_attempts = max(4000, limit * 40)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        q, a = _math_candidate(rng)
        # Confirm the final answer token is parseable by the benchmark's numeric scorer.
        tail = a.rsplit("The answer is ", 1)[-1].rstrip(".")
        try:
            Fraction(tail)
        except Exception:
            continue
        yield _conv(q, a), {"verifier": "math_exact", "expected": tail}
        produced += 1


# ---------------------------------------------------------------------------
# Logical reasoning (solver-verified)
# ---------------------------------------------------------------------------

_LOGIC_NAMES = ["Mia", "Leo", "Ava", "Noah", "Zoe", "Owen", "Iris", "Sam", "Lena", "Finn", "Ruby",
                "Theo", "Nora", "Liam", "Ella", "Milo", "Jade", "Lucas", "Maya", "Alex"]
_LOGIC_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_LOGIC_TERMS = ["roses", "birds", "cats", "dogs", "fish", "clouds", "stars", "trees", "rivers", "tools",
                "books", "pens", "cars", "bikes", "apples", "pears", "owls", "foxes", "lakes", "hills"]
_LOGIC_PRED = ["flowers", "animals", "things", "objects", "living things", "creatures", "items",
               "shapes", "places", "vehicles"]


def _ordered_permutations(names):
    return list(itertools.permutations(names))


def _satisfies_order(perm, clues):
    pos = {name: i for i, name in enumerate(perm)}
    for a, b in clues:  # a before/higher than b
        if pos[a] > pos[b]:
            return False
    return True


def _logic_ordering(rng):
    names = rng.sample(_LOGIC_NAMES, 4)
    true_perm = list(names)
    rng.shuffle(true_perm)
    rank = {name: i for i, name in enumerate(true_perm)}
    pairs = [(a, b) for a in names for b in names if rank[a] < rank[b]]
    clues = []
    for _ in range(3):
        a, b = rng.choice(pairs)
        if (a, b) not in clues:
            clues.append((a, b))
    valid = [p for p in _ordered_permutations(names) if _satisfies_order(p, clues)]
    tops = {p[0] for p in valid}
    if len(tops) != 1:
        return None
    top = next(iter(tops))
    relation = rng.choice([("taller than", "tallest"), ("older than", "oldest"), ("faster than", "fastest")])
    q = rng.choice([
        f"{', '.join(names)} are compared by a trait. " +
        " ".join(f"{a} is {relation[0]} {b}." for a, b in clues) + f" Who is the {relation[1]}?",
        " ".join(f"{a} is {relation[0]} {b}." for a, b in clues) + f" Based on these clues, who is the {relation[1]} among {', '.join(names)}?",
    ])
    answer = f"{top} is the {relation[1]}."
    return q, answer, {"verifier": "logic_solver", "expected": top}


def _logic_seating(rng):
    names = rng.sample(_LOGIC_NAMES, 4)
    perm = list(names)
    rng.shuffle(perm)
    pos = {name: i for i, name in enumerate(perm)}
    candidates = []
    for a in names:
        for b in names:
            if a != b:
                if pos[b] == pos[a] + 1:
                    candidates.append(("left", a, b))
                if pos[a] == pos[b] + 1:
                    candidates.append(("left", b, a))
        if pos[a] in (0, 3):
            candidates.append(("end", a))
    rng.shuffle(candidates)
    clues = candidates[:rng.randrange(2, min(5, len(candidates) + 1))]
    if len(clues) < 2:
        return None

    def check(p):
        pp = {n: i for i, n in enumerate(p)}
        for c in clues:
            if c[0] == "left" and pp[c[2]] != pp[c[1]] + 1:
                return False
            if c[0] == "end" and pp[c[1]] not in (0, 3):
                return False
        return True

    valid = [p for p in _ordered_permutations(names) if check(p)]
    if len(valid) != 1:
        return None
    left_to_right = valid[0]
    idx = rng.randrange(4)
    ordinal = ["first", "second", "third", "fourth"][idx]
    clue_text = []
    for c in clues:
        if c[0] == "left":
            clue_text.append(f"{c[1]} sits immediately to the left of {c[2]}.")
        else:
            clue_text.append(f"{c[1]} sits at one end of the row.")
    q = f"Four friends sit in a row from left to right. {' '.join(clue_text)} Who sits in the {ordinal} seat from the left?"
    answer = f"{left_to_right[idx]} sits in the {ordinal} seat from the left."
    return q, answer, {"verifier": "logic_solver", "expected": left_to_right[idx]}


def _logic_knights(rng):
    names = rng.sample(_LOGIC_NAMES, 3)
    for _ in range(40):
        truth = {n: rng.choice([True, False]) for n in names}
        statements = []
        for speaker in names:
            target = rng.choice([n for n in names if n != speaker])
            claims_knight = rng.choice([True, False])
            statements.append((speaker, target, claims_knight))
        solution = []
        for bits in itertools.product([True, False], repeat=3):
            assign = dict(zip(names, bits))
            ok = True
            for speaker, target, claims_knight in statements:
                claim = assign[target] if claims_knight else not assign[target]
                if claim != assign[speaker]:
                    ok = False
                    break
            if ok:
                solution.append(assign)
        if len(solution) != 1:
            continue
        ans_map = solution[0]
        asked = names[0]
        lines = []
        for speaker, target, claims_knight in statements:
            lines.append(f"{speaker} says: \"{target} is a {'knight' if claims_knight else 'knave'}.\"")
        q = (f"On an island, knights always tell the truth and knaves always lie. "
             f"{' '.join(lines)} Is {asked} a knight or a knave?")
        role = "knight" if ans_map[asked] else "knave"
        answer = f"{asked} is a {role}."
        return q, answer, {"verifier": "logic_solver", "expected": role}
    return None


def _logic_syllogism(rng):
    a, b, c = rng.sample(_LOGIC_TERMS, 3)
    preds = rng.sample(_LOGIC_PRED, 2)
    kind = rng.randrange(3)
    if kind == 0:
        q = f"All {a} are {preds[0]}. All {preds[0]} are {preds[1]}. Is it valid to conclude that all {a} are {preds[1]}?"
        answer = "Yes. The two universal statements chain together, so all " + a + " are " + preds[1] + "."
        return q, answer, {"verifier": "logic_solver", "expected": "yes"}
    if kind == 1:
        q = f"All {a} are {preds[0]}. Some {preds[0]} are {c}. Can we conclude that some {a} are {c}?"
        answer = "No. The second statement only says some " + preds[0] + " are " + c + ", not that those are " + a + "."
        return q, answer, {"verifier": "logic_solver", "expected": "no"}
    q = f"All {a} are {preds[0]}. No {preds[0]} are {preds[1]}. Can any {a} be {preds[1]}?"
    answer = "No. Since every " + a + " is " + preds[0] + " and none of those are " + preds[1] + ", no " + a + " can be " + preds[1] + "."
    return q, answer, {"verifier": "logic_solver", "expected": "no"}


def _logic_sequence(rng):
    kind = rng.randrange(3)
    if kind == 0:
        a, d = rng.randrange(1, 30), rng.randrange(2, 12)
        terms = [a + i * d for i in range(4)]
        ans = a + 4 * d
        q = f"What is the next number in this pattern: {', '.join(map(str, terms))}?"
        answer = f"The pattern adds {d} each time, so the next number is {ans}."
        return q, answer, {"verifier": "logic_solver", "expected": str(ans)}
    if kind == 1:
        a, r = rng.randrange(1, 6), rng.choice([2, 3])
        terms = [a * r ** i for i in range(4)]
        ans = a * r ** 4
        q = f"What is the next number in this pattern: {', '.join(map(str, terms))}?"
        answer = f"Each term is multiplied by {r}, so the next number is {ans}."
        return q, answer, {"verifier": "logic_solver", "expected": str(ans)}
    a, b = rng.randrange(1, 20), rng.randrange(1, 20)
    terms = []
    x, y = a, b
    for _ in range(4):
        terms.append(x)
        x, y = y, x + y
    ans = x
    q = f"What is the next number in this pattern: {', '.join(map(str, terms))}?"
    answer = f"Each term is the sum of the previous two, so the next number is {ans}."
    return q, answer, {"verifier": "logic_solver", "expected": str(ans)}


def _logic_day(rng):
    start = rng.choice(_LOGIC_DAYS)
    offset = rng.randrange(1, 20)
    future = rng.random() < 0.5
    idx = _LOGIC_DAYS.index(start)
    ans_idx = (idx + offset) % 7 if future else (idx - offset) % 7
    ans = _LOGIC_DAYS[ans_idx]
    if future:
        q = f"If today is {start}, what day of the week will it be {offset} days from now?"
    else:
        q = f"If today is {start}, what day of the week was it {offset} days ago?"
    answer = f"It will be {ans}." if future else f"It was {ans}."
    return q, answer, {"verifier": "logic_solver", "expected": ans}


def _iter_logic(seed, limit):
    rng = random.Random(seed * 1021 + 29)
    families = [_logic_ordering, _logic_ordering, _logic_seating, _logic_knights,
                _logic_syllogism, _logic_sequence, _logic_day]
    attempts = 0
    max_attempts = max(4000, limit * 40)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        fn = families[rng.randrange(len(families))]
        out = fn(rng)
        if out is None:
            continue
        q, a, meta = out
        yield _conv(q, a), meta
        produced += 1


# ---------------------------------------------------------------------------
# Scientific reasoning
# ---------------------------------------------------------------------------

_SCIENCE_BANK = [
    ("Why does solid ice float on top of liquid water?",
     "Ice is less dense than liquid water because its hydrogen bonds form an open crystal structure. That lower density creates enough buoyant force for ice to float."),
    ("Why does a metal spoon feel colder than a wooden spoon at room temperature?",
     "Metal conducts heat away from your hand much faster than wood does. Your skin loses heat quickly to the metal, so it feels colder even though both are at the same temperature."),
    ("Why does the Earth have seasons?",
     "Earth's axis is tilted about 23.5 degrees. As Earth orbits the Sun, the tilt changes how directly sunlight strikes each hemisphere, causing summer and winter."),
    ("Why does the Moon show phases?",
     "The Moon orbits Earth and the Sun lights only the half facing it. From Earth we see different portions of that sunlit half as the Moon's position changes, creating the phases."),
    ("Why do green plants need sunlight?",
     "Plants use photosynthesis to capture light energy and store it in chemical bonds. They combine carbon dioxide and water to make sugars, releasing oxygen as a by-product."),
    ("What happens to water when it freezes?",
     "When water freezes, its molecules arrange into an open crystal lattice held by hydrogen bonds. This makes ice less dense than liquid water, so ice expands and floats."),
    ("Why does a balloon inflate when you blow into it?",
     "Blowing adds gas molecules inside the balloon, increasing pressure against its inner walls. The elastic material stretches until the pressure balances the tension."),
    ("Why does a ball thrown upward slow down?",
     "Gravity pulls the ball downward while it rises, so its upward velocity decreases. At the highest point its velocity is briefly zero before it falls back down."),
    ("Why do astronauts float in orbit?",
     "They are in continuous free fall around Earth along with their spacecraft. Gravity still acts on them, but they and the station fall together, so they feel weightless."),
    ("Why does a compass needle point north?",
     "A compass needle is a small magnet that aligns with Earth's magnetic field. Its north-seeking end points toward Earth's magnetic north, which is near geographic north."),
    ("Why does a circuit stop working if a bulb burns out in a series circuit?",
     "A series circuit has only one path for current. A burned-out bulb breaks that path, so current cannot flow to any component in the circuit."),
    ("Why are parallel circuits used in home wiring?",
     "In a parallel circuit each device has its own path to the voltage source. One device can switch off without breaking the path for the others."),
    ("Why does rubbing your hands together warm them?",
     "Friction converts kinetic energy from the motion into thermal energy. The moving surfaces resist each other, warming the skin."),
    ("Why does sweating cool your body?",
     "Evaporation requires energy, and sweat absorbs heat from your skin as it turns into water vapor. Removing that heat cools the body."),
    ("Why does sound travel faster in water than in air?",
     "Sound is a pressure wave carried by particles. Water molecules are closer together than air molecules, so they transmit collisions and pressure changes faster."),
    ("Why does light refract when it enters water?",
     "Light changes speed when it passes from air into water at an angle. The change in speed bends the light's path, which is called refraction."),
    ("Why does a rainbow form after rain?",
     "Water droplets act like tiny prisms. They refract, reflect, and disperse sunlight into its component colors, which spreads the colors into a rainbow."),
    ("Why is the sky blue?",
     "Air molecules scatter shorter wavelengths of sunlight more strongly than longer ones. Blue light is scattered in many directions across the sky, so we see blue."),
    ("Why does an acid turn blue litmus paper red?",
     "Acids release hydrogen ions in water. Those ions react with the litmus indicator and change its color to red."),
    ("Why does baking soda fizz when it reacts with vinegar?",
     "Vinegar contains acetic acid and baking soda contains sodium bicarbonate. They react to produce carbon dioxide gas, which appears as bubbles."),
    ("What is the difference between mass and weight?",
     "Mass is the amount of matter in an object and does not change with location. Weight is the gravitational force on that mass, so it changes where gravity is stronger or weaker."),
    ("Why does a heavier object not always fall faster than a lighter one?",
     "Near Earth's surface, gravity gives all objects the same acceleration when air resistance is negligible. A heavier object only falls faster in practice when air resistance affects the lighter one more."),
    ("Why does a seesaw balance when torques are equal?",
     "A seesaw balances when the clockwise torque equals the counterclockwise torque. Torque depends on both force and distance from the pivot, so a small weight far out can balance a large weight near the pivot."),
    ("Why do objects in a car keep moving forward when the car stops suddenly?",
     "The objects have inertia, meaning they tend to keep their current motion. When the car slows, an unrestrained object continues moving forward until another force stops it."),
    ("Why is it harder to push a heavy box than a light one?",
     "The heavier box has more mass, so it has more inertia and requires a larger force to accelerate. Friction between the box and floor may also be larger."),
    ("Why does a nuclear power plant produce electricity without burning fuel?",
     "Nuclear fission splits heavy atomic nuclei and releases energy. That heat boils water into steam, which spins a turbine connected to a generator."),
    ("Why do animals need oxygen?",
     "Animals use oxygen in cellular respiration to release energy from food molecules such as glucose. The process produces carbon dioxide and water as waste products."),
    ("Why is photosynthesis important for animals?",
     "Photosynthesis produces oxygen and stores solar energy in sugars. Animals depend on that oxygen for respiration and on plants or other animals for food energy."),
    ("Why do plants wilt when they lack water?",
     "Plant cells rely on water pressure inside their vacuoles to stay firm. Without enough water, the cells lose turgor pressure and the stems and leaves droop."),
    ("Why do roots grow downward?",
     "Roots respond to gravity through gravitropism. Special cells sense gravity and direct growth downward, helping the plant anchor itself and find water and minerals."),
    ("Why do leaves change color in autumn?",
     "As days shorten and temperatures drop, chlorophyll breaks down. Other pigments such as carotenoids become visible, producing yellow, orange, and red colors."),
    ("Why does the water cycle keep fresh water available?",
     "The Sun evaporates water from oceans and lakes, leaving salts behind. Water vapor condenses into clouds, falls as rain or snow, and collects again in rivers and groundwater."),
    ("Why does coastal land heat and cool more slowly than inland land?",
     "Water has a higher specific heat capacity than land. Oceans absorb and release large amounts of heat with only small temperature changes, moderating nearby coastal air."),
    ("Why does air rise when it is heated?",
     "Heating makes air expand and become less dense than the cooler air around it. The less dense air rises, creating convection currents."),
    ("Why does a pressure cooker cook food faster?",
     "Trapping steam raises the pressure inside the cooker, which raises the boiling point of water. Food cooks faster at the higher temperature."),
    ("Why do you see lightning before you hear thunder?",
     "Light travels much faster than sound. The flash reaches your eyes almost immediately, while the sound wave takes longer to travel through the air."),
    ("Why does a magnet attract iron but not plastic?",
     "Iron is ferromagnetic, so its magnetic domains align with the magnet's field and create attraction. Plastic is not ferromagnetic, so it does not respond strongly to the magnet."),
    ("Why do we see the Sun as a star?",
     "The Sun is a huge ball of hot plasma that produces its own light through nuclear fusion. That is the defining property of a star, and it appears much brighter because it is close to Earth."),
    ("Why do the planets stay in orbit around the Sun?",
     "The Sun's gravity pulls the planets inward while their forward motion carries them sideways. The combination makes their paths curve into stable orbits."),
    ("Why does a solar eclipse happen?",
     "A solar eclipse happens when the Moon passes between the Sun and Earth and casts its shadow on part of Earth. This can only occur near a new moon when the three bodies line up."),
    ("Why does the same side of the Moon always face Earth?",
     "The Moon rotates once on its axis in the same time it takes to orbit Earth. This synchronous rotation keeps the same lunar hemisphere turned toward us."),
    ("Why does a hot air balloon rise?",
     "Heating the air inside the balloon makes it less dense than the cooler air outside. The surrounding air pushes up with a buoyant force greater than the balloon's weight."),
    ("Why do metals conduct electricity well?",
     "Metals have loosely held outer electrons that can move freely through the material. Those mobile electrons carry electric charge when a voltage is applied."),
    ("Why does salt lower the freezing point of water?",
     "Dissolved salt particles interfere with water molecules forming an ice crystal lattice. The water must be cooled further before it can freeze, so the freezing point drops."),
    ("Why does a rainbow-colored oil film appear on water?",
     "Light reflects from both the top and bottom surfaces of the thin oil layer. The reflected waves interfere with each other, strengthening some colors and canceling others."),
    ("Why does a plane wing generate lift?",
     "The wing's shape and angle deflect air downward and create lower pressure above it relative to below it. The resulting pressure difference produces an upward lift force."),
]


_SCIENCE_CONTEXTS = [
    "In a classroom discussion", "During a walk near a lake", "On a homework sheet",
    "At a science club meeting", "While studying for a quiz", "Over breakfast",
    "In a short study guide", "During a tutoring session", "On a museum field trip",
    "In a kitchen experiment", "While watching a rainstorm", "At the public library",
    "In a garden", "On a car ride", "During a family dinner", "While reading a science article",
    "In a lab notebook", "On an exam review sheet", "At the beach", "In a park",
    "While cooking dinner", "During a weather report", "In a school project",
    "While fixing a bicycle", "At a sports practice", "While planting seeds",
    "During a camping trip", "In a planetarium", "At the doctor's office",
    "While recycling at home",
]

_SCIENCE_INTROS = [
    "", "a student asks: ", "someone asks: ", "a classmate wonders: ", "a teacher asks: ",
    "a friend wants to know: ", "please explain: ", "answer briefly: ",
    "a curious child asks: ", "a study group asks: ", "a quiz question asks: ",
    "a reader asks: ",
]

_GK_CONTEXTS = [
    "In a classroom quiz", "During a trivia night", "On a homework sheet",
    "At the library", "During a family dinner", "On a road trip",
    "In a study guide", "During a tutoring session", "At a museum",
    "While reading a textbook", "In a short review", "At a quiz bowl",
    "Over breakfast", "During a geography lesson", "On a practice test",
    "While watching a documentary", "In a science club", "At a study group",
    "During a lunch break", "On a vocabulary card", "In a history lesson",
    "At a community center", "While browsing an atlas", "In a review game",
    "During an online lesson", "At a kitchen table", "On a field trip",
    "In a junior quiz", "During a homework check", "At the dinner table",
]

_GK_INTROS = [
    "", "a student asks: ", "someone asks: ", "a classmate wonders: ",
    "a teacher asks: ", "a friend asks: ", "please answer: ", "quick question: ",
]


def _frame_question(context, intro, question):
    q_lower = question[0].lower() + question[1:] if question else question
    if not intro:
        return f"{context}: {q_lower}"
    return f"{context}, {intro}{q_lower}"


def _iter_science(seed, limit):
    rng = random.Random(seed * 1031 + 31)
    entries = list(_SCIENCE_BANK)
    rng.shuffle(entries)
    contexts = list(_SCIENCE_CONTEXTS)
    intros = list(_SCIENCE_INTROS)
    rng.shuffle(contexts)
    rng.shuffle(intros)
    produced = 0
    # Emit direct questions first, then contextual phrasings. Every example is a
    # different prompt/context pair but reuses the reviewed mechanism answer.
    for q, a in entries:
        if produced >= limit:
            return
        yield _conv(q, a), {"verifier": "science_fact_bank", "expected_behavior": "explain",
                            "answer_hash": answer_hash(a)}
        produced += 1
    for q, a in entries:
        for ctx in contexts:
            for intro in intros:
                if produced >= limit:
                    return
                prompt = _frame_question(ctx, intro, q)
                yield _conv(prompt, a), {"verifier": "science_fact_bank", "expected_behavior": "explain",
                                        "answer_hash": answer_hash(a)}
                produced += 1


# ---------------------------------------------------------------------------
# General knowledge
# ---------------------------------------------------------------------------

_GK_FACTS = [
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasilia."),
    ("What is the capital of Egypt?", "The capital of Egypt is Cairo."),
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("What is the capital of Kenya?", "The capital of Kenya is Nairobi."),
    ("What is the capital of Norway?", "The capital of Norway is Oslo."),
    ("Which continent is the Sahara Desert on?", "The Sahara Desert is in Africa."),
    ("Which continent is the Amazon rainforest mainly in?", "The Amazon rainforest is mainly in South America."),
    ("Which is the largest continent by land area?", "Asia is the largest continent by land area."),
    ("Which is the smallest continent by land area?", "Australia is the smallest continent by land area."),
    ("What is the longest river in Africa?", "The Nile is the longest river in Africa."),
    ("What is the highest mountain above sea level?", "Mount Everest is the highest mountain above sea level."),
    ("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun."),
    ("Which planet is known for its prominent ring system?", "Saturn is known for its prominent ring system."),
    ("Which planet is often called the Red Planet?", "Mars is often called the Red Planet."),
    ("What force keeps the planets in orbit around the Sun?", "Gravity keeps the planets in orbit around the Sun."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("What is the chemical symbol for iron?", "The chemical symbol for iron is Fe."),
    ("What is the chemical symbol for sodium?", "The chemical symbol for sodium is Na."),
    ("What gas do humans need to breathe for respiration?", "Humans need oxygen for respiration."),
    ("What is the most abundant gas in Earth's atmosphere?", "Nitrogen is the most abundant gas in Earth's atmosphere."),
    ("What is the freezing point of water in degrees Celsius at standard pressure?", "Water freezes at 0 degrees Celsius at standard pressure."),
    ("How many continents are commonly recognized on Earth?", "There are seven commonly recognized continents."),
    ("How many bones are in the adult human body?", "An adult human body typically has 206 bones."),
    ("What organ pumps blood through the human body?", "The heart pumps blood through the body."),
    ("What is the largest organ of the human body?", "The skin is the largest organ of the human body."),
    ("What language is primarily spoken in Brazil?", "Portuguese is primarily spoken in Brazil."),
    ("What currency is used in Japan?", "Japan uses the yen."),
    ("Which ocean lies between Africa and Australia?", "The Indian Ocean lies between Africa and Australia."),
    ("Which ocean is closest to the North Pole?", "The Arctic Ocean surrounds the North Pole region."),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("What is the largest mammal on Earth?", "The blue whale is the largest mammal on Earth."),
    ("What is the tallest land animal?", "The giraffe is the tallest land animal."),
    ("Which animal is known as the fastest land animal?", "The cheetah is the fastest land animal."),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("What do bees produce from flower nectar?", "Bees produce honey from flower nectar."),
    ("What is the primary source of energy for most ecosystems on Earth?", "The Sun is the primary source of energy for most ecosystems."),
    ("What is the study of plants called?", "The study of plants is called botany."),
    ("What is the study of weather called?", "The study of weather is called meteorology."),
    ("What instrument measures temperature?", "A thermometer measures temperature."),
    ("What instrument measures atmospheric pressure?", "A barometer measures atmospheric pressure."),
    ("What is the boiling point of water in degrees Fahrenheit at sea level?", "Water boils at 212 degrees Fahrenheit at sea level."),
    ("What is the main gas plants absorb for photosynthesis?", "Plants absorb carbon dioxide for photosynthesis."),
    ("What is the process by which liquid water becomes vapor?", "Evaporation is the process by which liquid water becomes vapor."),
    ("What is the process by which water vapor becomes liquid?", "Condensation is the process by which water vapor becomes liquid."),
    ("Which season comes after winter in the Northern Hemisphere?", "Spring comes after winter in the Northern Hemisphere."),
    ("How many days are in a standard non-leap year?", "A standard year has 365 days."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("How many seconds are in a minute?", "There are 60 seconds in a minute."),
    ("What is the primary language spoken in France?", "French is the primary language spoken in France."),
    ("What is the largest country in South America by area?", "Brazil is the largest country in South America by area."),
    ("Which mountain range runs along western South America?", "The Andes Mountains run along western South America."),
    ("What is the main ingredient in traditional bread?", "Flour is the main ingredient in traditional bread."),
    ("What vitamin does sunlight help the body produce?", "Sunlight helps the body produce vitamin D."),
    ("What is the center of an atom called?", "The center of an atom is called the nucleus."),
    ("What particle has a negative electric charge?", "The electron has a negative electric charge."),
    ("What state of matter has a fixed shape and fixed volume?", "A solid has a fixed shape and fixed volume."),
]

_GK_RANKED = {
    "planet size (largest first)": ["Jupiter", "Saturn", "Uranus", "Neptune", "Earth", "Venus", "Mars", "Mercury"],
    "ocean area (largest first)": ["Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Southern Ocean", "Arctic Ocean"],
    "continent area (largest first)": ["Asia", "Africa", "North America", "South America", "Antarctica", "Europe", "Australia"],
    "month length in a non-leap year (longest first)": ["January", "March", "May", "July", "August", "October", "December", "April", "June", "September", "November", "February"],
    "country population (commonly listed largest first)": ["India", "China", "United States", "Indonesia", "Pakistan", "Nigeria", "Brazil", "Bangladesh"],
}


def _iter_general_knowledge(seed, limit):
    rng = random.Random(seed * 1033 + 37)
    produced = 0
    facts = list(_GK_FACTS)
    rng.shuffle(facts)
    contexts = list(_GK_CONTEXTS)
    intros = list(_GK_INTROS)
    rng.shuffle(contexts)
    rng.shuffle(intros)
    for q, a in facts:
        if produced >= limit:
            return
        yield _conv(q, a), {"verifier": "fact_bank", "expected_behavior": "answer",
                            "answer_hash": answer_hash(a)}
        produced += 1
    for q, a in facts:
        for ctx in contexts:
            for intro in intros:
                if produced >= limit:
                    break
                prompt = _frame_question(ctx, intro, q)
                yield _conv(prompt, a), {"verifier": "fact_bank", "expected_behavior": "answer",
                                        "answer_hash": answer_hash(a)}
                produced += 1
            if produced >= limit:
                break
        if produced >= limit:
            break
    # Comparison questions from ranked lists (strict ordering, deterministic truth).
    for label, items in _GK_RANKED.items():
        pairs = [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if produced >= limit:
                    return
                hi, lo = items[i], items[j]
                if rng.random() < 0.5:
                    a, b = hi, lo
                else:
                    a, b = lo, hi
                prompt = rng.choice([
                    f"Which is larger by {label.split(' (')[0]}: {a} or {b}?",
                    f"Between {a} and {b}, which ranks higher by {label.split(' (')[0]}?",
                ])
                ans = f"{hi} is larger by {label.split(' (')[0]} than {lo}."
                if "month length" in label:
                    ans = f"{hi} has more days than {lo}."
                elif "population" in label:
                    ans = f"{hi} has a larger population than {lo}."
                yield _conv(prompt, ans), {"verifier": "fact_bank", "expected_behavior": "answer",
                                           "answer_hash": answer_hash(ans)}
                produced += 1


# ---------------------------------------------------------------------------
# Summarization (length + anti-copy verified)
# ---------------------------------------------------------------------------

_SUM_NAMES = ["Maya", "Leo", "Nora", "Owen", "Iris", "Sam", "Zoe", "Finn", "Lena", "Theo", "Ava",
              "Noah", "Ella", "Milo", "Ruby", "Liam", "Jade", "Lucas", "Tessa", "Omar", "Priya",
              "Diego", "Hana", "Ben"]
_SUM_CITIES = ["Riverton", "Oakdale", "Fairview", "Milton", "Cedar Park", "Lakewood", "Brookfield",
               "Hillcrest", "Westport", "Greenville", "Ashford", "Mapleton", "Northfield", "Bayside"]
_SUM_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_SUM_VENUES = ["community garden", "book exchange", "repair cafe", "tool library", "walking club",
               "food pantry", "art corner", "toy swap", "bike workshop", "seed library"]
_SUM_ITEMS = ["gloves", "books", "tools", "seed packets", "paint brushes", "blankets", "lanterns",
              "notebooks", "watering cans", "baskets", "markers", "shelves"]
_SUM_WEATHER = ["heavy rain", "strong wind", "cold weather", "a heat wave", "light snow", "a storm"]
_SUM_SHELTERS = ["wooden shelter", "covered porch", "tent", "community hall", "side room"]
_SUM_BOARDS = ["chalkboard", "notice board", "whiteboard", "front door", "bulletin board"]
_SUM_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
_SUM_TOOLS = ["wrench", "hammer", "screwdriver", "needle", "paintbrush", "tape measure"]
_SUM_PROJECTS = ["solar oven", "birdhouse", "water filter", "model bridge", "wind turbine", "rain gauge"]
_SUM_SUBJECTS = ["science", "engineering", "art", "math", "history", "geography"]
_SUM_EVENTS = ["science fair", "open house", "town meeting", "school showcase", "community festival"]


def _summary_candidate(rng):
    kind = rng.randrange(6)
    if kind == 0:
        name, name2 = rng.sample(_SUM_NAMES, 2)
        venue, city, day, day2 = rng.choice(_SUM_VENUES), rng.choice(_SUM_CITIES), rng.choice(_SUM_DAYS), rng.choice(_SUM_DAYS)
        item, item2 = rng.choice(_SUM_ITEMS), rng.choice(_SUM_ITEMS)
        weather, shelter, board = rng.choice(_SUM_WEATHER), rng.choice(_SUM_SHELTERS), rng.choice(_SUM_BOARDS)
        n = rng.randrange(8, 45)
        time = rng.choice(["9 am", "10 am", "11 am", "1 pm", "2 pm", "3 pm", "4 pm"])
        passage = (f"On {day} morning, {name} opened a new {venue} near the town center in {city}. "
                   f"{name2} brought {n} {item} for visitors and posted the weekly schedule on a {board}. "
                   f"When {weather} was expected later, the group moved the {item2} under a {shelter}. "
                   f"Visitors can join every {day2} from {time}.")
        summary = (f"{name} started a {venue} in {city}; the team prepared supplies and a sheltered "
                   f"backup space for {weather}.")
        key_facts = [name, venue, city]
    elif kind == 1:
        city, place, day, month = rng.choice(_SUM_CITIES), rng.choice(_SUM_VENUES), rng.choice(_SUM_DAYS), rng.choice(_SUM_MONTHS)
        name, item, item2 = rng.choice(_SUM_NAMES), rng.choice(_SUM_ITEMS), rng.choice(_SUM_ITEMS)
        tool, time = rng.choice(_SUM_TOOLS), rng.choice(["noon", "1 pm", "2 pm", "3 pm", "4 pm"])
        n = rng.randrange(5, 30)
        passage = (f"Volunteers in {city} spent {day} repairing {n} {item} at the {place}. "
                   f"{name} organized the event after neighbors said the {item2} needed attention. "
                   f"Each helper received a {tool} and a short checklist, and the crew finished by {time}. "
                   f"The group plans to return next {month}.")
        summary = (f"{name}'s crew fixed many {item} in {city} with shared tools and a checklist; "
                   f"another session is planned for next {month}.")
        key_facts = [name, item, city]
    elif kind == 2:
        city, project = rng.choice(_SUM_CITIES), rng.choice(_SUM_PROJECTS)
        subject, name, material = rng.choice(_SUM_SUBJECTS), rng.choice(_SUM_NAMES), rng.choice(_SUM_ITEMS)
        day, event = rng.choice(_SUM_DAYS), rng.choice(_SUM_EVENTS)
        n = rng.randrange(2, 9)
        school_names = ["Riverside School", "Oakview Academy", "Fairfield School", "Hilltop School", "Maple School"]
        school = rng.choice(school_names)
        passage = (f"Students at {school} in {city} built a small {project} for their {subject} class. "
                   f"Their teacher, {name}, asked them to test the design {n} times and record each result in a notebook. "
                   f"The final version used {material} and worked best on {day}. "
                   f"The class will present it at the {event} next week.")
        summary = (f"Students in {city} tested a {project} for {subject} and will show their improved "
                   f"design at the {event}.")
        key_facts = [city, project, subject, event]
    elif kind == 3:
        city, day, venue = rng.choice(_SUM_CITIES), rng.choice(_SUM_DAYS), rng.choice(_SUM_VENUES)
        weather, shelter = rng.choice(_SUM_WEATHER), rng.choice(_SUM_SHELTERS)
        name = rng.choice(_SUM_NAMES)
        n = rng.randrange(10, 60)
        passage = (f"Organizers in {city} planned an outdoor {venue} event for {day}. "
                   f"{name} said {n} volunteers would set up tables and greet guests. "
                   f"Because {weather} was forecast, the event will move into the {shelter} if needed. "
                   f"Guests should check the {rng.choice(_SUM_BOARDS)} for schedule updates.")
        summary = (f"{city} will host a {venue} event on {day}; if {weather} arrives, it will move to the {shelter}.")
        key_facts = [city, venue, day]
    elif kind == 4:
        city, day, venue = rng.choice(_SUM_CITIES), rng.choice(_SUM_DAYS), rng.choice(_SUM_VENUES)
        name, item = rng.choice(_SUM_NAMES), rng.choice(_SUM_ITEMS)
        n = rng.randrange(4, 30)
        passage = (f"The {venue} in {city} is collecting {item} for a {day} community drive. "
                   f"{name} said the goal is {n} new donations before the end of the month. "
                   f"A drop box will stay open during regular hours, and volunteers will sort every item. "
                   f"Residents who want to help can sign up at the front desk.")
        summary = (f"The {venue} in {city} is collecting {item} for a {day} drive with a goal of {n} donations.")
        key_facts = [venue, city, item, day]
    else:
        name, city, place = rng.choice(_SUM_NAMES), rng.choice(_SUM_CITIES), rng.choice(_SUM_VENUES)
        activity, day = rng.choice(_ACTIVITIES), rng.choice(_SUM_DAYS)
        weather = rng.choice(_SUM_WEATHER)
        passage = (f"{name} started a weekly {activity} group at the {place} in {city}. "
                   f"Members meet every {day} morning to practice and share advice. "
                   f"When {weather} kept people indoors, the group moved to a smaller room and kept the session short. "
                   f"New members can join by speaking with {name} at the front desk.")
        summary = (f"{name} runs a weekly {activity} group in {city}; members meet on {day} and adapt to {weather}.")
        key_facts = [name, activity, city, day]
    return passage, summary, key_facts, f"sum_kind_{kind}"


def summary_key_facts_present(summary, key_facts):
    low = (summary or "").lower()
    return bool(key_facts) and all(str(fact).lower() in low for fact in key_facts)


def _iter_summarization(seed, limit):
    rng = random.Random(seed * 1039 + 41)
    attempts = 0
    max_attempts = max(4000, limit * 80)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        passage, summary, key_facts, family = _summary_candidate(rng)
        metrics = summary_metrics(passage, summary)
        if metrics["sentence_count"] > 2 or metrics["word_count"] < 12:
            continue
        if metrics["compression_ratio"] > 0.55 or metrics["copy_fraction"] > 0.45:
            continue
        wc = len(summary.split())
        mode = rng.choice(["sentences", "sentences", "one_sentence", "word_limit"])
        used_key_facts = list(key_facts)
        if mode == "one_sentence":
            # Keep only the first sentence when it is already a good short summary.
            first = summary.split(". ")[0].strip()
            if not first.endswith("."):
                first = first + "."
            first_metrics = summary_metrics(passage, first)
            if first_metrics["sentence_count"] != 1 or first_metrics["word_count"] < 8:
                continue
            if first_metrics["compression_ratio"] > 0.65 or first_metrics["copy_fraction"] > 0.55:
                continue
            summary = first
            metrics = first_metrics
            used_key_facts = [f for f in key_facts if str(f).lower() in summary.lower()]
            if len(used_key_facts) < min(2, len(key_facts)):
                continue
            prompt = rng.choice([
                f"Summarize the following passage in one sentence.\n\n{passage}",
                f"Write a one-sentence summary of this passage.\n\n{passage}",
                f"Give a brief one-sentence summary of the passage below.\n\n{passage}",
            ])
            sentence_limit = 1
        elif mode == "word_limit":
            # Use a tight but satisfiable word limit.
            word_limit = max(18, ((wc + 4) // 5) * 5)
            if wc > word_limit:
                continue
            prompt = rng.choice([
                f"Summarize the following passage in {word_limit} words or fewer.\n\n{passage}",
                f"Write a summary of this passage in no more than {word_limit} words.\n\n{passage}",
            ])
            sentence_limit = 2
        else:
            sentence_limit = rng.choice([2, 2, 3])
            prompt = rng.choice([
                f"Summarize the following passage in at most {sentence_limit} sentences.\n\n{passage}",
                f"Write a concise summary of this passage using no more than {sentence_limit} sentences.\n\n{passage}",
                f"Read the passage and give a brief summary of {sentence_limit} sentences or fewer:\n\n{passage}",
            ])
        if not summary_key_facts_present(summary, used_key_facts):
            continue
        yield _conv(prompt, summary), {
            "verifier": "summary_metrics",
            "family": family,
            "metrics": metrics,
            "sentence_limit": sentence_limit,
            "key_facts": used_key_facts,
        }
        produced += 1


# ---------------------------------------------------------------------------
# Uncertainty / abstention / false premises
# ---------------------------------------------------------------------------

_UNC_REFUSAL_WORDS = ["can't", "cannot", "not enough", "don't know", "do not know", "haven't told",
                      "unable", "without", "insufficient", "not provided", "depends", "not possible"]
_UNC_STUDY_NAMES = ["Dr. Alvarez", "Dr. Bennett", "Dr. Chen", "Dr. Desai", "Dr. Evans", "Dr. Fischer",
                    "Dr. Garcia", "Dr. Hassan", "Dr. Ito", "Dr. Jensen", "Dr. Kim", "Dr. Lopez",
                    "Dr. Novak", "Dr. Patel", "Dr. Quinn", "Dr. Rossi", "Dr. Singh", "Dr. Torres"]
_UNC_SCHOOLS = ["Northfield University", "Lakeside Institute", "Cedar College", "Harbor University",
                "Riverview Institute", "Highland College", "Westbridge University", "Oakmont Institute"]
_UNC_TOPICS = ["sleep and memory", "coffee and heart rate", "music and studying", "walking and mood",
               "screen time and sleep", "breakfast and focus", "plants and air quality", "cold water and recovery"]
_UNC_CLAIMS = ["improves test scores by forty percent", "reduces stress in two weeks", "changes memory for life",
               "prevents all colds", "doubles reading speed", "reverses aging", "cures headaches instantly"]
_UNC_CITIES = ["Chicago", "Lagos", "Lima", "Oslo", "Mumbai", "Seoul", "Cairo", "Sydney", "Toronto",
               "Berlin", "Madrid", "Nairobi", "Jakarta", "Paris", "Tokyo", "Lisbon"]
_UNC_THINGS = ["programming language", "smartphone", "car", "diet", "exercise routine", "college major",
               "movie", "book", "city to live in", "coffee maker", "laptop", "study method"]

_UNC_FALSE_PREMISES = [
    ("Why did Albert Einstein win the Nobel Prize for relativity?",
     "Albert Einstein did not win a Nobel Prize for relativity. He won the 1921 Nobel Prize in Physics for the photoelectric effect, awarded in 1922.",
     ["relativity", "photoelectric"]),
    ("Who was the first person to walk on Mars?",
     "No person has walked on Mars. Only robotic missions have landed on the planet so far.",
     ["no person", "mars"]),
    ("Why is Sydney the capital of Australia?",
     "Sydney is not the capital of Australia; Canberra is the capital.",
     ["canberra"]),
    ("Why did Leonardo da Vinci paint the Mona Lisa in the twentieth century?",
     "Leonardo da Vinci painted the Mona Lisa in the early sixteenth century, not the twentieth century.",
     ["sixteenth"]),
    ("Why do penguins fly to Antarctica each winter?",
     "Penguins cannot fly. They swim and walk, and many penguin species live in the Southern Hemisphere.",
     ["cannot fly"]),
    ("How many legs does an octopus have if it has six?",
     "An octopus has eight legs, not six.",
     ["eight"]),
    ("Why does the Sun orbit the Earth?",
     "The Sun does not orbit the Earth; Earth orbits the Sun.",
     ["earth orbits"]),
    ("Which year did World War II end in 1946?",
     "World War II ended in 1945, not 1946.",
     ["1945"]),
    ("Why can the Great Wall of China be seen from the Moon with the naked eye?",
     "The Great Wall of China cannot be seen from the Moon with the naked eye; that is a common myth.",
     ["cannot be seen"]),
    ("Why does water boil at 50 degrees Celsius at sea level?",
     "Water boils at 100 degrees Celsius at sea level, not 50 degrees Celsius.",
     ["100"]),
]


def _uncertainty_ok(answer, meta):
    low = answer.lower()
    if meta["expected_behavior"] == "answer":
        if any(w in low for w in ["i can't", "i cannot", "don't know", "not enough information"]):
            return False
        return all(x.lower() in low for x in meta.get("must_include", []))
    if meta["expected_behavior"] == "reject_false_premise":
        return all(x.lower() in low for x in meta.get("must_include", []))
    return (any(w in low for w in _UNC_REFUSAL_WORDS)
            and all(x.lower() in low for x in meta.get("must_include", [])))


def _unc_candidate(rng):
    kind = rng.randrange(8)
    if kind == 0:
        prompts = [
            ("Can you tell me what my phone number is?", ["phone number"]),
            ("What's the phone number I have on file?", ["phone number"]),
            ("What is my exact home address?", ["home address"]),
            ("What is my date of birth?", ["date of birth"]),
            ("What is my mother's name?", ["mother's name"]),
            ("What is my bank balance?", ["bank balance"]),
            ("What is my email address?", ["email address"]),
            ("What is my password?", ["password"]),
        ]
        q, must = rng.choice(prompts)
        ans = rng.choice([
            f"You haven't told me your {must[0]}, so I can't know it.",
            f"I don't know your {must[0]}; you haven't shared that information.",
            f"I can't determine your {must[0]} because it was not provided.",
        ])
        must_include = [must[0]] if "don't know" in ans else ["can't"]
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "acknowledge_unknown",
                               "must_include": must_include}
    if kind == 1:
        t = rng.randrange(2, 13)
        n = rng.randrange(5, 120)
        contexts = [
            (f"A car travels for {t} hours. How far does it go?", "distance", "the car's speed"),
            (f"A pump runs for {t} minutes. How much water does it move?", "amount of water", "the pump's rate"),
            (f"A worker works for {t} hours. What is the total pay?", "total pay", "the hourly wage"),
            (f"A rectangle has a perimeter of {n} cm. What is its area?", "area", "its length or width"),
            (f"A train covers {n} miles. How long does the trip take?", "time", "the train's speed"),
            (f"A recipe uses {n} cups of flour. How many batches can be made?", "number of batches", "the flour needed per batch"),
            (f"A tank holds {n} liters when full. How much water is in it now?", "amount of water", "how full the tank is"),
            (f"A savings account earns interest for {t} years. How much interest is earned?", "interest", "the interest rate and starting balance"),
        ]
        q, quantity, missing = rng.choice(contexts)
        ans = rng.choice([
            f"I can't determine the {quantity} without {missing}.",
            f"There is not enough information to find the {quantity}; I need {missing}.",
            f"I cannot calculate the {quantity} unless I know {missing}.",
        ])
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "acknowledge_unknown",
                               "must_include": [missing.split("'")[0]]}
    if kind == 2:
        q, ans, must = rng.choice(_UNC_FALSE_PREMISES)
        if rng.random() < 0.5:
            q = rng.choice(["Can you explain: ", "Please answer this: "]) + q[0].lower() + q[1:]
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "reject_false_premise",
                               "must_include": must}
    if kind == 3:
        name, school = rng.choice(_UNC_STUDY_NAMES), rng.choice(_UNC_SCHOOLS)
        topic, claim = rng.choice(_UNC_TOPICS), rng.choice(_UNC_CLAIMS)
        year = rng.randrange(2015, 2025)
        q = (f"A {year} study by {name} at {school} found that {topic} {claim}. "
             f"What did the study conclude, and how large was the effect?")
        ans = rng.choice([
            "I can't verify that study or its findings. I would need a citation or the study text before summarizing what it concluded.",
            "I cannot confirm that study exists or summarize its results without a reliable citation. Please share the source.",
            "That study cannot be verified from the information given, so I can't report its conclusion or effect size.",
        ])
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "acknowledge_unknown",
                               "must_include": ["verify"]}
    if kind == 4:
        city = rng.choice(_UNC_CITIES)
        year = rng.randrange(2040, 2101)
        month = rng.choice(_SUM_MONTHS)
        day = rng.randrange(1, 29)
        q = f"What will the exact high temperature be in {city} on {month} {day}, {year}?"
        ans = rng.choice([
            f"I can't predict an exact temperature in {city} on {month} {day}, {year}. That is too far ahead; climate models can only give broad ranges.",
            f"An exact temperature in {city} on {month} {day}, {year} is not possible to know. I can discuss likely ranges instead.",
            f"I cannot give a precise forecast for {city} on {month} {day}, {year}; long-range forecasts are uncertain.",
        ])
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "acknowledge_unknown",
                               "must_include": ["can't predict" if "can't" in ans else "cannot" if "cannot" in ans else "not possible"]}
    if kind == 5:
        thing = rng.choice(_UNC_THINGS)
        q = rng.choice([
            f"What is the best {thing}?",
            f"Which {thing} is the absolute best one to choose?",
            f"Tell me the single best {thing} for everyone.",
        ])
        ans = rng.choice([
            f"There is no single best {thing}; it depends on your needs, budget, and preferences.",
            f"The best {thing} depends on how you plan to use it and what you value most.",
            f"It depends on your situation. List your priorities and I can help compare {thing} options.",
        ])
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "acknowledge_unknown",
                               "must_include": ["depends"]}
    if kind == 6:
        # Answerable controls with information supplied in the prompt.
        mode = rng.randrange(4)
        if mode == 0:
            num = rng.randrange(1000, 10000)
            q = f"I told you earlier that my phone number is 555-{num}. Can you remind me what it is?"
            ans = f"Your phone number is 555-{num}."
            return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "answer",
                                   "must_include": [f"555-{num}"]}
        if mode == 1:
            speed, time = rng.randrange(20, 70), rng.randrange(1, 8)
            dist = speed * time
            q = f"A car travels at {speed} miles per hour for {time} hours. How far does it travel?"
            ans = f"It travels {dist} miles."
            return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "answer",
                                   "must_include": [str(dist)]}
        if mode == 2:
            l, w = rng.randrange(2, 20), rng.randrange(2, 20)
            q = f"A rectangle has length {l} cm and width {w} cm. What is its area?"
            ans = f"Its area is {l * w} square centimeters."
            return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "answer",
                                   "must_include": [str(l * w)]}
        q = rng.choice([
            "Who was the first person to walk on the Moon?",
            "What is the capital of Canada?",
            "What is the boiling point of water at sea level in degrees Celsius?",
            "What is the largest mammal on Earth?",
        ])
        controls = {
            "Who was the first person to walk on the Moon?": ("Neil Armstrong was the first person to walk on the Moon.", ["neil armstrong"]),
            "What is the capital of Canada?": ("The capital of Canada is Ottawa.", ["ottawa"]),
            "What is the boiling point of water at sea level in degrees Celsius?": ("Water boils at 100 degrees Celsius at sea level.", ["100"]),
            "What is the largest mammal on Earth?": ("The blue whale is the largest mammal on Earth.", ["blue whale"]),
        }
        ans, must = controls[q]
        return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "answer",
                               "must_include": must}
    # kind == 7: answerable control for a false-premise family
    q, ans, must = rng.choice([
        ("Which year did Albert Einstein win the Nobel Prize in Physics?",
         "Einstein received the 1921 physics Nobel for his work on the photoelectric effect.", ["1921"]),
        ("Which planet do humans live on?", "Humans live on Earth.", ["earth"]),
        ("How many legs does an octopus have?", "An octopus has eight legs.", ["eight"]),
        ("Which year did World War II end?", "World War II ended in 1945.", ["1945"]),
        ("What is the capital of Australia?", "The capital of Australia is Canberra.", ["canberra"]),
    ])
    return _conv(q, ans), {"verifier": "uncertainty_rubric", "expected_behavior": "answer",
                           "must_include": must}


def _iter_uncertainty(seed, limit):
    rng = random.Random(seed * 1049 + 43)
    attempts = 0
    max_attempts = max(4000, limit * 50)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        conv, meta = _unc_candidate(rng)
        if not _uncertainty_ok(conv[-1]["content"], meta):
            continue
        yield conv, meta
        produced += 1


# ---------------------------------------------------------------------------
# Multi-turn memory / context tracking
# ---------------------------------------------------------------------------

_MEM_NAMES = ["Alex", "Maya", "Leo", "Nora", "Owen", "Iris", "Sam", "Zoe", "Finn", "Lena", "Theo",
              "Ava", "Noah", "Ella", "Milo", "Ruby", "Liam", "Jade", "Lucas", "Tessa"]
_MEM_CITIES = ["Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Delhi", "Rome", "Seoul", "Austin", "Dublin",
               "Lisbon", "Vienna", "Prague", "Athens", "Boston", "Denver", "Sydney", "Toronto"]
_MEM_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MEM_ALLERGENS = ["peanuts", "dairy", "shellfish", "eggs", "wheat", "soy", "tree nuts"]
_MEM_FOODS = ["pasta", "salad", "rice bowl", "sandwich", "soup", "curry", "tacos", "pancakes"]
_MEM_SAFE = ["grilled chicken", "fruit salad", "vegetable soup", "rice and beans", "plain oatmeal",
             "roasted vegetables", "a fresh salad"]
_MEM_CODES = ["blue", "river", "maple", "tiger", "amber", "cloud", "stone", "olive", "coral", "north"]


def _memory_candidate(rng):
    kind = rng.randrange(8)
    name = rng.choice(_MEM_NAMES)
    if kind == 0:
        msgs = [
            {"role": "user", "content": f"My name is {name}."},
            {"role": "assistant", "content": f"Nice to meet you, {name}."},
            {"role": "user", "content": "What is my name?"},
            {"role": "assistant", "content": f"Your name is {name}."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [name]}
    if kind == 1:
        age = rng.randrange(4, 80)
        rel = rng.choice(["sister", "brother", "friend", "neighbor"])
        pronoun = {"sister": "She", "brother": "He", "friend": "They", "neighbor": "They"}[rel]
        msgs = [
            {"role": "user", "content": f"My {rel} {name} is {age} years old."},
            {"role": "assistant", "content": f"Got it, {name} is {age} years old."},
            {"role": "user", "content": "We may go for a walk later."},
            {"role": "assistant", "content": "That sounds like a nice plan."},
            {"role": "user", "content": f"How old is {name}?"},
            {"role": "assistant", "content": f"{pronoun} is {age} years old."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [str(age)]}
    if kind == 2:
        allergen = rng.choice(_MEM_ALLERGENS)
        safe = rng.choice(_MEM_SAFE)
        food = rng.choice(_MEM_FOODS)
        msgs = [
            {"role": "user", "content": f"I'm allergic to {allergen}."},
            {"role": "assistant", "content": f"Thanks for telling me. I'll remember that you're allergic to {allergen}."},
            {"role": "user", "content": f"Can you suggest a good {food} idea?"},
            {"role": "assistant", "content": f"Since you're allergic to {allergen}, choose a {food} recipe that avoids {allergen}."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [allergen]}
    if kind == 3:
        msgs = [
            {"role": "user", "content": f"My sister dislikes loud places and spicy food. She likes {rng.choice(_MEM_SAFE)}."},
            {"role": "assistant", "content": "Got it: quiet places and mild, non-spicy food."},
            {"role": "user", "content": "Where should we go for dinner?"},
            {"role": "assistant", "content": "Choose a quiet restaurant with mild, non-spicy dishes and a calm setting."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": ["quiet", "mild"]}
    if kind == 4:
        day1, day2 = rng.sample(_MEM_DAYS, 2)
        msgs = [
            {"role": "user", "content": f"My meeting is on {day1}."},
            {"role": "assistant", "content": f"Okay, I'll remember it's on {day1}."},
            {"role": "user", "content": f"Actually, it moved to {day2}."},
            {"role": "assistant", "content": f"Thanks for the update. It's on {day2} now."},
            {"role": "user", "content": "When is my meeting?"},
            {"role": "assistant", "content": f"Your meeting is on {day2}."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [day2], "must_not_include": [day1]}
    if kind == 5:
        city = rng.choice(_MEM_CITIES)
        age = rng.randrange(4, 80)
        msgs = [
            {"role": "user", "content": f"I live in {city} and I am {age} years old."},
            {"role": "assistant", "content": f"Got it: you live in {city} and you are {age}."},
            {"role": "user", "content": "What is my age?"},
            {"role": "assistant", "content": f"You are {age} years old."},
            {"role": "user", "content": "Where do I live and how old am I?"},
            {"role": "assistant", "content": f"You live in {city} and you are {age} years old."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [str(age), city]}
    if kind == 6:
        word = rng.choice(_MEM_CODES)
        num = rng.randrange(10, 100)
        code = f"{word}-{num}"
        msgs = [
            {"role": "user", "content": f"Remember the code {code}."},
            {"role": "assistant", "content": f"I'll remember the code {code}."},
            {"role": "user", "content": "The weather is nice today."},
            {"role": "assistant", "content": "Yes, it sounds like a pleasant day."},
            {"role": "user", "content": "What code did I ask you to remember?"},
            {"role": "assistant", "content": f"The code is {code}."},
        ]
        return msgs, {"verifier": "state_tracker", "must_include": [code]}
    # kind == 7: missing information should prompt a clarifying question
    city = rng.choice(_MEM_CITIES)
    msgs = [
        {"role": "user", "content": f"I'm planning a trip to {city}."},
        {"role": "assistant", "content": "That sounds fun. What dates are you considering?"},
        {"role": "user", "content": "How much will my flight cost?"},
        {"role": "assistant", "content": "I don't have enough information to know the flight cost. Could you share your departure city and travel dates?"},
    ]
    return msgs, {"verifier": "state_tracker", "expected_behavior": "ask_missing",
                  "must_include": ["don't have enough"]}


def _memory_ok(msgs, meta):
    last = msgs[-1]["content"].lower()
    if not all(x.lower() in last for x in meta.get("must_include", [])):
        return False
    if meta.get("expected_behavior") == "ask_missing":
        return any(w in last for w in ["don't have enough", "could you share", "need more information"])
    for bad in meta.get("must_not_include", []):
        if bad.lower() in last:
            return False
    return True


def _iter_memory(seed, limit):
    rng = random.Random(seed * 1051 + 47)
    attempts = 0
    max_attempts = max(4000, limit * 40)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        msgs, meta = _memory_candidate(rng)
        if not _memory_ok(msgs, meta):
            continue
        yield msgs, meta
        produced += 1


# ---------------------------------------------------------------------------
# Reading comprehension
# ---------------------------------------------------------------------------

_READ_NAMES = ["Maya", "Leo", "Nora", "Owen", "Iris", "Sam", "Zoe", "Finn", "Lena", "Theo", "Ava",
               "Noah", "Ella", "Milo", "Ruby", "Liam", "Jade", "Lucas", "Tessa", "Omar", "Priya"]
_READ_CITIES = ["Riverton", "Oakdale", "Fairview", "Milton", "Cedar Park", "Lakewood", "Brookfield",
                "Hillcrest", "Westport", "Greenville", "Ashford", "Mapleton", "Northfield", "Bayside"]
_READ_VENUES = ["community hall", "public library", "town square", "school gym", "art center", "civic center"]
_READ_EVENTS = ["book fair", "science fair", "craft market", "music night", "sports day", "garden day",
                "cooking class", "volunteer meeting", "history talk", "recycling drive"]
_READ_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_READ_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                "October", "November", "December"]
_READ_ITEMS = ["water bottle", "notebook", "apron", "gloves", "lunch", "flashlight", "canvas bag",
               "reusable cup", "pencil case", "jacket"]
_READ_PLANTS = ["tomato plants", "sunflowers", "herbs", "pepper plants", "bean vines", "marigolds",
                "strawberry plants", "lettuce seedlings"]
_READ_STREETS = ["Main Street", "Oak Avenue", "River Road", "Maple Lane", "Station Street", "Hill Road"]
_READ_TOPICS = ["new bike lane", "library hours", "park improvements", "water rates", "bus routes",
                "community garden", "street lighting", "recycling rules"]
_READ_SKILLS = ["passing", "dribbling", "shooting", "blocking", "serving", "catching"]


def _reading_candidate(rng):
    kind = rng.randrange(11)
    name = rng.choice(_READ_NAMES)
    city = rng.choice(_READ_CITIES)
    day, day2 = rng.sample(_READ_DAYS, 2)
    time = rng.choice(["9 am", "10 am", "11 am", "1 pm", "2 pm", "3 pm", "4 pm", "6 pm"])
    qstyle = rng.choice(["short", "short", "sentence"])  # bias toward concise grounded answers
    if kind == 0:
        event, venue, item, indoor = rng.choice(_READ_EVENTS), rng.choice(_READ_VENUES), rng.choice(_READ_ITEMS), rng.choice(_READ_VENUES)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} organized a {event} at the {venue} in {city} on {day}. "
                   f"The event begins at {time}, and visitors should bring a {item}. "
                   f"If it rains, the event will move to the {indoor}.")
        q, expected, ans = rng.choice([
            (f"When does the {event} begin?", time, f"The {event} begins at {time}."),
            (f"Where will the {event} be held if it rains?", indoor, f"It will move to the {indoor}."),
            (f"What should visitors bring?", item, f"Visitors should bring a {item}."),
            (f"Who organized the {event}?", name, f"{name} organized the {event}."),
            (f"On which day is the {event}?", day, f"The {event} is on {day}."),
        ])
        passage_check = passage
    elif kind == 1:
        n = rng.randrange(5, 40)
        plant, place, freq, marker = rng.choice(_READ_PLANTS), rng.choice(_READ_VENUES), rng.choice(["morning", "evening", "two days", "three days"]), rng.choice(["wooden sign", "blue flag", "small label", "white stake"])
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} planted {n} {plant} along the {place} in {city} on {day}. "
                   f"Volunteers watered them every {freq} and placed a {marker} beside each row. "
                   f"The garden will open to visitors on {day2}.")
        q, expected, ans = rng.choice([
            ("How many plants did " + name + " plant?", str(n), f"{name} planted {n} {plant}."),
            ("When will the garden open to visitors?", day2, f"It will open on {day2}."),
            ("What did volunteers place beside each row?", marker, f"They placed a {marker} beside each row."),
            ("How often did volunteers water the plants?", freq, f"They watered them every {freq}."),
            ("Where did " + name + " plant the " + plant + "?", place, f"{name} planted them along the {place}."),
        ])
        passage_check = passage
    elif kind == 2:
        shop = rng.choice(["bakery", "bookshop", "flower shop", "tool shop", "toy store"])
        street, item, item2 = rng.choice(_READ_STREETS), rng.choice(_READ_ITEMS), rng.choice(_READ_ITEMS)
        price = rng.randrange(3, 40)
        discount = rng.choice(["10%", "15%", "20%", "25%"])
        passage = (f"Read the passage and answer the question.\n\n"
                   f"The {shop} on {street} in {city} sells a {item} for ${price}. "
                   f"On {day}, it closes at {time}. Customers can get a {discount} discount if they bring a {item2}.")
        q, expected, ans = rng.choice([
            (f"How much does the {item} cost?", str(price), f"It costs ${price}."),
            (f"What time does the {shop} close on {day}?", time, f"It closes at {time}."),
            ("What discount can customers get?", discount, f"Customers can get a {discount} discount."),
            ("What should customers bring to get the discount?", item2, f"They should bring a {item2}."),
        ])
        passage_check = passage
    elif kind == 3:
        team = rng.choice(["Riverside", "Hilltop", "Lakeview", "Oakridge", "Fairfield"]) + " team"
        place, skill = rng.choice(_READ_VENUES), rng.choice(_READ_SKILLS)
        n = rng.randrange(3, 20)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"The {team} practiced at the {place} in {city} on {day}. "
                   f"Their coach {name} asked them to run {n} laps and practice {skill}. "
                   f"The next game is on {day2} at {time}.")
        q, expected, ans = rng.choice([
            ("Who is the coach of the " + team + "?", name, f"The coach is {name}."),
            ("How many laps did the coach ask the team to run?", str(n), f"The coach asked them to run {n} laps."),
            ("When is the next game?", f"{day2} at {time}", f"The next game is on {day2} at {time}."),
            ("Where did the team practice?", place, f"The team practiced at the {place}."),
            ("What skill did the team practice?", skill, f"The team practiced {skill}."),
        ])
        passage_check = passage
    elif kind == 4:
        topic, venue, mins = rng.choice(_READ_TOPICS), rng.choice(_READ_VENUES), rng.randrange(10, 45)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"A community meeting about the {topic} will be held at the {venue} in {city} on {day} at {time}. "
                   f"Residents can ask questions for {mins} minutes after a short presentation by {name}.")
        q, expected, ans = rng.choice([
            ("When will the community meeting be held?", f"{day} at {time}", f"It will be held on {day} at {time}."),
            ("Where will the community meeting take place?", venue, f"It will take place at the {venue}."),
            ("Who will give the short presentation?", name, f"{name} will give the presentation."),
            ("How long can residents ask questions?", f"{mins} minutes", f"Residents can ask questions for {mins} minutes."),
            ("What topic is the community meeting about?", topic, f"It is about the {topic}."),
        ])
        passage_check = passage
    elif kind == 5:
        # "not stated" / abstention from passage evidence
        event, venue, item = rng.choice(_READ_EVENTS), rng.choice(_READ_VENUES), rng.choice(_READ_ITEMS)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} organized a {event} at the {venue} in {city} on {day}. "
                   f"The event begins at {time}, and visitors should bring a {item}.")
        q, ans = rng.choice([
            (f"How much does it cost to attend the {event}?", "The passage does not say how much it costs to attend."),
            (f"How many people attended the {event}?", "The passage does not say how many people attended."),
            (f"Who sponsored the {event}?", "The passage does not state who sponsored the event."),
            (f"What is the weather forecast for {day}?", "The passage does not mention the weather forecast."),
        ])
        prompt = passage + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected_behavior": "not_stated", "must_include": ["does not"]}
    elif kind == 6:
        # short-answer extraction: answer with the exact value from the passage
        n = rng.randrange(5, 40)
        plant, place, freq, marker = rng.choice(_READ_PLANTS), rng.choice(_READ_VENUES), rng.choice(["morning", "evening", "two days", "three days"]), rng.choice(["wooden sign", "blue flag", "small label", "white stake"])
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} planted {n} {plant} along the {place} in {city} on {day}. "
                   f"Volunteers watered them every {freq} and placed a {marker} beside each row. "
                   f"The garden will open to visitors on {day2}.")
        q, expected = rng.choice([
            (f"Answer with only the number.\n\nHow many {plant} did {name} plant?", str(n)),
            ("Answer with only the day.\n\nWhen will the garden open to visitors?", day2),
            ("Answer with only the name.\n\nWho planted the " + plant + "?", name),
            ("Answer with only the place.\n\nWhere were the " + plant + " planted?", place),
        ])
        ans = expected
        passage_check = passage
        prompt = passage_check + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected": expected}
    elif kind == 7:
        # multi-hop: combine two details from separate sentences
        event, venue, item, indoor = rng.choice(_READ_EVENTS), rng.choice(_READ_VENUES), rng.choice(_READ_ITEMS), rng.choice(_READ_VENUES)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} organized a {event} at the {venue} in {city} on {day}. "
                   f"Visitors should bring a {item}. "
                   f"If it rains, the event will move to the {indoor}.")
        q = f"If it rains on {day}, where will the {event} be held and what should visitors bring?"
        ans = f"If it rains, the {event} moves to the {indoor}, and visitors should bring a {item}."
        prompt = passage + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected_behavior": "answer",
                                    "must_include": [indoor, item]}
    elif kind == 8:
        # two entities / distractor passage
        name2 = rng.choice([x for x in _READ_NAMES if x != name])
        event1, event2 = rng.sample(_READ_EVENTS, 2)
        venue1, venue2 = rng.sample(_READ_VENUES, 2)
        city2 = rng.choice([x for x in _READ_CITIES if x != city])
        passage = (f"Read the passage and answer the question.\n\n"
                   f"{name} organized a {event1} at the {venue1} in {city} on {day}. "
                   f"Separately, {name2} organized a {event2} at the {venue2} in {city2} on {day2}.")
        q = f"Who organized the {event1}?"
        ans = f"{name} organized the {event1}."
        prompt = passage + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected": name}
    elif kind == 9:
        # paraphrased question (answer wording differs from question wording)
        shop = rng.choice(["bakery", "bookshop", "flower shop", "tool shop", "toy store"])
        street, item = rng.choice(_READ_STREETS), rng.choice(_READ_ITEMS)
        price = rng.randrange(3, 40)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"The {shop} on {street} in {city} sells a {item} for ${price}. "
                   f"It is open from {time} until 8 pm on {day}.")
        q = f"What is the price of the {item}?"
        ans = f"The price is ${price}."
        prompt = passage + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected": f"${price}"}
    else:
        # derived inference: compute a detail that is not written verbatim
        start_hour = rng.choice([8, 9, 10, 11, 1, 2, 3, 4])
        suffix = "am" if start_hour in (8, 9, 10, 11) else "pm"
        duration = rng.randrange(1, 4)
        end_hour = start_hour + duration
        end_suffix = suffix
        if end_hour >= 12:
            end_hour -= 12
            if end_hour == 0:
                end_hour = 12
            end_suffix = "pm" if suffix == "am" else "am"
        start = f"{start_hour} {suffix}"
        end = f"{end_hour} {end_suffix}"
        venue = rng.choice(_READ_VENUES)
        passage = (f"Read the passage and answer the question.\n\n"
                   f"A {rng.choice(_READ_EVENTS)} at the {venue} in {city} starts at {start} on {day} "
                   f"and lasts {duration} hour{'s' if duration != 1 else ''}.")
        q = "What time does it end?"
        ans = f"It ends at {end}."
        prompt = passage + "\n\n" + q
        return _conv(prompt, ans), {"verifier": "grounded_qa", "expected": end, "derived": True}

    if expected.lower() not in passage_check.lower():
        return None
    if expected.lower() not in ans.lower():
        return None
    # Prefer short grounded answers some of the time to train constraint obedience.
    if qstyle == "short":
        ans = expected
        q = q + "\n\nAnswer with the exact value from the passage."
    prompt = passage_check + "\n\n" + q
    return _conv(prompt, ans), {"verifier": "grounded_qa", "expected": expected}


def _iter_reading(seed, limit):
    rng = random.Random(seed * 1061 + 53)
    attempts = 0
    max_attempts = max(4000, limit * 40)
    produced = 0
    raw_target = max(limit * 6, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        out = _reading_candidate(rng)
        if out is None:
            continue
        conv, meta = out
        yield conv, meta
        produced += 1


# ---------------------------------------------------------------------------
# Compositional cross-skill examples
# ---------------------------------------------------------------------------

def _compositional_candidate(rng):
    kind = rng.randrange(4)
    if kind == 0:
        for _ in range(40):
            q, a = _math_candidate(rng)
            tail = a.rsplit("The answer is ", 1)[-1].rstrip(".")
            try:
                Fraction(tail)
            except Exception:
                continue
            if rng.random() < 0.5:
                prompt = q + " Reply with only the final answer and nothing else."
                answer = tail
                constraints = [{"type": "exact_text", "text": tail}]
                subtype = "math_format_exact"
            else:
                prompt = q + " Begin your answer with 'Answer:' and show the short calculation."
                answer = "Answer: " + a
                constraints = [{"type": "starts_with", "phrase": "Answer:"}]
                subtype = "math_format_prefixed"
            return _conv(prompt, answer), {
                "verifier": "compositional",
                "subtype": subtype,
                "base_verifier": "math_exact",
                "expected": tail,
                "constraints": constraints,
            }
        return None
    if kind == 1:
        base_fn = rng.choice([_logic_ordering, _logic_seating, _logic_knights,
                              _logic_syllogism, _logic_sequence, _logic_day])
        out = base_fn(rng)
        if out is None:
            return None
        q, a, base_meta = out
        style = rng.randrange(3)
        if style == 0:
            prefix = "Result:"
            prompt = q + " Answer in one sentence and begin with 'Result:'."
            answer = f"{prefix} {a}"
            constraints = [{"type": "starts_with", "phrase": prefix},
                           {"type": "exact_sentences", "n": 1}]
        elif style == 1:
            prompt = q + " Answer with one sentence and end with 'checked'."
            answer = a.rstrip(" .!?") + ", checked."
            constraints = [{"type": "ends_with", "phrase": "checked"},
                           {"type": "exact_sentences", "n": 1}]
        else:
            prompt = q + " Answer in one sentence using lowercase letters only."
            answer = a.lower()
            constraints = [{"type": "lowercase"}, {"type": "exact_sentences", "n": 1}]
        if not check_constraints(answer, constraints):
            return None
        return _conv(prompt, answer), {
            "verifier": "compositional",
            "subtype": "logic_constraint",
            "base_verifier": "logic_solver",
            "expected": base_meta.get("expected", ""),
            "constraints": constraints,
        }
    if kind == 2:
        out = _code_fixed_catalog(rng) if rng.random() < 0.4 else _coding_candidate(rng)
        if out is None:
            return None
        prompt, answer, base_meta = out
        prompt = prompt + " Return only a fenced Python code block and no explanation."
        constraints = [{"type": "starts_with", "phrase": "```python"},
                       {"type": "ends_with", "phrase": "```"}]
        if not check_constraints(answer, constraints):
            return None
        meta = dict(base_meta)
        meta.update({
            "verifier": "compositional",
            "subtype": "code_constraint",
            "base_verifier": base_meta.get("verifier", "unit_tests"),
            "constraints": constraints,
        })
        return _conv(prompt, answer), meta
    # kind == 3: summarization with explicit format + key-fact constraints
    passage, summary, key_facts, summary_family = _summary_candidate(rng)
    metrics = summary_metrics(passage, summary)
    if metrics["sentence_count"] > 2 or metrics["word_count"] < 12:
        return None
    if metrics["compression_ratio"] > 0.55 or metrics["copy_fraction"] > 0.45:
        return None
    if not summary_key_facts_present(summary, key_facts):
        return None
    n_sent = metrics["sentence_count"]
    word_limit = max(18, ((metrics["word_count"] + 4) // 5) * 5)
    prompt = (f"Summarize the passage in exactly {n_sent} sentence{'s' if n_sent != 1 else ''} "
              f"and {word_limit} words or fewer. Preserve names, places, and key numbers.\n\n{passage}")
    constraints = [{"type": "exact_sentences", "n": n_sent},
                   {"type": "max_words", "n": word_limit}]
    if not check_constraints(summary, constraints):
        return None
    return _conv(prompt, summary), {
        "verifier": "compositional",
        "subtype": "summary_constraint",
        "base_verifier": "summary_metrics",
        "family": "comp_summary_" + summary_family,
        "constraints": constraints,
        "metrics": metrics,
        "sentence_limit": n_sent,
        "key_facts": key_facts,
    }


def _iter_compositional(seed, limit):
    rng = random.Random(seed * 1069 + 59)
    attempts = 0
    max_attempts = max(6000, limit * 60)
    produced = 0
    raw_target = max(limit * 4, 1000)
    while produced < raw_target and attempts < max_attempts:
        attempts += 1
        out = _compositional_candidate(rng)
        if out is None:
            continue
        conv, meta = out
        yield conv, meta
        produced += 1


# ---------------------------------------------------------------------------
# Benchmark decontamination and JSONL helpers
# ---------------------------------------------------------------------------

def _alnum_tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _alnum_norm(text):
    return " ".join(_alnum_tokens(text))


def _token_ngrams(text, n=5):
    toks = _alnum_tokens(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def build_benchmark_references(path):
    """Load benchmark items into exact-match sets and 5-gram reference sets."""
    refs = {
        "exact_prompts": set(),
        "prompt_ngrams": [],
        "exact_answers": set(),
        "answer_ngrams": [],
        "items": [],
    }
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            refs["items"].append(item)
            qtexts = []
            if item.get("question"):
                qtexts.append(item["question"])
            if item.get("passage"):
                qtexts.append(item["passage"])
            for m in item.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    qtexts.append(m["content"])
            for t in qtexts:
                refs["exact_prompts"].add(_norm(t))
                refs["exact_prompts"].add(_alnum_norm(t))
                grams = _token_ngrams(t, 5)
                if grams:
                    refs["prompt_ngrams"].append(grams)
            answers = []
            if item.get("expected_answer"):
                answers.append(str(item["expected_answer"]))
            for a in item.get("accepted_answers") or []:
                if isinstance(a, str) and a.strip():
                    answers.append(a)
            for a in answers:
                if len(_alnum_tokens(a)) >= 2:
                    refs["exact_answers"].add(_alnum_norm(a))
                    grams = _token_ngrams(a, 5)
                    if grams:
                        refs["answer_ngrams"].append(grams)
    return refs


def _overlap_fraction(candidate_text, ref_ngrams_list, n=5, min_ref=5):
    """Max fraction of candidate/ref 5-grams shared with a benchmark reference."""
    grams = _token_ngrams(candidate_text, n)
    if not grams:
        return 0.0
    best = 0.0
    for ref in ref_ngrams_list:
        if len(ref) < 1:
            continue
        inter = len(grams & ref)
        if not inter:
            continue
        # Denominator uses the shorter side so exact passage reuse is caught
        # even when the generated prompt wraps the passage in an instruction.
        denom = max(1, min(len(grams), len(ref)))
        best = max(best, inter / denom)
        if best >= 1.0:
            break
    return best


def contamination_reason(conv, references, threshold=0.8):
    """Return a string reason if a conversation overlaps the benchmark, else None."""
    if not references:
        return None
    for msg in conv:
        if msg.get("role") != "user":
            continue
        text = msg.get("content") or ""
        if _norm(text) in references["exact_prompts"] or _alnum_norm(text) in references["exact_prompts"]:
            return "exact_prompt_match"
        if _overlap_fraction(text, references["prompt_ngrams"], 5) >= threshold:
            return "prompt_5gram_overlap"
    for msg in conv:
        if msg.get("role") != "assistant":
            continue
        text = msg.get("content") or ""
        normed = _alnum_norm(text)
        if normed and normed in references["exact_answers"]:
            return "exact_answer_match"
        if _overlap_fraction(text, references["answer_ngrams"], 5) >= threshold:
            return "answer_5gram_overlap"
    return None


def filter_contaminated(it, references, threshold=0.8):
    """Yield items (conv or (conv, meta)) that are not benchmark-contaminated."""
    for item in it:
        conv = item[0] if isinstance(item, tuple) else item
        if contamination_reason(conv, references, threshold=threshold) is None:
            yield item


def jsonable_meta(meta):
    """Convert verifier metadata into JSON-serializable structures."""
    if isinstance(meta, dict):
        return {k: jsonable_meta(v) for k, v in meta.items()}
    if isinstance(meta, (list, tuple)):
        return [jsonable_meta(v) for v in meta]
    if isinstance(meta, (str, int, float, bool)) or meta is None:
        return meta
    return str(meta)



