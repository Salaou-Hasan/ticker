"""Reproducible post-SFT evaluation and checkpoint diagnostics.

Usage:
    python run_post_sft_eval.py --models sft,pretrain --configs sampled_128,greedy_128,sampled_48

Checkpoints are read from eval_artifacts/kaggle_output (downloaded from the
completed Kaggle kernel, never modified). Outputs machine-readable results to
eval_artifacts/post_sft_eval_results.json.
"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import zlib
from collections import Counter, defaultdict

import torch

from conversations import ASSISTANT_TOKEN, END_CONVERSATION, END_TURN, USER_TOKEN, encode_conversation, format_conversation
from evaluation import build_prompt, repetition_ratio
from model import GPT
from tokenizer import ConversationalTokenizer, StreamingDecoder

END_TURN_ID = 50259
END_CONV_ID = 50260
SPECIAL_IDS = {50257, 50258, 50259, 50260}
PADDED_IDS = set(range(50261, 50304))
CKPT_PATHS = {
    "sft": "eval_artifacts/kaggle_output/best.pt",
    "pretrain": "eval_artifacts/kaggle_output/best_pretrain.pt",
}
CONFIGS = {
    "sampled_128": {
        "mode": "fp16",
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_new_tokens": 128,
        "stop_token_ids": {END_TURN_ID},
        "mask_padded_vocab": False,
        "seed_base": 1337,
    },
    "greedy_128": {
        "mode": "fp16",
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "repetition_penalty": 1.1,
        "max_new_tokens": 128,
        "stop_token_ids": {END_TURN_ID},
        "mask_padded_vocab": False,
        "seed_base": 1337,
    },
    "sampled_48": {
        "mode": "fp16",
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_new_tokens": 48,
        "stop_token_ids": {END_TURN_ID},
        "mask_padded_vocab": False,
        "seed_base": 1337,
    },
    "sampled_128_stop_both": {
        "mode": "fp16",
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_new_tokens": 128,
        "stop_token_ids": {END_TURN_ID, END_CONV_ID},
        "mask_padded_vocab": False,
        "seed_base": 1337,
    },
    "sampled_128_mask_pad": {
        "mode": "fp16",
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_new_tokens": 128,
        "stop_token_ids": {END_TURN_ID},
        "mask_padded_vocab": True,
        "seed_base": 1337,
    },
    "sampled_128_stop_both_mask_pad": {
        "mode": "fp16",
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_new_tokens": 128,
        "stop_token_ids": {END_TURN_ID, END_CONV_ID},
        "mask_padded_vocab": True,
        "seed_base": 1337,
    },
}
# Secondary numerical comparison: trainer-style fp32 weights + fp16 autocast.
TRAINER_EVAL_CONFIG = {
    "mode": "fp32_amp",
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
    "min_p": 0.05,
    "repetition_penalty": 1.1,
    "max_new_tokens": 128,
    "stop_token_ids": {END_TURN_ID},
    "seed_base": 1337,
}


def stable_seed(prompt_id, base):
    h = int.from_bytes(hashlib.blake2b(prompt_id.encode(), digest_size=4).digest(), "big")
    return (base + h) % (2**31 - 1)


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_safe(tok, ids):
    try:
        return tok.decode(ids)
    except Exception:
        parts = []
        for tid in ids:
            tid = int(tid)
            name = tok.token_name(tid)
            if name is not None:
                parts.append(name)
            else:
                try:
                    parts.append(tok.decode([tid]))
                except Exception:
                    parts.append(f"<|invalid_token_{tid}|>")
        return "".join(parts)


def alias_matches(text_lower, alias):
    a = alias.lower().strip()
    if not a:
        return False
    # Short aliases (ids, yes/no, hi) require token boundaries. Longer stems can
    # match prefixes (e.g. "evaporat" -> "evaporation").
    if len(a) <= 4:
        return re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", text_lower) is not None
    return a in text_lower


def words(text):
    return re.findall(r"[A-Za-z0-9']+", text)


def sentences(text):
    parts = [p.strip() for p in re.split(r"[.!?]+", text.strip()) if p.strip()]
    return parts


def ngrams_from(seq, n):
    return [tuple(seq[i:i + n]) for i in range(max(0, len(seq) - n + 1))]


def repetition_stats(text):
    ws = [w.lower() for w in words(text)]
    n = len(ws)
    def distinct(nn):
        grams = ngrams_from(ws, nn)
        return len(set(grams)) / len(grams) if grams else 1.0
    d1, d2, d3 = distinct(1), distinct(2), distinct(3)
    b = text.encode("utf-8")
    zratio = len(zlib.compress(b, 6)) / max(1, len(b)) if b else 0.0
    return {
        "legacy_repetition_ratio": round(repetition_ratio(text), 4),
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "repeat_2_fraction": round(1.0 - d2, 4),
        "repeat_3_fraction": round(1.0 - d3, 4),
        "zlib_compression_ratio": round(zratio, 4),
    }


def check_constraint(c, text, words_list, lines, sentence_list, tok):
    t = c["type"]
    tl = text.strip().lower()
    if t == "regex":
        return re.search(c["pattern"], text) is not None
    if t == "nonempty_lines_between":
        return c["min"] <= len(lines) <= c["max"]
    if t == "word_count_between":
        return c["min"] <= len(words_list) <= c["max"]
    if t == "sentence_count_between":
        return c["min"] <= len(sentence_list) <= c["max"]
    if t == "numbered_items_between":
        nums = []
        for m in re.finditer(r"(?<![\d.])([1-9]\d*)[\.\)]\s+\S", text):
            nums.append(m.group(1))
        unique_nums = set(nums)
        return c["min"] <= len(unique_nums) <= c["max"]
    if t == "all_caps":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and text.upper() == text
    if t == "all_lower":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and text.lower() == text
    if t == "contains_any":
        return any(v.lower() in tl for v in c["values"])
    if t == "starts_with":
        v = c["value"].lower()
        if v.isalpha():
            return re.match(r"^\s*" + re.escape(v) + r"\b", tl) is not None
        return tl.startswith(v)
    if t == "ends_with":
        return text.rstrip().lower().endswith(c["value"].lower())
    if t == "json_valid":
        try:
            obj = json.loads(text.strip())
            return isinstance(obj, dict)
        except Exception:
            return False
    if t == "json_fields":
        try:
            obj = json.loads(text.strip())
            if not isinstance(obj, dict):
                return False
            return all(obj.get(k) == v for k, v in c["fields"].items())
        except Exception:
            return False
    if t == "normalized_equal":
        def norm(s):
            return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
        return norm(text) == norm(c["value"])
    if t == "distinct_any_min":
        hits = set()
        for v in c["values"]:
            if alias_matches(tl, v):
                hits.add(v)
        return len(hits) >= c["min"]
    raise ValueError(f"Unknown constraint type: {t}")


def score_response(prompt, text, gen_info):
    p = prompt
    tl = text.lower().strip()
    ws = words(text)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    sents = sentences(text)
    # Relevance via expected concept groups.
    groups = p.get("concepts", [])
    hits = []
    for group in groups:
        hits.append(any(alias_matches(tl, a) for a in group))
    relevance = (sum(hits) / len(hits)) if hits else 0.0
    # Constraints / instruction adherence.
    constraints = p.get("constraints", [])
    c_details = []
    for c in constraints:
        try:
            ok = bool(check_constraint(c, text, ws, lines, sents, None))
        except Exception:
            ok = False
        c_details.append({"type": c["type"], "passed": ok})
    adherence = (sum(d["passed"] for d in c_details) / len(c_details)) if c_details else None
    # Repetition.
    reps = repetition_stats(text)
    # Coherence proxy: transparent 5-component heuristic.
    non_empty = len(ws) >= 1
    lexical_diversity_ok = reps["distinct_2"] >= 0.5
    no_looping = reps["repeat_3_fraction"] <= 0.2
    clean_surface = (not gen_info["special_tokens_emitted"]) and (not gen_info["invalid_ids"]) and ("<|" not in text)
    if text:
        last = text.rstrip()[-1]
        complete_ending = bool(gen_info["termination_reason"] == "end_turn" or last in ".?!\"')]}:;" or len(ws) <= 2)
    else:
        complete_ending = False
    coherence_components = {
        "non_empty": non_empty,
        "lexical_diversity_ok": lexical_diversity_ok,
        "no_looping": no_looping,
        "clean_surface": clean_surface,
        "complete_ending": complete_ending,
    }
    coherence = sum(1 for v in coherence_components.values() if v) / len(coherence_components)
    return {
        "relevance": round(relevance, 4),
        "concept_hits": hits,
        "constraint_details": c_details,
        "adherence": round(adherence, 4) if adherence is not None else None,
        "coherence": round(coherence, 4),
        "coherence_components": coherence_components,
        "repetition": reps,
        "word_count": len(ws),
        "char_count": len(text),
        "sentence_count": len(sents),
        "line_count": len(lines),
    }


def load_model(path, mode):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("_orig_mod."): v for k, v in ck["model_state"].items()}
    model = GPT(**ck["config"])
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    if mode == "fp16" and device == "cuda":
        model = model.to(torch.float16)
    elif mode == "fp32_amp":
        model = model.to(torch.float32)
        if device == "cuda":
            model.residual_dtype = torch.float16
    else:
        model = model.to(torch.float32)
    return model, ck, device


@torch.no_grad()
def generate_one(model, tok, messages, cfg, prompt_id, device, max_seq):
    prompt_text = build_prompt(messages)
    prompt_ids = tok.encode(prompt_text)
    truncated = False
    ids = list(prompt_ids)
    if len(ids) > max_seq:
        ids = ids[-max_seq:]
        truncated = True
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    available = max_seq - len(ids)
    steps = min(int(cfg["max_new_tokens"]), available)
    seed = stable_seed(prompt_id, cfg["seed_base"])
    seed_all(seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda" and cfg["mode"] == "fp32_amp"))
    out_ids = []
    t0 = time.time()
    stop_ids = set(int(x) for x in cfg["stop_token_ids"])
    mask_padded = bool(cfg.get("mask_padded_vocab", False))
    temperature = float(cfg["temperature"])
    top_k = int(cfg["top_k"])
    top_p = float(cfg["top_p"])
    min_p = float(cfg["min_p"])
    repetition_penalty = float(cfg["repetition_penalty"])

    if steps > 0:
        with amp_ctx:
            # Local loop mirrors model.generate_stream but supports padded-vocab masking.
            cur = idx
            for _ in range(steps):
                cur_cond = cur if cur.size(1) <= model.max_seq else cur[:, -model.max_seq:]
                logits, _, _ = model(cur_cond)
                next_logits = logits[:, -1, :].float()
                if mask_padded:
                    next_logits[:, 50261:] = float("-inf")
                if repetition_penalty != 1.0:
                    seen = set(cur[0].tolist())
                    for token_id in seen:
                        if next_logits[0, token_id] > 0:
                            next_logits[0, token_id] /= repetition_penalty
                        else:
                            next_logits[0, token_id] *= repetition_penalty
                if temperature <= 0:
                    next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if min_p > 0.0:
                        probs = torch.softmax(next_logits, dim=-1)
                        top_prob, _ = probs.max(dim=-1, keepdim=True)
                        next_logits = next_logits.masked_fill(probs < (min_p * top_prob), float("-inf"))
                    if top_k > 0:
                        values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                        next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                        cum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cum > top_p
                        remove[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        next_logits = torch.full_like(next_logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                    probs = torch.softmax(next_logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                tok_id = int(next_tok.item())
                out_ids.append(tok_id)
                cur = torch.cat((cur, next_tok), dim=1)
                if tok_id in stop_ids:
                    break

    stopped_on = None
    if out_ids and out_ids[-1] in stop_ids:
        stopped_on = out_ids[-1]
    if steps <= 0:
        reason = "prompt_full"
    elif stopped_on == END_TURN_ID:
        reason = "end_turn"
    elif stopped_on == END_CONV_ID:
        reason = "end_conversation"
    elif stopped_on is not None:
        reason = f"stop_token_{stopped_on}"
    elif available < int(cfg["max_new_tokens"]):
        reason = "context_limit"
    else:
        reason = "max_new_tokens"
    raw_text = decode_safe(tok, out_ids)
    # strip known terminal tokens from display text only
    clean_ids = list(out_ids)
    if clean_ids and clean_ids[-1] in stop_ids:
        clean_ids = clean_ids[:-1]
    clean_text = decode_safe(tok, clean_ids).strip() if clean_ids else ""
    special_emitted = any(t in SPECIAL_IDS for t in out_ids)
    invalid_ids = [t for t in out_ids if t in PADDED_IDS or t >= 50261]
    info = {
        "prompt_tokens": len(prompt_ids),
        "prompt_truncated": truncated,
        "prompt_available_steps": available,
        "generated_tokens": len(out_ids),
        "termination_reason": reason,
        "clean_end_turn": reason == "end_turn",
        "hit_max_new_tokens": reason == "max_new_tokens",
        "context_limit": reason == "context_limit",
        "end_conversation_token_emitted": END_CONV_ID in out_ids,
        "special_ids_emitted": sorted(set(t for t in out_ids if t in SPECIAL_IDS)),
        "special_tokens_emitted": special_emitted,
        "invalid_ids": sorted(set(invalid_ids)),
        "invalid_token_count": len(invalid_ids),
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 4),
        "_ids": out_ids,
        "_full_ids": ids + out_ids,
    }
    return clean_text, raw_text, info, prompt_text


def aggregate(rows):
    n = len(rows)
    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None
    def rate(pred):
        return round(sum(1 for r in rows if pred(r)) / n, 4) if n else 0.0
    constrained = [r for r in rows if r["adherence"] is not None]
    return {
        "n": n,
        "mean_relevance": mean("relevance"),
        "relevance_ge_0.5": rate(lambda r: r["relevance"] >= 0.5),
        "relevance_full": rate(lambda r: r["relevance"] >= 0.999),
        "relevance_zero": rate(lambda r: r["relevance"] == 0.0),
        "mean_coherence_proxy": mean("coherence"),
        "coherence_ge_0.6": rate(lambda r: r["coherence"] >= 0.6),
        "mean_legacy_repetition_ratio": round(statistics.mean(r["repetition"]["legacy_repetition_ratio"] for r in rows), 4),
        "mean_distinct_2": round(statistics.mean(r["repetition"]["distinct_2"] for r in rows), 4),
        "mean_distinct_3": round(statistics.mean(r["repetition"]["distinct_3"] for r in rows), 4),
        "mean_repeat_3_fraction": round(statistics.mean(r["repetition"]["repeat_3_fraction"] for r in rows), 4),
        "mean_zlib_ratio": round(statistics.mean(r["repetition"]["zlib_compression_ratio"] for r in rows), 4),
        "looping_rate": rate(lambda r: r["repetition"]["repeat_3_fraction"] > 0.2),
        "constrained_prompts": len(constrained),
        "mean_adherence_constrained": round(statistics.mean(r["adherence"] for r in constrained), 4) if constrained else None,
        "all_constraints_passed": round(sum(1 for r in constrained if r["adherence"] >= 0.999) / len(constrained), 4) if constrained else None,
        "clean_end_turn": rate(lambda r: r["clean_end_turn"]),
        "hit_max_new_tokens": rate(lambda r: r["hit_max_new_tokens"]),
        "context_limit": rate(lambda r: r["context_limit"]),
        "special_token_leakage": rate(lambda r: bool(r["special_tokens_emitted"])),
        "end_conversation_leakage": rate(lambda r: bool(r["end_conversation_token_emitted"])),
        "invalid_token_responses": rate(lambda r: bool(r["invalid_ids"])),
        "empty_response": rate(lambda r: r["word_count"] == 0),
        "mean_words": round(statistics.mean(r["word_count"] for r in rows), 2),
        "mean_generated_tokens": round(statistics.mean(r["generated_tokens"] for r in rows), 2),
    }


def diagnose_checkpoint_files():
    import pathlib
    out = {}
    candidates = {
        "kaggle_best_sft": CKPT_PATHS["sft"],
        "kaggle_best_pretrain": CKPT_PATHS["pretrain"],
        "local_models_best": "models/best.pt",
        "local_models_best_pretrain": "models/best_pretrain.pt",
    }
    for name, path in candidates.items():
        fp = pathlib.Path(path)
        entry = {"path": path, "exists": fp.exists(), "size_bytes": fp.stat().st_size if fp.exists() else None}
        if fp.exists() and fp.stat().st_size > 0:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            entry["metadata"] = {k: v for k, v in ck.items() if k not in ("model_state", "optimizer_state", "history")}
            entry["n_state_keys"] = len(ck.get("model_state", {}))
            entry["has_optimizer_state"] = "optimizer_state" in ck
            entry["has_history"] = "history" in ck and len(ck.get("history", [])) > 0
            entry["orig_mod_prefix_keys"] = sum(1 for k in ck.get("model_state", {}) if k.startswith("_orig_mod."))
            ms = ck.get("model_state", {})
            emb = ms.get("tok_emb.weight")
            head = ms.get("lm_head.weight")
            if emb is not None and head is not None:
                entry["tied_embedding_values_equal"] = bool(torch.equal(emb, head))
                entry["tied_embedding_same_storage"] = bool(emb.data_ptr() == head.data_ptr())
            h = hashlib.sha256()
            with open(fp, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            entry["checkpoint_sha256"] = h.hexdigest()[:16]
        out[name] = entry
    # Weight delta between SFT and pre-SFT.
    a = torch.load(CKPT_PATHS["sft"], map_location="cpu", weights_only=False)["model_state"]
    b = torch.load(CKPT_PATHS["pretrain"], map_location="cpu", weights_only=False)["model_state"]
    sq_a = sq_b = sq_d = 0.0
    max_d = 0.0
    changed = 0
    for k in a:
        if k not in b:
            continue
        x = a[k].float()
        y = b[k].float()
        d = (x - y)
        sq_a += float((x * x).sum())
        sq_b += float((y * y).sum())
        sq_d += float((d * d).sum())
        max_d = max(max_d, float(d.abs().max()))
        if not torch.equal(a[k], b[k]):
            changed += 1
    out["sft_vs_pretrain_delta"] = {
        "l2_distance": round(math.sqrt(sq_d), 4),
        "relative_l2_distance": round(math.sqrt(sq_d / max(1e-12, sq_b)), 4),
        "max_abs_diff": round(max_d, 6),
        "changed_tensors": changed,
        "total_tensors": len(a),
    }
    return out


def diagnose_tokenizer_and_template(tok, eval_data):
    sample_texts = ["Hello!", "What is the capital of France?", "2 + 2 = 4", "Café naïve 日本語 😀"]
    roundtrip = []
    for s in sample_texts:
        ids = tok.encode(s)
        dec = tok.decode(ids)
        roundtrip.append({"text": s, "ids": ids, "decoded": dec, "ok": dec == s})
    invalid_decode = {}
    for tid in [50260, 50261, 50303, 50304]:
        try:
            invalid_decode[str(tid)] = {"decoded": tok.decode([tid]), "ok": True}
        except Exception as e:
            invalid_decode[str(tid)] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # Template / mask consistency over every eval prompt.
    template_mismatches = []
    mask_errors = []
    marker_supervised_count = 0
    end_turn_supervised_count = 0
    end_conv_supervised_count = 0
    user_tokens_masked = 0
    total_assistant_markers = 0
    total_assistant_turns = 0
    total_end_turns = 0
    example = None
    for p in eval_data["prompts"]:
        msgs = p["messages"]
        full = msgs + [{"role": "assistant", "content": "A short test answer."}]
        prompt_text = build_prompt(msgs)
        prompt_ids = tok.encode(prompt_text)
        enc = encode_conversation(full, tok, "assistant_only")
        ids = enc["input_ids"]
        if ids[:len(prompt_ids)] != prompt_ids:
            template_mismatches.append({"id": p["id"], "issue": "prefix_mismatch"})
        if tok.decode(ids) != format_conversation(full):
            template_mismatches.append({"id": p["id"], "issue": "decode_vs_format"})
        if any(bool(m) for m in enc["loss_mask"][:len(prompt_ids)]):
            mask_errors.append({"id": p["id"], "issue": "prompt_prefix_masked"})
        # Inspect every target after prefix: assistant content + end_turn + end_conversation.
        for idx, (tid, role, m) in enumerate(zip(ids, enc["roles"], enc["loss_mask"])):
            if role == "user" and m:
                user_tokens_masked += 1
        if p["id"] == "m01":
            example = {
                "messages": full,
                "tokens": [
                    {"index": i, "id": int(tid), "token": tok.decode([tid]), "role": role, "loss_mask": int(m)}
                    for i, (tid, role, m) in enumerate(zip(ids, enc["roles"], enc["loss_mask"]))
                ],
            }
        # Check template token supervision on this synthetic conversation.
        for i, (tid, role, m) in enumerate(zip(ids, enc["roles"], enc["loss_mask"])):
            if tid == tok.special_tokens[ASSISTANT_TOKEN] and m == 1:
                marker_supervised_count += 1
            if tid == tok.special_tokens[ASSISTANT_TOKEN]:
                total_assistant_markers += 1
            if role == "assistant" and tid == tok.special_tokens[END_TURN] and m == 1:
                end_turn_supervised_count += 1
            if role == "assistant" and tid == tok.special_tokens[END_TURN]:
                total_end_turns += 1
            if role == "assistant" and tid == tok.special_tokens[END_CONVERSATION] and m == 1:
                end_conv_supervised_count += 1
        total_assistant_turns += sum(1 for m in msgs if m["role"] == "assistant") + 1

    # Targeted mask inspection for one single-turn conversation.
    conv = [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi!"}]
    enc = encode_conversation(conv, tok, "assistant_only")
    single = [
        {"index": i, "id": int(tid), "token": tok.decode([tid]), "role": role, "loss_mask": int(m)}
        for i, (tid, role, m) in enumerate(zip(enc["input_ids"], enc["roles"], enc["loss_mask"]))
    ]
    assistant_end_turn_masked = all(
        int(m) == 1
        for tid, role, m in zip(enc["input_ids"], enc["roles"], enc["loss_mask"])
        if tid == tok.special_tokens[END_TURN] and role == "assistant"
    )
    assistant_marker_masked = all(
        int(m) == 1
        for tid, role, m in zip(enc["input_ids"], enc["roles"], enc["loss_mask"])
        if tid == tok.special_tokens[ASSISTANT_TOKEN] and role == "assistant"
    )
    user_tokens_masked_single = sum(
        int(m) for tid, role, m in zip(enc["input_ids"], enc["roles"], enc["loss_mask"]) if role == "user"
    )
    return {
        "n_vocab": tok.n_vocab,
        "special_tokens": dict(tok.special_tokens),
        "fingerprint": tok.fingerprint(),
        "roundtrip": roundtrip,
        "invalid_decode": invalid_decode,
        "template_prefix_mismatches": template_mismatches,
        "mask_errors": mask_errors,
        "example_single_turn_mask": single,
        "example_multi_turn_tokens": example,
        "mask_audit": {
            "assistant_marker_token_is_supervised_target": True,
            "single_turn_assistant_marker_mask_all_ones": assistant_marker_masked,
            "single_turn_assistant_end_turn_mask_all_ones": assistant_end_turn_masked,
            "single_turn_user_tokens_masked": user_tokens_masked_single,
            "eval_prompt_prefix_user_masked_tokens": user_tokens_masked,
            "eval_conversations_checked": len(eval_data["prompts"]),
            "assistant_markers_total": total_assistant_markers,
            "assistant_markers_supervised": marker_supervised_count,
            "assistant_end_turns_total": total_end_turns,
            "assistant_end_turns_supervised": end_turn_supervised_count,
            "end_conversation_tokens_supervised": end_conv_supervised_count,
        },
    }


def _parse_live_metric_line(line):
    """Parse a Kaggle log line containing LIVE_METRIC <json>."""
    marker = "LIVE_METRIC "
    pos = line.find(marker)
    if pos < 0:
        return None
    s = line[pos + len(marker):]
    # The log nests JSON as escaped text inside a "data" string. Try the direct
    # form first, then decode escaped newlines/quotes.
    candidates = [s]
    try:
        candidates.append(s.encode("utf-8").decode("unicode_escape"))
    except Exception:
        pass
    for cand in candidates:
        cand = cand.strip().strip('"').rstrip("\\n")
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def diagnose_logs():
    log_path = "eval_artifacts/kaggle_output/chatbot-from-scratch-kaggle.log"
    if not os.path.exists(log_path):
        return {"available": False}
    raw = open(log_path, encoding="utf-8", errors="replace").read()
    sft_start = raw.find("[sft] initialized weights")
    sft_metrics = []
    sample_blocks = []
    for line in raw[sft_start:].splitlines():
        obj = _parse_live_metric_line(line)
        if not obj or obj.get("val_loss") is None:
            continue
        sft_metrics.append({
            "step": obj.get("step"),
            "has_samples": bool(obj.get("samples")),
            "avg_repetition": obj.get("avg_repetition"),
        })
        if obj.get("samples"):
            sample_blocks.append({"step": obj.get("step"), "samples": obj.get("samples"), "avg_repetition": obj.get("avg_repetition")})
    unique_blocks = {json.dumps(b["samples"], sort_keys=True) for b in sample_blocks}
    return {
        "available": True,
        "sft_eval_steps": sft_metrics,
        "sft_steps_with_attached_samples": [b["step"] for b in sample_blocks],
        "sft_distinct_sample_blocks": len(unique_blocks),
        "sft_sample_generation_interval_expected": 250,
        "stale_sample_attachment_confirmed": len(sample_blocks) > len(unique_blocks),
        "sample_blocks": sample_blocks,
    }


def probe_token_mass(model, tok, eval_data, device, mode="fp16"):
    # Probability mass on padded/untrained IDs and special IDs at the first
    # generated position across all prompts.
    mass_invalid = []
    mass_special = []
    top_invalid_or_special = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda" and mode == "fp32_amp"))
    with torch.no_grad():
        for p in eval_data["prompts"]:
            prompt_text = build_prompt(p["messages"])
            ids = tok.encode(prompt_text)[-model.max_seq:]
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            with amp_ctx:
                logits, _, _ = model(idx)
            probs = torch.softmax(logits[0, -1].float(), dim=-1)
            inv = float(probs[50261:50304].sum().item())
            sp = float(probs[50257:50261].sum().item())
            mass_invalid.append(inv)
            mass_special.append(sp)
            top = int(torch.argmax(probs).item())
            if top >= 50257:
                top_invalid_or_special += 1
    return {
        "prompts": len(mass_invalid),
        "mean_prob_mass_invalid_padded_ids": round(statistics.mean(mass_invalid), 6),
        "max_prob_mass_invalid_padded_ids": round(max(mass_invalid), 6),
        "mean_prob_mass_special_ids": round(statistics.mean(mass_special), 6),
        "max_prob_mass_special_ids": round(max(mass_special), 6),
        "prompts_argmax_invalid_or_special": top_invalid_or_special,
        "invalid_ids_slice": "50261:50304",
        "special_ids": [50257, 50258, 50259, 50260],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="sft,pretrain")
    ap.add_argument("--configs", default="sampled_128,greedy_128,sampled_48")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-diagnostics", action="store_true")
    args = ap.parse_args()

    eval_data = json.load(open("eval_prompts.json", encoding="utf-8"))
    prompts = eval_data["prompts"][:args.limit] if args.limit else eval_data["prompts"]
    tok = ConversationalTokenizer()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]

    results = {
        "metadata": {
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "n_prompts": len(prompts),
            "prompt_categories": dict(Counter(p["category"] for p in prompts)),
            "configs": {k: {**v, "stop_token_ids": sorted(v["stop_token_ids"])} for k, v in CONFIGS.items()},
            "checkpoints": CKPT_PATHS,
        },
        "diagnostics": {},
        "runs": {},
    }
    if not args.skip_diagnostics:
        results["diagnostics"]["checkpoints"] = diagnose_checkpoint_files()
        results["diagnostics"]["tokenizer_and_template"] = diagnose_tokenizer_and_template(tok, eval_data)
        results["diagnostics"]["logs"] = diagnose_logs()
        results["diagnostics"]["generation_config_notes"] = {
            "config_eval_max_new_tokens": 48,
            "kaggle_post_train_cell_max_new_tokens": 96,
            "serve_local_default_max_new_tokens": 128,
            "serve_api_default_max_new_tokens": 128,
            "eval_temperature": 0.8,
            "eval_top_k": 50,
            "eval_top_p": 0.95,
            "eval_min_p": 0.05,
            "eval_repetition_penalty": 1.1,
            "stop_tokens_configured": ["<|end_turn|>"],
            "stop_tokens_missing": ["<|end_conversation|>"],
            "padded_vocab_ids_masked": False,
            "eval_samples_fixed_seed": False,
            "eval_samples_limit": 4,
            "sft_eval_interval": 100,
            "sft_eval_samples_interval": 250,
        }

    for model_name in model_names:
        path = CKPT_PATHS[model_name]
        for cfg_name in config_names:
            cfg = CONFIGS[cfg_name]
            model, ck, dev = load_model(path, cfg["mode"])
            if not args.skip_diagnostics and cfg_name == "sampled_128":
                results["diagnostics"].setdefault("token_mass", {})[model_name] = probe_token_mass(
                    model, tok, eval_data, dev, mode=cfg["mode"]
                )
            rows = []
            for p in prompts:
                text, raw_text, info, prompt_text = generate_one(
                    model, tok, p["messages"], cfg, p["id"], dev, model.max_seq
                )
                # Save results without token arrays.
                tok_ctx = dict(p)
                tok_ctx["_prompt_text"] = prompt_text
                tok_ctx["_tok"] = tok
                scores = score_response(tok_ctx, text, info)
                # Old decode path comparison uses full prompt+gen IDs.
                full_text = decode_safe(tok, info["_full_ids"])
                marker = f"{ASSISTANT_TOKEN}\n"
                pos = full_text.rfind(marker)
                old = full_text[pos + len(marker):] if pos >= 0 else full_text
                if END_TURN in old:
                    old = old.split(END_TURN, 1)[0]
                old = old.strip()
                decode_checks = {
                    "old_eval_decoder_matches_generated_only": old == text,
                    "prompt_token_in_response": any(s in text for s in (USER_TOKEN, ASSISTANT_TOKEN)),
                    "prompt_text_literal_in_response": prompt_text in text,
                }
                row = {
                    "id": p["id"],
                    "category": p["category"],
                    "messages": p["messages"],
                    "prompt": next(m["content"] for m in reversed(p["messages"]) if m["role"] == "user"),
                    "response": text,
                    "raw_response": raw_text,
                    **info,
                    **scores,
                    **decode_checks,
                }
                row.pop("_ids", None)
                row.pop("_full_ids", None)
                rows.append(row)
            # Drop internal token arrays from rows.
            for r in rows:
                r.pop("_ids", None)
                r.pop("_full_ids", None)
            overall = aggregate(rows)
            by_cat = {}
            for cat in sorted({p["category"] for p in prompts}):
                by_cat[cat] = aggregate([r for r in rows if r["category"] == cat])
            results["runs"][f"{model_name}__{cfg_name}"] = {
                "model": model_name,
                "checkpoint": path,
                "config_name": cfg_name,
                "config": {**cfg, "stop_token_ids": sorted(cfg["stop_token_ids"])},
                "overall": overall,
                "by_category": by_cat,
                "rows": rows,
            }
            print(f"\n=== {model_name} / {cfg_name} ===", flush=True)
            print(json.dumps(overall, indent=2), flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Optional trainer-eval numerical consistency check on SFT.
    if not args.skip_diagnostics and "sft" in model_names and args.limit is None and "sampled_128" in config_names:
        cfg = TRAINER_EVAL_CONFIG
        model, ck, dev = load_model(CKPT_PATHS["sft"], cfg["mode"])
        # Compare against fp16 production path on first 20 prompts at identical seeds.
        prod_cfg = CONFIGS["sampled_128"]
        mismatches = 0
        compared = 0
        rows = []
        model_prod, _, dev2 = load_model(CKPT_PATHS["sft"], prod_cfg["mode"])
        for p in prompts[:20]:
            t1, _, i1, _ = generate_one(model_prod, tok, p["messages"], prod_cfg, p["id"], dev2, model_prod.max_seq)
            t2, _, i2, _ = generate_one(model, tok, p["messages"], cfg, p["id"], dev, model.max_seq)
            compared += 1
            if t1 != t2:
                mismatches += 1
            rows.append({"id": p["id"], "fp16_response": t1, "fp32_autocast_response": t2, "same": t1 == t2, "same_tokens": i1["_ids"] == i2["_ids"]})
        results["diagnostics"]["inference_dtype_paths"] = {
            "mode_a": "fp16 weights, no autocast (serve_api/serve_local path)",
            "mode_b": "fp32 weights, residual_dtype=fp16 + fp16 autocast (trainer eval path)",
            "compared_prompts": compared,
            "response_mismatches": mismatches,
            "mismatch_rate": round(mismatches / max(1, compared), 4),
            "examples": rows[:10],
        }
        del model, model_prod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs("eval_artifacts", exist_ok=True)
    out_path = "eval_artifacts/post_sft_eval_results.json"
    if args.limit:
        out_path = f"eval_artifacts/post_sft_eval_results_limit{args.limit}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nwrote", out_path, flush=True)


if __name__ == "__main__":
    main()
