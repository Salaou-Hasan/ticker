"""Audit the exact SFT conversation data assembled by make_kaggle_notebook.py.

Reads cached OASST1/Alpaca and streams the same first 200k UltraChat train_sft
examples used by the Kaggle notebook. Does not write any token cache or modify
checkpoints. Outputs eval_artifacts/sft_data_audit.json.
"""

import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict

os.environ.pop("HF_TOKEN", None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datasets import load_dataset

from conversations import ASSISTANT_TOKEN, END_CONVERSATION, END_TURN, USER_TOKEN
from tokenizer import ConversationalTokenizer

SEED = 1337
VAL_FRACTION = 0.02
ULTRACHAT_EXAMPLES = 200_000
SPECIAL_RE = re.compile(r"<\|(?:user|assistant|end_turn|end_conversation)\|>")
GREETING_RE = re.compile(
    r"^(hi|hello|hey|greetings|how are you|how's it going|what's up|"
    r"good morning|good afternoon|good evening|nice to meet you)\b",
    re.IGNORECASE,
)


def norm_basic(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def norm_alpha(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", norm_basic(s))).strip()


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", errors="replace"), digest_size=8).digest(), "big")


def pct(n, d):
    return round(100.0 * n / d, 3) if d else 0.0


def summarize_lengths(values):
    if not values:
        return {}
    values = sorted(values)
    n = len(values)
    def at(p):
        return values[min(n - 1, max(0, int(round((n - 1) * p))))]
    return {
        "count": n,
        "mean": round(sum(values) / n, 2),
        "median": at(0.5),
        "p90": at(0.9),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": values[-1],
        "total": int(sum(values)),
    }


def main():
    tok = ConversationalTokenizer()
    enc = tok._encoding
    special_ids = tok.special_tokens
    eval_data = json.load(open("eval_prompts.json", encoding="utf-8"))
    eval_prompt_by_hash = {}
    for p in eval_data["prompts"]:
        for m in p["messages"]:
            if m["role"] == "user":
                hh = h64(norm_basic(m["content"]))
                eval_prompt_by_hash.setdefault(hh, []).append({"id": p["id"], "category": p["category"], "text": m["content"]})
    eval_matches = defaultdict(lambda: Counter())

    # Compact per-conversation records used for split leakage checks.
    records = []
    # source -> aggregate numbers
    src_stats = {}
    prompt_counts = {}          # basic-normalized user prompt hash -> [count, sample_text, source_mask]
    prompt_alpha_counts = {}    # punctuation-insensitive hash -> count
    conv_hash_counts = {}
    pair_hash_counts = {}
    all_lengths = []
    asst_content_lengths = []
    source_masks = {"oasst1": 1, "alpaca": 2, "ultrachat": 4}

    def process_chunk(source, convs):
        if not convs:
            return
        # Flatten segment strings for fast batch tokenization.
        flat_texts = []
        flat_meta = []
        for ci, msgs in enumerate(convs):
            for mi, m in enumerate(msgs):
                content = (m.get("content") or "").strip()
                flat_texts.append("\n" + content)
                flat_meta.append((ci, mi, m["role"], content))
        try:
            lengths = [len(x) for x in enc.encode_ordinary_batch(flat_texts, num_threads=8)]
        except Exception:
            lengths = [len(tok.encode("\n" + t[1:])) for t in flat_texts]
        seg_len = {}
        special_literal = False
        for (ci, mi, role, content), ln in zip(flat_meta, lengths):
            if SPECIAL_RE.search(content):
                # Exact fallback for pathological content containing template markers.
                special_literal = True
                content_len = len(tok.encode(f"\n{content}{END_TURN if role == 'assistant' else END_TURN}")) - 1
                # Safer: encode whole segment exactly as conversations.py does.
                role_tok = USER_TOKEN if role == "user" else ASSISTANT_TOKEN
                exact = len(tok.encode(f"{role_tok}\n{content}{END_TURN}"))
                seg_len[(ci, mi)] = exact  # includes marker + end_turn
                continue
            seg_len[(ci, mi)] = 1 + ln + 1  # role marker + "\n"+content + END_TURN
        st = src_stats.setdefault(source, {
            "conversations": 0, "messages": 0, "user_messages": 0, "assistant_messages": 0,
            "total_tokens": 0, "assistant_masked_tokens": 0, "user_tokens": 0,
            "assistant_content_tokens": 0, "assistant_marker_tokens": 0,
            "assistant_end_turn_tokens": 0, "end_conversation_tokens": 0,
            "separator_tokens": 0, "greeting_first_conversations": 0,
            "greeting_any_user_msg_conversations": 0, "greeting_user_msgs": 0,
            "special_literal_conversations": 0, "single_turn_conversations": 0,
            "multi_turn_conversations": 0, "multi_turn_messages": 0,
            "multi_turn_tokens": 0, "multi_turn_asst_tokens": 0,
            "convs_gt_1024": 0, "tokens_in_convs_gt_1024": 0,
            "anomaly": Counter(),
        })
        for ci, msgs in enumerate(convs):
            nonlocal_special = any(SPECIAL_RE.search((m.get("content") or "")) for m in msgs)
            n = len(msgs)
            total = len(msgs) - 1  # "\n\n" separator is one token per boundary
            asst_tokens = 0
            user_tokens = 0
            asst_content = 0
            asst_marker = 0
            asst_end = 0
            role_pattern = [m["role"] for m in msgs]
            if role_pattern[0] != "user":
                st["anomaly"]["first_role_not_user"] += 1
            if role_pattern[-1] != "assistant":
                st["anomaly"]["last_role_not_assistant"] += 1
            for a, b in zip(role_pattern, role_pattern[1:]):
                if a == b:
                    st["anomaly"]["consecutive_same_role"] += 1
            if any(r not in ("user", "assistant") for r in role_pattern):
                st["anomaly"]["unsupported_role"] += 1
            has_asst = any(r == "assistant" for r in role_pattern)
            for mi, m in enumerate(msgs):
                role = m["role"]
                content = (m.get("content") or "").strip()
                if role == "user":
                    seg = seg_len[(ci, mi)]
                    # seg includes marker + newline+content + end_turn
                    user_tokens += seg
                    total += seg
                    st["user_messages"] += 1
                    ph = h64(norm_basic(content))
                    ah = h64(norm_alpha(content))
                    pc = prompt_counts.get(ph)
                    if pc is None:
                        prompt_counts[ph] = [1, None, source_masks[source]]
                    else:
                        pc[0] += 1
                        if pc[1] is None:
                            pc[1] = content[:140]
                        pc[2] |= source_masks[source]
                    prompt_alpha_counts[ah] = prompt_alpha_counts.get(ah, 0) + 1
                    if ph in eval_prompt_by_hash:
                        for item in eval_prompt_by_hash[ph]:
                            eval_matches[item["id"]][source] += 1
                else:
                    seg = seg_len[(ci, mi)]
                    # seg = 1 marker + 1 newline + content_tokens + 1 end_turn
                    content_n = max(0, seg - 3)
                    asst_tokens += seg
                    asst_marker += 1
                    asst_end += 1
                    asst_content += content_n
                    total += seg
                    st["assistant_messages"] += 1
                    asst_content_lengths.append(content_n)
            if has_asst:
                total += 1  # trailing <|end_conversation|>
                asst_tokens += 1
                if not nonlocal_special:
                    st["end_conversation_tokens"] += 1
            st["separator_tokens"] += max(0, n - 1)
            st["conversations"] += 1
            st["messages"] += n
            st["total_tokens"] += total
            st["assistant_masked_tokens"] += asst_tokens
            st["user_tokens"] += user_tokens
            st["assistant_content_tokens"] += asst_content
            st["assistant_marker_tokens"] += asst_marker
            st["assistant_end_turn_tokens"] += asst_end
            if nonlocal_special:
                st["special_literal_conversations"] += 1
            first_user = next((m["content"].strip() for m in msgs if m["role"] == "user"), "")
            first_greet = bool(GREETING_RE.match(first_user))
            any_greet = False
            for m in msgs:
                if m["role"] == "user" and GREETING_RE.match(m["content"].strip()):
                    st["greeting_user_msgs"] += 1
                    any_greet = True
            if first_greet:
                st["greeting_first_conversations"] += 1
            if any_greet:
                st["greeting_any_user_msg_conversations"] += 1
            if n <= 2:
                st["single_turn_conversations"] += 1
            else:
                st["multi_turn_conversations"] += 1
                st["multi_turn_messages"] += n
                st["multi_turn_tokens"] += total
                st["multi_turn_asst_tokens"] += asst_tokens
            if total > 1024:
                st["convs_gt_1024"] += 1
                st["tokens_in_convs_gt_1024"] += total
            all_lengths.append(total)

            # Duplicate fingerprints.
            ch = h64(" || ".join(f"{m['role']}:{norm_basic(m['content'])}" for m in msgs))
            conv_hash_counts[ch] = conv_hash_counts.get(ch, 0) + 1
            last_user = next((norm_basic(m["content"]) for m in reversed(msgs) if m["role"] == "user"), "")
            last_asst = next((norm_basic(m["content"]) for m in reversed(msgs) if m["role"] == "assistant"), "")
            ph_pair = h64(last_user + " ||| " + last_asst)
            pair_hash_counts[ph_pair] = pair_hash_counts.get(ph_pair, 0) + 1
            prompt_hashes = tuple(h64(norm_basic(m["content"])) for m in msgs if m["role"] == "user")
            records.append({
                "s": source,
                "t": total,
                "a": asst_tokens,
                "m": n,
                "am": sum(1 for m in msgs if m["role"] == "assistant"),
                "ch": ch,
                "ph": prompt_hashes,
                "gt": total > 1024,
            })
        # Fix nonlocal counter fields in st (Counter aliases survive)
        # no-op

    print("loading OASST1...", flush=True)
    ds = load_dataset("OpenAssistant/oasst1", split="train")
    by_id = {r["message_id"]: r for r in ds}
    oasst_convs = []
    oasst_total = 0
    oasst_multi_potential = 0
    for r in ds:
        if r.get("role") == "assistant":
            parent = by_id.get(r.get("parent_id"))
            if parent and parent.get("role") == "assistant":
                oasst_multi_potential += 1
        if r.get("lang") != "en" or r.get("role") != "assistant":
            continue
        parent = by_id.get(r.get("parent_id"))
        if not parent or parent.get("role") != "prompter" or parent.get("lang") != "en":
            continue
        p, a = (parent.get("text") or "").strip(), (r.get("text") or "").strip()
        if p and a:
            oasst_convs.append([{"role": "user", "content": p}, {"role": "assistant", "content": a}])
            oasst_total += 1
    print("OASST1 selected", oasst_total, flush=True)
    for i in range(0, len(oasst_convs), 1000):
        process_chunk("oasst1", oasst_convs[i:i + 1000])
    del oasst_convs, ds, by_id

    print("loading Alpaca...", flush=True)
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    alpaca_convs = []
    for r in ds:
        instr = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not instr or not out:
            continue
        p = instr + (f"\n{inp}" if inp else "")
        alpaca_convs.append([{"role": "user", "content": p}, {"role": "assistant", "content": out}])
    print("Alpaca selected", len(alpaca_convs), flush=True)
    for i in range(0, len(alpaca_convs), 1000):
        process_chunk("alpaca", alpaca_convs[i:i + 1000])
    del alpaca_convs, ds

    print("streaming UltraChat train_sft first 200k...", flush=True)
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    buf = []
    n_seen = 0
    ultrachat_total_rows = 0
    for r in ds:
        ultrachat_total_rows += 1
        msgs = [
            {"role": "user" if m.get("role") == "user" else "assistant", "content": (m.get("content") or "").strip()}
            for m in (r.get("messages") or [])
            if (m.get("content") or "").strip()
        ]
        if len(msgs) >= 2 and n_seen < ULTRACHAT_EXAMPLES:
            buf.append(msgs)
            n_seen += 1
            if len(buf) >= 1000:
                process_chunk("ultrachat", buf)
                buf = []
                print("UltraChat processed", n_seen, flush=True)
    if buf:
        process_chunk("ultrachat", buf)
    print("UltraChat collected", n_seen, "rows seen", ultrachat_total_rows, flush=True)

    # Reproduce notebook shuffle/split.
    total_convs = len(records)
    n_val = max(1, int(VAL_FRACTION * total_convs))
    random.Random(SEED).shuffle(records)
    val_records = records[:n_val]
    train_records = records[n_val:]
    total_tokens = sum(r["t"] for r in records)
    train_tokens = sum(r["t"] for r in train_records)
    val_tokens = sum(r["t"] for r in val_records)
    total_asst = sum(r["a"] for r in records)
    train_asst = sum(r["a"] for r in train_records)
    val_asst = sum(r["a"] for r in val_records)

    val_conv_hashes = {r["ch"] for r in val_records}
    train_conv_hashes = {r["ch"] for r in train_records}
    exact_conv_overlap_hashes = val_conv_hashes & train_conv_hashes
    train_conv_dup_records = sum(c - 1 for c in conv_hash_counts.values() if c > 1)
    val_records_dup_in_train = sum(1 for r in val_records if r["ch"] in train_conv_hashes)
    val_tokens_dup_in_train = sum(r["t"] for r in val_records if r["ch"] in train_conv_hashes)

    val_prompt_hashes = set()
    for r in val_records:
        val_prompt_hashes.update(r["ph"])
    train_prompt_hashes = set()
    for r in train_records:
        train_prompt_hashes.update(r["ph"])
    prompt_overlap = val_prompt_hashes & train_prompt_hashes
    val_user_prompts = sum(len(r["ph"]) for r in val_records)
    val_user_prompts_dup_train = sum(1 for r in val_records for ph in r["ph"] if ph in train_prompt_hashes)

    # Duplicate summaries.
    dup_prompts = {h: v for h, v in prompt_counts.items() if v[0] > 1}
    dup_alpha_prompts = sum(c - 1 for c in prompt_alpha_counts.values() if c > 1)
    top_prompts = sorted(
        ({"count": v[0], "sample": v[1], "sources": [s for s, m in source_masks.items() if v[2] & m]} for v in prompt_counts.values() if v[0] > 1),
        key=lambda x: -x["count"],
    )[:15]

    def clean_st(st):
        out = {}
        for k, v in st.items():
            if isinstance(v, Counter):
                out[k] = dict(v)
            else:
                out[k] = v
        return out

    total_greeting_first = sum(st["greeting_first_conversations"] for st in src_stats.values())
    total_greeting_any = sum(st["greeting_any_user_msg_conversations"] for st in src_stats.values())
    total_user_msgs = sum(st["user_messages"] for st in src_stats.values())
    total_greeting_msgs = sum(st["greeting_user_msgs"] for st in src_stats.values())
    total_multi_convs = sum(st["multi_turn_conversations"] for st in src_stats.values())
    total_multi_tokens = sum(st["multi_turn_tokens"] for st in src_stats.values())

    out = {
        "verification": {
            "oasst_selected": oasst_total,
            "alpaca_selected": src_stats.get("alpaca", {}).get("conversations"),
            "ultrachat_selected": n_seen,
            "ultrachat_train_sft_total_rows": ultrachat_total_rows,
            "total_conversations": total_convs,
            "n_val": n_val,
            "total_tokens_computed": total_tokens,
            "train_tokens_computed": train_tokens,
            "val_tokens_computed": val_tokens,
            "kaggle_metrics_n_tokens": 256591077,
            "kaggle_metrics_train_tokens": 251523932,
            "kaggle_metrics_val_tokens": 5067145,
            "token_count_matches_kaggle_cache": (
                total_tokens == 256591077 and train_tokens == 251523932 and val_tokens == 5067145
            ),
            "oasst_assistant_with_assistant_parent_dropped_for_multiturn": oasst_multi_potential,
        },
        "tokenizer": {
            "n_vocab": tok.n_vocab,
            "special_tokens": special_ids,
            "fingerprint": tok.fingerprint(),
            "special_ids_in_model_vocab": all(i < 50304 for i in special_ids.values()),
            "padded_trainable_vocab_size": 50304,
            "unused_padded_ids": [50261, 50303],
        },
        "sources": {k: clean_st(v) for k, v in src_stats.items()},
        "totals": {
            "conversations": total_convs,
            "messages": sum(st["messages"] for st in src_stats.values()),
            "user_messages": total_user_msgs,
            "assistant_messages": sum(st["assistant_messages"] for st in src_stats.values()),
            "total_tokens": total_tokens,
            "assistant_masked_tokens": total_asst,
            "assistant_masked_token_fraction": round(total_asst / total_tokens, 4),
            "train_tokens": train_tokens,
            "train_assistant_masked_tokens": train_asst,
            "train_assistant_masked_fraction": round(train_asst / train_tokens, 4),
            "val_tokens": val_tokens,
            "val_assistant_masked_tokens": val_asst,
            "val_assistant_masked_fraction": round(val_asst / val_tokens, 4),
            "train_step_tokens_planned": 131072000,
            "train_epoch_fraction_planned": round(131072000 / train_tokens, 4),
            "train_chunks_total": (train_tokens - 1) // 1024,
            "train_chunks_seen_planned": 1000 * 128,
            "train_chunks_seen_fraction": round((1000 * 128) / max(1, (train_tokens - 1) // 1024), 4),
            "multi_turn_conversations": total_multi_convs,
            "multi_turn_conversation_fraction": round(total_multi_convs / total_convs, 4),
            "multi_turn_token_fraction": round(total_multi_tokens / total_tokens, 4),
            "greeting_first_conversations": total_greeting_first,
            "greeting_first_conversation_pct": pct(total_greeting_first, total_convs),
            "greeting_any_user_conversations": total_greeting_any,
            "greeting_any_user_conversation_pct": pct(total_greeting_any, total_convs),
            "greeting_user_messages": total_greeting_msgs,
            "greeting_user_message_pct": pct(total_greeting_msgs, total_user_msgs),
        },
        "lengths": {
            "conversation_tokens": summarize_lengths([r["t"] for r in records]),
            "assistant_content_tokens": summarize_lengths(asst_content_lengths),
        },
        "duplicates": {
            "normalized_prompt_occurrences": sum(v[0] for v in prompt_counts.values()),
            "unique_normalized_prompts": len(prompt_counts),
            "duplicate_prompt_extra_occurrences": sum(v[0] - 1 for v in prompt_counts.values()),
            "duplicate_prompt_fraction_of_user_msgs": round(sum(v[0] - 1 for v in prompt_counts.values()) / total_user_msgs, 4),
            "unique_alpha_prompts": len(prompt_alpha_counts),
            "duplicate_alpha_prompt_extra_occurrences": dup_alpha_prompts,
            "conversation_fingerprints": len(conv_hash_counts),
            "duplicate_conversation_extra_records": train_conv_dup_records,
            "unique_prompt_assistant_pairs": len(pair_hash_counts),
            "duplicate_pair_extra_occurrences": sum(c - 1 for c in pair_hash_counts.values() if c > 1),
            "top_repeated_prompts": top_prompts,
        },
        "validation_leakage": {
            "val_conversations": n_val,
            "val_tokens": val_tokens,
            "val_exact_conversations_also_in_train": val_records_dup_in_train,
            "val_exact_conversation_pct": pct(val_records_dup_in_train, n_val),
            "val_tokens_duplicated_in_train": val_tokens_dup_in_train,
            "val_token_pct_duplicated_in_train": pct(val_tokens_dup_in_train, val_tokens),
            "distinct_exact_conversations_spanning_train_and_val": len(exact_conv_overlap_hashes),
            "val_user_prompts": val_user_prompts,
            "val_user_prompts_also_in_train": val_user_prompts_dup_train,
            "val_prompt_pct_also_in_train": pct(val_user_prompts_dup_train, val_user_prompts),
            "distinct_prompts_spanning_train_and_val": len(prompt_overlap),
        },
        "eval_prompt_contamination": {
            "eval_prompts_total": len(eval_data["prompts"]),
            "eval_user_turns_total": sum(1 for p in eval_data["prompts"] for m in p["messages"] if m["role"] == "user"),
            "matches_exact_normalized": {
                pid: {"total": sum(c.values()), "by_source": dict(c)}
                for pid, c in sorted(eval_matches.items())
            },
            "eval_prompts_with_exact_match": len(eval_matches),
        },
    }
    os.makedirs("eval_artifacts", exist_ok=True)
    with open("eval_artifacts/sft_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("wrote eval_artifacts/sft_data_audit.json", flush=True)
    print(json.dumps(out["verification"], indent=2), flush=True)
    print(json.dumps(out["totals"], indent=2), flush=True)


if __name__ == "__main__":
    main()
