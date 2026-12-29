"""Fixed conversational evaluation set, deterministic loss, and git helpers."""

import math
import random
import subprocess
import torch

from conversations import USER_TOKEN, ASSISTANT_TOKEN, END_TURN, END_CONVERSATION, apply_system_prompt


EVAL_CONVERSATIONS = [
    [{"role": "user", "content": "Hello!"}],
    [{"role": "user", "content": "What is the capital of France?"}],
    [{"role": "user", "content": "Explain quantum mechanics briefly."}],
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "How are you?"}],
    [{"role": "user", "content": "Write a short poem about the sea."}],
    [{"role": "user", "content": "What is 2 + 2?"}],
    [{"role": "user", "content": "Tell me a joke."}],
    [{"role": "user", "content": "Summarize: The cat sat on the mat."}],
]


def git_sha():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def build_prompt(conv):
    """Build a conversational prompt ending with the assistant turn marker."""
    parts = []
    for msg in conv:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"{USER_TOKEN}\n{content}{END_TURN}")
        elif role == "assistant":
            parts.append(f"{ASSISTANT_TOKEN}\n{content}{END_TURN}")
    if conv and conv[-1].get("role") == "user":
        parts.append(f"{ASSISTANT_TOKEN}\n")
    return "\n\n".join(parts)


def perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def repetition_ratio(text):
    tokens = text.split()
    if len(tokens) < 4:
        return 0.0
    seen = set()
    repeats = 0
    for t in tokens:
        if t in seen:
            repeats += 1
        seen.add(t)
    return repeats / len(tokens)


def decode_safe_ids(tokenizer, ids, invalid_fallback=""):
    """Decode ids, falling back to per-token decode when the sequence is invalid."""
    try:
        return tokenizer.decode(ids)
    except Exception:
        parts = []
        for tid in ids:
            tid = int(tid)
            name = getattr(tokenizer, "token_name", lambda _i: None)(tid)
            if name:
                parts.append(name)
                continue
            try:
                parts.append(tokenizer.decode([tid]))
            except Exception:
                parts.append(invalid_fallback.format(tid=tid))
        return "".join(parts)


def _decode_safe(tokenizer, ids):
    return decode_safe_ids(tokenizer, ids)


def avg_repetition(samples):
    if not samples:
        return 0.0
    return sum(float(s.get("repetition", 0.0)) for s in samples) / len(samples)


@torch.no_grad()
def eval_loss_deterministic(model, batches, device, use_cuda=False, loss_mode="all_tokens", amp_dtype=torch.float16):
    """Compute average validation loss over a fixed list of pre-built batches."""
    if not batches:
        return None
    from data_cache import unpack_tokens

    losses = []
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda)
    for batch in batches:
        if len(batch) == 4:
            x, y, m, d = batch
            d = d.to(device, non_blocking=use_cuda)
        else:
            x, y, m = batch
            d = None
        x = x.to(device, non_blocking=use_cuda)
        y = y.to(device, non_blocking=use_cuda)
        if x.dtype in (torch.int16, torch.int32) or y.dtype in (torch.int16, torch.int32):
            x = unpack_tokens(x) if x.dtype in (torch.int16, torch.int32) else x
            y = unpack_tokens(y) if y.dtype in (torch.int16, torch.int32) else y
        mask = None
        if loss_mode == "assistant_only" and m is not None:
            mask = m.to(device, non_blocking=use_cuda)
        with amp_ctx:
            _, loss, _ = model(x, y, loss_mask=mask, doc_ids=d, return_logits=False)
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def generate_samples(
    model,
    tokenizer,
    device,
    max_new_tokens=128,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    min_p=0.05,
    repetition_penalty=1.1,
    limit=None,
    seed=1337,
):
    results = []
    marker = f"{ASSISTANT_TOKEN}\n"
    stop_ids = {tokenizer.special_tokens[END_TURN], tokenizer.special_tokens[END_CONVERSATION]}
    padded_start = len(tokenizer.special_tokens) + 50257
    convs = EVAL_CONVERSATIONS[:limit] if limit is not None else EVAL_CONVERSATIONS
    # Training keeps fp32 weights + an fp16 residual stream; run sampling under
    # fp16 autocast so linear layers receive matching dtypes (raw weights).
    amp_ctx = torch.amp.autocast(
        "cuda", dtype=torch.float16, enabled=(torch.device(device).type == "cuda")
    )
    for i, conv in enumerate(convs):
        if seed is not None:
            s = int(seed) + i
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
            random.seed(s)
        prompt = build_prompt(apply_system_prompt(conv))
        ids = tokenizer.encode(prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        with amp_ctx:
            out = model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_ids,
                vocab_mask_max=padded_start,
            )
        full_ids = out[0].tolist()
        gen_ids = full_ids[len(ids):]
        text = _decode_safe(tokenizer, full_ids)
        pos = text.rfind(marker)
        if pos >= 0:
            text = text[pos + len(marker):]
        for stop_tok in (END_TURN, END_CONVERSATION):
            if stop_tok in text:
                text = text.split(stop_tok, 1)[0]
        stop_reason = "max_new_tokens"
        if gen_ids:
            last = int(gen_ids[-1])
            if last == tokenizer.special_tokens[END_TURN]:
                stop_reason = "end_turn"
            elif last == tokenizer.special_tokens[END_CONVERSATION]:
                stop_reason = "end_conversation"
        last_user = next((m["content"] for m in reversed(conv) if m.get("role") == "user"), "")
        results.append({
            "prompt": last_user,
            "response": text.strip(),
            "repetition": round(repetition_ratio(text), 4),
            "stop_reason": stop_reason,
            "generated_tokens": len(gen_ids),
        })
    return results
