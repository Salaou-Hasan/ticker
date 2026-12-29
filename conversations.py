"""Structured conversational data helpers."""

from typing import List, Dict, Tuple

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TURN = "<|end_turn|>"
END_CONVERSATION = "<|end_conversation|>"

SYSTEM_PROMPT = (
    "You are Ticker, a helpful AI assistant. Answer the user's question clearly "
    "and concisely. If you do not know the answer or do not have enough "
    "information, say so."
)


def apply_system_prompt(messages, system_prompt=SYSTEM_PROMPT):
    """Prepend a system prompt to the first user turn, once.

    The chat template has no native system role, so the prompt is embedded at
    the start of the first user message. This helper is shared by SFT data
    preparation, the local chat runtime, and the benchmark runner.

    By default it uses the canonical training SYSTEM_PROMPT. Pass a different
    `system_prompt` only for explicit experimentation; evaluation/training should
    use the default so prompt format matches what the model saw.
    """
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        return [dict(m) for m in messages]

    out = []
    applied = False
    prompt = system_prompt.strip()
    prefix = prompt + "\n\n"
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not applied and role == "user":
            # Only treat as already-applied when the canonical prefix is present.
            if content == prompt or content.startswith(prefix):
                pass
            else:
                content = prefix + content
            applied = True
        out.append({"role": role, "content": content})
    return out


def format_conversation(messages: List[Dict[str, str]]) -> str:
    """Format messages into structured conversational text."""
    turns = []
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            turns.append(f"{USER_TOKEN}\n{content}{END_TURN}")
        elif role == "assistant":
            turns.append(f"{ASSISTANT_TOKEN}\n{content}{END_TURN}")
        else:
            raise ValueError(f"Unsupported role: {role}")
    if not turns:
        return END_CONVERSATION
    return "\n\n".join(turns) + END_CONVERSATION


def encode_conversations_batch(conversations, tokenizer, loss_mode="assistant_only", batch_size=256):
    """Fast batched encoder equivalent to ``encode_conversation``.

    Tokenizes message contents with tiktoken's multi-threaded ordinary batch
    encoder and inserts our special role/boundary tokens manually (so raw
    content can never smuggle in special tokens). Yields (ids, mask) pairs
    per conversation.
    """
    if loss_mode not in ("all_tokens", "assistant_only"):
        raise ValueError(f"Unknown loss_mode: {loss_mode}")
    sp = tokenizer.special_tokens
    user_id = sp[USER_TOKEN]
    asst_id = sp[ASSISTANT_TOKEN]
    end_turn_id = sp[END_TURN]
    end_conv_id = sp[END_CONVERSATION]
    sep_ids = tokenizer.encode_ordinary("\n\n")

    buf = []

    def _flush(buf):
        texts = []
        conv_roles = []
        for msgs in buf:
            roles_for_conv = []
            for role, content in msgs:
                texts.append("\n" + content)
                roles_for_conv.append(role)
            conv_roles.append(roles_for_conv)
        encoded = tokenizer.encode_ordinary_batch(texts)
        out = []
        pos = 0
        for msgs, roles in zip(buf, conv_roles):
            ids = []
            mask = []
            for j, (role, _content) in enumerate(msgs):
                if j > 0:
                    ids.extend(sep_ids)
                    mask.extend([0] * len(sep_ids))
                content_ids = encoded[pos]
                pos += 1
                if role == "user":
                    toks = [user_id] + content_ids + [end_turn_id]
                    labels = [0] * len(toks)
                else:
                    toks = [asst_id] + content_ids + [end_turn_id]
                    labels = [1] * len(toks)
                ids.extend(toks)
                mask.extend(labels)
            has_assistant = any(r == "assistant" for r in roles)
            ids.append(end_conv_id)
            mask.append(1 if has_assistant else 0)
            if loss_mode == "all_tokens":
                mask = [1] * len(ids)
            out.append((ids, mask))
        return out

    for conv in conversations:
        msgs = []
        ok = True
        for msg in conv:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role not in ("user", "assistant"):
                ok = False
                break
            msgs.append((role, content))
        if not ok or not msgs:
            continue
        buf.append(msgs)
        if len(buf) >= batch_size:
            yield from _flush(buf)
            buf = []
    if buf:
        yield from _flush(buf)


def encode_conversation(messages, tokenizer, loss_mode="all_tokens"):
    """Encode a conversation and return token ids plus a per-token loss mask.

    loss_mask[i] is 1 when the token at position i should contribute to the
    loss as a prediction target. For assistant-only mode, only assistant-side
    tokens are marked.
    """
    if loss_mode not in ("all_tokens", "assistant_only"):
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    # Build token ids and a parallel role label per token.
    segments: List[Tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            segments.append((f"{USER_TOKEN}\n{content}{END_TURN}", "user"))
        elif role == "assistant":
            segments.append((f"{ASSISTANT_TOKEN}\n{content}{END_TURN}", "assistant"))
        else:
            raise ValueError(f"Unsupported role: {role}")

    token_ids: List[int] = []
    roles: List[str] = []  # "user", "assistant", "neutral"
    sep_ids = tokenizer.encode("\n\n")
    for idx, (segment, seg_role) in enumerate(segments):
        if idx > 0:
            # blank-line separator between turns (matches format_conversation)
            token_ids.extend(sep_ids)
            roles.extend(["neutral"] * len(sep_ids))
        ids = tokenizer.encode(segment)
        token_ids.extend(ids)
        roles.extend([seg_role] * len(ids))

    # trailing conversation boundary
    has_assistant = any(r == "assistant" for _, r in segments)
    boundary_ids = tokenizer.encode(END_CONVERSATION)
    token_ids.extend(boundary_ids)
    roles.extend(["assistant" if has_assistant else "neutral"] * len(boundary_ids))

    # Build loss mask over target positions. A target token at position i+1 is
    # included if its role is assistant (assistant-only) or always (all_tokens).
    n = len(token_ids)
    mask = [0] * n
    if loss_mode == "all_tokens":
        for i in range(n):
            mask[i] = 1
    else:
        for i in range(n):
            if roles[i] == "assistant":
                mask[i] = 1
            # end_turn already included because it is part of assistant segment
    # Shift: mask[0] unused for first token; keep aligned with token positions
    # for convenience. Callers must shift when building y.
    return {"input_ids": token_ids, "loss_mask": mask, "roles": roles}


def validate_conversation(messages):
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        if msg.get("role") not in ("user", "assistant"):
            return False
        if not isinstance(msg.get("content"), str):
            return False
    return True
