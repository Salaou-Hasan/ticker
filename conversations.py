"""Structured conversational data helpers."""

from typing import List, Dict, Tuple

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TURN = "<|end_turn|>"
END_CONVERSATION = "<|end_conversation|>"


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


def make_lm_batch(tokens, masks, block_size):
    """Create (x, y, mask_y) arrays for language-model training."""
    if len(tokens) < block_size + 1:
        return None
    x = tokens[:-1]
    y = tokens[1:]
    # mask_y[i] corresponds to y[i] = tokens[i+1]
    mask_y = masks[1:]
    # trim/pad to block_size windows handled by caller; here return full
    return x, y, mask_y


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
