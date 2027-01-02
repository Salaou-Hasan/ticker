"""Canonical chat template and assistant-only SFT loss masks."""
from __future__ import annotations

from ..tokenizer import (
    ASSISTANT_ID, END_CONVERSATION_ID, END_TURN_ID, SYSTEM_ID, USER_ID,
    TickerTokenizer,
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful English-language assistant."


def render_chat(messages: list[dict[str, str]], *, add_generation_prompt: bool = False) -> str:
    """Render role/content messages using reserved special tokens."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|system|>{content}<|end_turn|>\n")
        elif role == "user":
            parts.append(f"<|user|>{content}<|end_turn|>\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>{content}<|end_turn|>\n")
        else:
            raise ValueError(f"unknown role: {role}")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "".join(parts)


def fit_chat_messages(
    tokenizer: TickerTokenizer,
    messages: list[dict[str, str]],
    max_tokens: int,
    *,
    add_generation_prompt: bool = True,
) -> list[dict[str, str]] | None:
    """Fit chat history into a token budget at message boundaries.

    Drops oldest non-system turns in pairs, keeping the system message(s) and
    the latest user turn intact. Returns None if even the minimal prompt
    (system + latest user) exceeds the budget, so callers can return an
    explicit context-limit message rather than corrupting role boundaries.
    """
    if max_tokens <= 0:
        return None
    system = [m for m in messages if m["role"] == "system"]
    turns = [m for m in messages if m["role"] != "system"]

    def fits(candidate: list[dict[str, str]]) -> bool:
        rendered = render_chat(candidate, add_generation_prompt=add_generation_prompt)
        return len(tokenizer.encode(rendered)) <= max_tokens

    work = system + turns
    if fits(work):
        return work
    # Drop oldest non-system messages, preferring to remove a complete pair so
    # the remaining conversation still starts with a user turn.
    trimmed = list(turns)
    while len(trimmed) > 1:
        if len(trimmed) >= 3:
            trimmed = trimmed[2:]
        else:
            trimmed = trimmed[-1:]
        work = system + trimmed
        if fits(work):
            return work
    minimal = system + trimmed[-1:] if trimmed else system
    return minimal if minimal and fits(minimal) else None


def encode_chat_example(tokenizer: TickerTokenizer, messages: list[dict[str, str]],
                        *, max_len: int = 4096) -> dict:
    """Encode a multi-turn conversation; loss only on assistant content + end-turn.

    Returns input_ids, labels (-100 for system/user tokens and padding), and stats.
    Truncates turns from the end if needed while keeping the latest assistant target.
    """
    if not messages:
        raise ValueError("messages must not be empty")
    system = next((m["content"] for m in messages if m["role"] == "system"), DEFAULT_SYSTEM_PROMPT)
    turns = [m for m in messages if m["role"] != "system"]
    if not turns or turns[-1]["role"] != "assistant":
        raise ValueError("example must end with an assistant turn")
    # Build tokens incrementally, preserving role boundaries.
    ids: list[int] = []
    train_mask: list[bool] = []

    def emit(text: str, train: bool) -> None:
        toks = tokenizer.encode(text)
        ids.extend(toks)
        train_mask.extend([train] * len(toks))

    emit(f"<|system|>{system}<|end_turn|>", False)
    emit("\n", False)
    for msg in turns:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            emit(f"<|user|>{content}<|end_turn|>", False)
            emit("\n", False)
        elif role == "assistant":
            # Train assistant content and its end-turn marker, not the role marker.
            emit("<|assistant|>", False)
            emit(content, True)
            emit("<|end_turn|>", True)
            emit("\n", False)
        else:
            raise ValueError(f"unsupported turn role: {role}")
    # Next-token alignment: logits at t predict token t+1, trained only when
    # that target token belongs to assistant content or an end-turn marker.
    labels = [
        ids[t + 1] if (t + 1 < len(ids) and train_mask[t + 1]) else -100
        for t in range(len(ids))
    ]
    if len(ids) > max_len:
        # Keep the last max_len tokens; this preserves the assistant ending if possible.
        ids = ids[-max_len:]
        labels = labels[-max_len:]
    return {"input_ids": ids, "labels": labels}
