"""Versioned preference-pair schema for future DPO / verifiable-reward work."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

VALID_ROLES = {"system", "user", "assistant"}
VALID_SPLITS = {"train", "validation", "test"}


@dataclass
class PreferencePair:
    id: str
    prompt: list[dict[str, str]]
    chosen: str
    rejected: str
    split: str = "train"
    provenance: dict[str, Any] = field(default_factory=dict)
    reward_metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def prompt_text(self) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in self.prompt)


def _normalize_response(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for m in value:
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str):
                parts.append(m["content"])
        return "\n".join(parts) if parts else None
    return None


def validate_preference_record(raw: dict[str, Any]) -> PreferencePair:
    if not isinstance(raw, dict):
        raise ValueError("preference record must be a JSON object")
    rid = str(raw.get("id") or "").strip()
    if not rid:
        raise ValueError("preference record requires non-empty id")
    prompt = raw.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"{rid}: prompt must be a non-empty list of messages")
    clean_prompt = []
    for m in prompt:
        if not isinstance(m, dict):
            raise ValueError(f"{rid}: prompt message must be an object")
        role, content = m.get("role"), m.get("content")
        if role not in VALID_ROLES or not isinstance(content, str) or not content.strip():
            raise ValueError(f"{rid}: invalid prompt message role/content")
        if role == "assistant":
            raise ValueError(f"{rid}: prompt must not contain an assistant turn")
        clean_prompt.append({"role": role, "content": content})
    if clean_prompt[-1]["role"] != "user":
        raise ValueError(f"{rid}: prompt must end with a user turn")
    chosen = _normalize_response(raw.get("chosen"))
    rejected = _normalize_response(raw.get("rejected"))
    if not chosen or not rejected:
        raise ValueError(f"{rid}: chosen and rejected responses are required")
    if chosen.strip() == rejected.strip():
        raise ValueError(f"{rid}: chosen and rejected must differ")
    split = raw.get("split", "train")
    if split not in VALID_SPLITS:
        raise ValueError(f"{rid}: split must be one of {sorted(VALID_SPLITS)}")
    prov = raw.get("provenance")
    if not isinstance(prov, dict) or not prov:
        raise ValueError(f"{rid}: provenance metadata is required")
    for key in ("source", "license"):
        if not prov.get(key):
            raise ValueError(f"{rid}: provenance requires {key}")
    reward = raw.get("reward_metadata") or {}
    if not isinstance(reward, dict):
        raise ValueError(f"{rid}: reward_metadata must be an object")
    return PreferencePair(
        id=rid, prompt=clean_prompt, chosen=chosen, rejected=rejected,
        split=split, provenance=dict(prov), reward_metadata=dict(reward),
        schema_version=int(raw.get("schema_version", 1)),
    )


def assign_preference_split(pair_id: str) -> str:
    bucket = int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < 0.01:
        return "validation"
    if bucket < 0.02:
        return "test"
    return "train"


def load_preference_pairs(path: str | Path) -> list[PreferencePair]:
    pairs = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                pair = validate_preference_record(json.loads(line))
            except Exception as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if pair.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate id {pair.id}")
            seen.add(pair.id)
            pairs.append(pair)
    return pairs


def write_preference_pairs(pairs: Iterable[PreferencePair], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for pair in pairs:
            validate_preference_record(pair.to_dict())
            f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n
