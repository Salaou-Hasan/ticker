"""SFT mixture preparation helpers (English-only, assistant-only masks)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterator

from ..tokenizer.chat import encode_chat_example
from ..tokenizer import TickerTokenizer
from .filters import clean_text, language_check, quality_check

SFT_SOURCES = {
    "smol_smoltalk": {
        "repo": "HuggingFaceTB/smol-smoltalk",
        "config": None,
        "license": "Apache-2.0",
        "share": 0.60,
    },
    "oasst1_en": {
        "repo": "OpenAssistant/oasst1",
        "config": None,
        "license": "Apache-2.0",
        "share": 0.25,
    },
    "openthoughts3_verified": {
        "repo": "open-thoughts/OpenThoughts3-1.2M",
        "config": None,
        "license": "Apache-2.0",
        "share": 0.15,
    },
}


def _messages_from_row(row: dict[str, Any]) -> list[dict[str, str]] | None:
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list):
        out = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("from") or m.get("speaker")
            content = m.get("content") or m.get("value") or m.get("text")
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant"):
                role = "assistant"
            elif role in ("system",):
                role = "system"
            else:
                continue
            if isinstance(content, str) and content.strip():
                out.append({"role": role, "content": content})
        if out and any(m["role"] == "assistant" for m in out):
            # Drop leading/trailing non-assistant messages and require alternation.
            while out and out[-1]["role"] != "assistant":
                out.pop()
            if out:
                return out
    if isinstance(row.get("prompt"), str) and isinstance(row.get("response"), str):
        return [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ]
    return None


def _conversation_family_hash(messages: list[dict[str, str]]) -> str:
    """Stable hash over template shape + first user prompt prefix."""
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    shape = "|".join(m["role"] for m in messages)
    payload = shape + "::" + first_user[:120].lower()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def iter_sft_source(name: str, *, max_examples: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    spec = SFT_SOURCES[name]
    if name == "oasst1_en":
        # Reconstruct English conversation trees from message rows.
        ds = load_dataset(spec["repo"], split="train", streaming=True)
        trees: dict[str, dict[str, dict]] = {}
        emitted = 0
        for row in ds:
            if row.get("lang") != "en" or row.get("deleted"):
                continue
            if row.get("role") not in ("prompter", "assistant", "system"):
                continue
            tree_id = row.get("message_tree_id")
            if not tree_id:
                continue
            trees.setdefault(tree_id, {})[row["message_id"]] = row
            if len(trees) > 4000:
                # Flush completed-looking trees.
                for tid in list(trees.keys())[:1000]:
                    msgs = _assemble_tree(trees.pop(tid))
                    if msgs:
                        yield {"record_id": f"oasst1:{tid}", "messages": msgs}
                        emitted += 1
                        if max_examples and emitted >= max_examples:
                            return
        for tid, nodes in trees.items():
            msgs = _assemble_tree(nodes)
            if msgs:
                yield {"record_id": f"oasst1:{tid}", "messages": msgs}
                emitted += 1
                if max_examples and emitted >= max_examples:
                    return
        return
    ds = load_dataset(spec["repo"], split="train", streaming=True)
    for i, row in enumerate(ds):
        msgs = _messages_from_row(row)
        if not msgs:
            continue
        rid = str(row.get("id") or row.get("problem_id") or f"{name}:{i}")
        yield {"record_id": rid, "messages": msgs}
        if max_examples and (i + 1) >= max_examples:
            return


def _assemble_tree(nodes: dict[str, dict]) -> list[dict[str, str]] | None:
    """Pick highest-ranked assistant branch and reconstruct root->leaf path."""
    if not nodes:
        return None
    children: dict[str | None, list[dict]] = {}
    for row in nodes.values():
        children.setdefault(row.get("parent_id"), []).append(row)
    for kids in children.values():
        kids.sort(key=lambda r: (r.get("rank") is None, r.get("rank") or 999, r.get("created_date") or ""))
    best: list[dict] = []

    def walk(parent_id, path):
        nonlocal best
        kids = children.get(parent_id, [])
        if not kids:
            if len(path) > len(best):
                best = path
            return
        for k in kids:
            walk(k["message_id"], path + [k])

    walk(None, [])
    msgs = []
    for row in best:
        role = "user" if row["role"] == "prompter" else row["role"]
        if role in ("assistant", "user", "system"):
            content = row.get("text", "")
            if isinstance(content, str) and content.strip():
                msgs.append({"role": role, "content": content})
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return msgs


def iter_prepared_sft_examples(tokenizer: TickerTokenizer, *, max_examples_per_source: int | None = None,
                               max_len: int = 4096, stats: dict[str, Any] | None = None) -> Iterator[dict]:
    """Stream, filter, dedup, and assistant-mask SFT examples.

    Memory bounded: only the dedup digest set, family split map, and per-source
    counters are retained. `stats` is updated in place so callers can persist
    results after the iterator is exhausted.
    """
    if stats is None:
        stats = {}
    stats.setdefault("sources", {})
    seen: set[str] = set()
    family_split: dict[str, str] = {}
    total = 0
    for name in SFT_SOURCES:
        accepted = 0
        rejected = {"quality": 0, "language": 0, "dedup": 0, "format": 0}
        seen_source = 0
        for item in iter_sft_source(name, max_examples=max_examples_per_source):
            seen_source += 1
            msgs = item["messages"]
            # Normalize and language-filter each user/assistant content.
            clean_msgs = []
            bad = False
            for m in msgs:
                if m["role"] == "system":
                    clean_msgs.append(m)
                    continue
                text, _ = clean_text(m["content"], "sft")
                if not text:
                    bad = True
                    break
                q = quality_check(text, min_chars=1, max_chars=50_000, domain="sft")
                if not q.accepted and len(text) < 2:
                    rejected["quality"] += 1
                    bad = True
                    break
                if len(text) > 40 and not language_check(text, "sft", 0.85)[2]:
                    rejected["language"] += 1
                    bad = True
                    break
                clean_msgs.append({"role": m["role"], "content": text})
            if bad:
                rejected["format"] += 1
                continue
            digest = hashlib.sha256(
                json.dumps(clean_msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if digest in seen:
                rejected["dedup"] += 1
                continue
            seen.add(digest)
            ex = encode_chat_example(tokenizer, clean_msgs, max_len=max_len)
            if sum(1 for x in ex["labels"] if x != -100) < 4:
                rejected["format"] += 1
                continue
            family = _conversation_family_hash(clean_msgs)
            split = family_split.get(family)
            if split is None:
                bucket = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                split = "validation" if bucket < 0.01 else ("test" if bucket < 0.02 else "train")
                family_split[family] = split
            ex.update({"id": item["record_id"], "source": name, "split": split,
                       "family_hash": family})
            accepted += 1
            total += 1
            yield ex
            if accepted % 2000 == 0:
                print(f"[sft:{name}] scanned={seen_source} accepted={accepted}",
                      flush=True)
        stats["sources"][name] = {
            "scanned": seen_source, "accepted": accepted, "rejected": rejected,
            "license": SFT_SOURCES[name]["license"],
        }
        print(f"[sft:{name}] seen={seen_source} accepted={accepted} rejected={rejected}", flush=True)
    stats["total_examples"] = total


def prepare_sft_examples(tokenizer: TickerTokenizer, *, max_examples_per_source: int | None = None,
                         max_len: int = 4096) -> tuple[list[dict], dict]:
    """In-memory convenience wrapper (tests/small slices only)."""
    stats: dict[str, Any] = {}
    examples = list(iter_prepared_sft_examples(
        tokenizer, max_examples_per_source=max_examples_per_source,
        max_len=max_len, stats=stats))
    return examples, stats


def build_sft_dataset_files(tokenizer: TickerTokenizer, out_dir: str | Path, *,
                            max_examples_per_source: int | None = None,
                            max_len: int = 4096,
                            tokenizer_hash: str | None = None) -> dict[str, Any]:
    """Stream accepted SFT examples straight to split JSONL files and manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = ("train", "validation", "test")
    tmp_paths = {s: out / f".{s}.jsonl.tmp" for s in splits}
    files: dict[str, Any] = {}
    for s in splits:
        files[s] = open(tmp_paths[s], "w", encoding="utf-8")
    counts = {s: 0 for s in splits}
    stats: dict[str, Any] = {}
    try:
        for ex in iter_prepared_sft_examples(
            tokenizer, max_examples_per_source=max_examples_per_source,
            max_len=max_len, stats=stats,
        ):
            split = ex["split"]
            files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
            counts[split] += 1
            if sum(counts.values()) % 5000 == 0:
                print(f"[sft] written={counts}", flush=True)
    finally:
        for f in files.values():
            f.close()
    digests = {}
    for s in splits:
        final = out / f"{s}.jsonl"
        tmp_paths[s].replace(final)
        h = hashlib.sha256()
        with open(final, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digests[s] = h.hexdigest()
    manifest = {
        "tokenizer_sha256": tokenizer_hash or tokenizer.meta.get("tokenizer_sha256"),
        "max_len": max_len,
        "splits": counts,
        "stats": stats,
        "files": digests,
    }
    (out / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
