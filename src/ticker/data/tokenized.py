"""Tokenized uint16 shard writer / packed manifest reader."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..tokenizer import EOS_ID, TickerTokenizer


class TokenStreamWriter:
    """Append-only uint16 token stream with exact target-token cap and doc index."""

    def __init__(self, path: str | Path, *, target_tokens: int, extra_context_tokens: int = 1,
                 write_index: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = target_tokens + extra_context_tokens
        self.target_tokens = target_tokens
        self.count = 0
        self.docs = 0
        self._hasher = hashlib.sha256()
        self._fh = open(self.path, "wb")
        self.write_index = write_index
        self.index_path = self.path.with_suffix(self.path.suffix + ".idx.jsonl.gz")
        self._idx_hasher = hashlib.sha256()
        self._idx_raw = None
        self._idx_gz = None
        if write_index:
            self._idx_raw = open(self.index_path, "wb")
            self._idx_gz = gzip.GzipFile(filename="", mode="wb", fileobj=self._idx_raw, mtime=0)

    def append_doc(self, ids: list[int], *, eos: bool = True,
                   meta: dict[str, Any] | None = None) -> int:
        if self.count >= self.cap:
            return 0
        offset = self.count
        taken = ids[: self.cap - self.count]
        if eos and self.count + len(taken) < self.cap and len(taken) == len(ids):
            taken = taken + [EOS_ID]
        taken = taken[: self.cap - self.count]
        arr = np.asarray(taken, dtype="<u2")
        raw = arr.tobytes()
        self._fh.write(raw)
        self._hasher.update(raw)
        self.count += len(taken)
        self.docs += 1
        if self.write_index and meta is not None and len(taken) > 0:
            rec = {"offset": offset, "tokens": len(taken), **meta}
            line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            self._idx_gz.write(line)
            self._idx_hasher.update(line)
        return len(taken)

    def full(self) -> bool:
        return self.count >= self.cap

    def close(self) -> dict[str, Any]:
        self._fh.close()
        meta: dict[str, Any] = {
            "path": str(self.path),
            "tokens": self.count,
            "target_tokens": max(0, self.count - 1),  # dataloader yields count-1 targets
            "docs": self.docs,
            "sha256": self._hasher.hexdigest(),
        }
        if self.write_index:
            assert self._idx_gz is not None and self._idx_raw is not None
            self._idx_gz.close()
            self._idx_raw.close()
            meta["index_path"] = str(self.index_path)
            meta["index_sha256"] = self._idx_hasher.hexdigest()
        return meta


def write_tokens_json(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


class PackedTokenDataset:
    """Map deterministic sample index -> 4097-token window -> input/labels.

    Each block j of a category stream starts at j*4096 and uses
    ids[j*4096 : j*4096+4097]. Thus each block contributes at most 4096
    next-token target positions; the final block of a stream is padded with
    ignore labels (-100). Padding positions never contribute to loss/tokens.
    """

    def __init__(self, manifest_path: str | Path, *, categories: list[str] | None = None,
                 splits: list[str] | None = None):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.seq_len = int(self.manifest["sequence_length"])
        info = self.manifest["streams"]
        self.streams: list[dict[str, Any]] = []
        self.blocks: list[dict[str, Any]] = []
        selected_splits = set(splits or ["train"])
        for key, entry in sorted(info.items()):
            cat, split = key.split("/", 1)
            if split not in selected_splits:
                continue
            if categories and cat not in categories:
                continue
            p = Path(entry["path"])
            if not p.is_absolute():
                p = self.manifest_path.parent / p
            tokens = int(entry.get("tokens", entry["target_tokens"]))
            if tokens < 2:
                continue
            n_blocks = (tokens - 1 + self.seq_len - 1) // self.seq_len
            stream = {
                "key": key, "category": cat, "split": split, "path": str(p),
                "tokens": tokens, "n_blocks": n_blocks,
            }
            self.streams.append(stream)
            for b in range(n_blocks):
                self.blocks.append({
                    "stream_idx": len(self.streams) - 1,
                    "offset": b * self.seq_len,
                    "cat": cat,
                })
        self._maps: list[np.memmap | None] = [None] * len(self.streams)

    def __len__(self) -> int:
        return len(self.blocks)

    def _stream(self, idx: int) -> np.memmap:
        if self._maps[idx] is None:
            self._maps[idx] = np.memmap(self.streams[idx]["path"], dtype="<u2", mode="r")
        return self._maps[idx]  # type: ignore[return-value]

    def count_target_tokens(self) -> int:
        total = 0
        for st in self.streams:
            total += max(0, st["tokens"] - 1)
        return total

    def category_token_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for st in self.streams:
            out[st["category"]] = out.get(st["category"], 0) + max(0, st["tokens"] - 1)
        return out

    def get_block(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        blk = self.blocks[idx]
        arr = self._stream(blk["stream_idx"])
        start = blk["offset"]
        end = min(start + self.seq_len + 1, len(arr))
        chunk = arr[start:end].astype(np.int64, copy=True)
        input_ids = np.zeros(self.seq_len, dtype=np.int64)
        labels = np.full(self.seq_len, -100, dtype=np.int64)
        t = min(self.seq_len, max(0, len(chunk) - 1))
        if t > 0:
            input_ids[:t] = chunk[:t]
            labels[:t] = chunk[1:t + 1]
        return input_ids, labels


def tokenize_stream_to_shard(
    records,
    tokenizer: TickerTokenizer,
    writer: TokenStreamWriter,
    *,
    on_accept=None,
) -> dict[str, Any]:
    """Helper used by corpus builder; records are already filtered/deduped dicts."""
    accepted = 0
    for rec in records:
        if writer.full():
            break
        ids = tokenizer.encode(rec["text"])
        if not ids:
            continue
        writer.append_doc(ids)
        accepted += 1
        if on_accept:
            on_accept(rec)
    return {"accepted": accepted, "tokens": writer.count}
