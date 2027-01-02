"""Disk-backed exact + near-duplicate detection (MinHash/LSH) with SQLite.

MinHash uses deterministic 64-bit universal hashing over 5-token word shingles.
The 64-permutation signature is banded into 8 bands of 8 rows (LSH threshold
roughly 0.8 Jaccard) and signatures/candidates are persisted in SQLite so
deduplication is global across all sources and categories.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import zlib
from pathlib import Path

import numpy as np

NUM_PERM = 64
BAND_ROWS = 8
NUM_BANDS = NUM_PERM // BAND_ROWS
JACCARD_THRESHOLD = 0.80
SHINGLE_SIZE = 5

_WORD_RE = re.compile(r"[a-z0-9_]+")
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _make_permutations(n: int = NUM_PERM) -> tuple[np.ndarray, np.ndarray]:
    a = np.empty(n, dtype=np.uint64)
    b = np.empty(n, dtype=np.uint64)
    for i in range(n):
        a[i] = np.uint64(_splitmix64(0x1234_5678 + i * 2) | 1)
        b[i] = np.uint64(_splitmix64(0x8765_4321 + i * 2))
    return a, b


_PERM_A, _PERM_B = _make_permutations()
_SINGLE_HASH_A = np.uint64(0x100000001B3)
_SINGLE_HASH_B = np.uint64(0xCBF29CE484222325)


def normalized_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _token_hashes(tokens: list[str]) -> np.ndarray:
    if not tokens:
        return np.empty(0, dtype=np.uint64)
    vals = [zlib.crc32(t.encode("utf-8")) for t in tokens]
    return np.asarray(vals, dtype=np.uint64)


def minhash(text: str, num_perm: int = NUM_PERM) -> tuple[bytes, list[int]]:
    tokens = normalized_tokens(text)
    if len(tokens) >= SHINGLE_SIZE:
        th = _token_hashes(tokens)
        # Rolling polynomial shingle hash over 5-token windows (mod 2^64).
        with np.errstate(over="ignore"):
            hs = th[: len(tokens) - SHINGLE_SIZE + 1].copy()
            for j in range(1, SHINGLE_SIZE):
                hs = hs * _SINGLE_HASH_A + th[j:len(tokens) - SHINGLE_SIZE + 1 + j]
    elif tokens:
        th = _token_hashes(tokens)
        with np.errstate(over="ignore"):
            hs = th * _SINGLE_HASH_A + _SINGLE_HASH_B
    else:
        seed = np.uint64(zlib.crc32(text[:512].encode("utf-8")))
        hs = np.asarray([seed], dtype=np.uint64)
    # Universal hashing permutations over unique shingle hashes.
    hs = np.unique(hs)
    with np.errstate(over="ignore"):
        perms = hs[:, None] * _PERM_A[None, :num_perm] + _PERM_B[None, :num_perm]
    sig_arr = perms.min(axis=0)
    sig = [int(x) for x in sig_arr]
    return sig_arr.astype("<u8").tobytes(), sig


def jaccard_from_signatures(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


class DedupStore:
    """SQLite-backed global dedup across all sources and categories."""

    def __init__(self, path: str | Path, *, commit_every: int = 256):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA cache_size=-131072")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("CREATE TABLE IF NOT EXISTS exact (hash TEXT PRIMARY KEY, record_id TEXT, split TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS docs (record_id TEXT PRIMARY KEY, signature BLOB, split TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS bands (band_key TEXT, record_id TEXT)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_bands_key ON bands(band_key)")
        self.commit_every = commit_every
        self._pending = 0
        self._exact_added = 0

    def _band_keys(self, sig: list[int]) -> list[str]:
        keys = []
        for b in range(NUM_BANDS):
            chunk = sig[b * BAND_ROWS:(b + 1) * BAND_ROWS]
            raw = b"".join((int(x) & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little") for x in chunk)
            keys.append(hashlib.blake2b(raw, digest_size=12).hexdigest())
        return keys

    def check_and_add(self, record_id: str, text: str, split: str) -> tuple[bool, str]:
        """Return (accepted, reason). On duplicate returns False and existing info."""
        exact_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = self.conn.execute("SELECT record_id, split FROM exact WHERE hash=?", (exact_hash,)).fetchone()
        if row:
            return False, f"exact_duplicate:{row[0]}:{row[1]}"
        sig_blob, sig = minhash(text)
        keys = self._band_keys(sig)
        placeholders = ",".join("?" for _ in keys)
        rows = self.conn.execute(
            f"SELECT DISTINCT record_id FROM bands WHERE band_key IN ({placeholders}) LIMIT 40",
            keys,
        ).fetchall()
        for (rid,) in rows:
            prev = self.conn.execute("SELECT signature FROM docs WHERE record_id=?", (rid,)).fetchone()
            if not prev:
                continue
            prev_blob = prev[0]
            n = len(prev_blob) // 8
            prev_sig = [int.from_bytes(prev_blob[i * 8:(i + 1) * 8], "little") for i in range(n)]
            if jaccard_from_signatures(sig, prev_sig) >= JACCARD_THRESHOLD:
                return False, f"near_duplicate:{rid}"
        self.conn.execute("INSERT INTO exact(hash, record_id, split) VALUES (?,?,?)", (exact_hash, record_id, split))
        self.conn.execute("INSERT OR IGNORE INTO docs(record_id, signature, split) VALUES (?,?,?)", (record_id, sig_blob, split))
        self.conn.executemany("INSERT INTO bands(band_key, record_id) VALUES (?,?)", [(k, record_id) for k in keys])
        self._pending += 1
        if self._pending >= self.commit_every:
            self.conn.commit()
            self._pending = 0
        return True, "accepted"

    def remove_record_prefix(self, prefix: str) -> int:
        """Remove dedup entries for records with record_id starting with prefix.

        Used to roll back a partially completed category before rebuilding it
        after an interrupted run; completed categories are untouched.
        """
        like = prefix + "%"
        ids = [r[0] for r in self.conn.execute(
            "SELECT record_id FROM docs WHERE record_id LIKE ?", (like,)).fetchall()]
        if ids:
            self.conn.executemany("DELETE FROM bands WHERE record_id=?", [(i,) for i in ids])
            self.conn.executemany("DELETE FROM docs WHERE record_id=?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM exact WHERE record_id LIKE ?", (like,))
        self.conn.commit()
        self._pending = 0
        return len(ids)

    def stats(self) -> dict:
        exact = self.conn.execute("SELECT COUNT(*) FROM exact").fetchone()[0]
        docs = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        return {"unique_exact": exact, "docs": docs}

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
