"""Disk-backed exact + near-duplicate detection (MinHash/LSH) with SQLite."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path

NUM_PERM = 64
BAND_ROWS = 8
NUM_BANDS = NUM_PERM // BAND_ROWS
JACCARD_THRESHOLD = 0.80

_WORD_RE = re.compile(r"[a-z0-9_]+")


def normalized_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _hash64(value: bytes, seed: int) -> int:
    h = hashlib.blake2b(value, digest_size=8, person=seed.to_bytes(8, "little"))
    return int.from_bytes(h.digest(), "little")


def minhash(text: str, num_perm: int = NUM_PERM) -> tuple[bytes, list[int]]:
    shingles = set()
    toks = normalized_tokens(text)
    for i in range(max(0, len(toks) - 4)):
        shingles.add(" ".join(toks[i:i + 5]).encode("utf-8"))
    if not shingles:
        shingles.add(text[:256].encode("utf-8"))
    sig = [min(_hash64(s, seed) for s in shingles) for seed in range(num_perm)]
    return b"".join(x.to_bytes(8, "little") for x in sig), sig


def jaccard_from_signatures(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


class DedupStore:
    """SQLite-backed global dedup across all sources and categories."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS exact (hash TEXT PRIMARY KEY, record_id TEXT, split TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS docs (record_id TEXT PRIMARY KEY, signature BLOB, split TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS bands (band_key TEXT, record_id TEXT)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_bands_key ON bands(band_key)")

    def _band_keys(self, sig: list[int]) -> list[str]:
        keys = []
        for b in range(NUM_BANDS):
            chunk = sig[b * BAND_ROWS:(b + 1) * BAND_ROWS]
            keys.append(hashlib.sha256(b"".join(x.to_bytes(8, "little") for x in chunk)).hexdigest()[:32])
        return keys

    def check_and_add(self, record_id: str, text: str, split: str) -> tuple[bool, str]:
        """Return (accepted, reason). On duplicate returns False and existing info."""
        exact_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = self.conn.execute("SELECT record_id, split FROM exact WHERE hash=?", (exact_hash,)).fetchone()
        if row:
            return False, f"exact_duplicate:{row[0]}:{row[1]}"
        sig_blob, sig = minhash(text)
        keys = self._band_keys(sig)
        candidates: set[str] = set()
        for k in keys:
            for (rid,) in self.conn.execute("SELECT record_id FROM bands WHERE band_key=? LIMIT 20", (k,)):
                candidates.add(rid)
        for rid in candidates:
            prev = self.conn.execute("SELECT signature FROM docs WHERE record_id=?", (rid,)).fetchone()
            if not prev:
                continue
            prev_sig = [int.from_bytes(prev[0][i * 8:(i + 1) * 8], "little") for i in range(NUM_PERM)]
            if jaccard_from_signatures(sig, prev_sig) >= JACCARD_THRESHOLD:
                return False, f"near_duplicate:{rid}"
        self.conn.execute("INSERT INTO exact(hash, record_id, split) VALUES (?,?,?)", (exact_hash, record_id, split))
        self.conn.execute("INSERT OR IGNORE INTO docs(record_id, signature, split) VALUES (?,?,?)", (record_id, sig_blob, split))
        for k in keys:
            self.conn.execute("INSERT INTO bands(band_key, record_id) VALUES (?,?)", (k, record_id))
        self.conn.commit()
        return True, "accepted"

    def stats(self) -> dict:
        exact = self.conn.execute("SELECT COUNT(*) FROM exact").fetchone()[0]
        docs = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        return {"unique_exact": exact, "docs": docs}

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()
