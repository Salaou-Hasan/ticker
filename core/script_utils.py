"""Shared filesystem, JSONL, hashing, and seed helpers for Ticker scripts.

The training modules intentionally keep their dependencies narrow; this module
is for operational scripts under ``scripts/`` and root-level tooling. It has no
torch dependency so it can be imported in fast unit tests.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT_DIR = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT_DIR / "core"
DATA_DIR = ROOT_DIR / "data"
TRAINING_DIR = ROOT_DIR / "training"
SERVING_DIR = ROOT_DIR / "serving"
SCRIPTS_DIR = ROOT_DIR / "scripts"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"
DASHBOARD_DIR = ROOT_DIR / "dashboard"
DOCS_DIR = ROOT_DIR / "docs"
KAGGLE_DIR = ROOT_DIR / "kaggle"
KAGGLE_KERNEL_DIR = KAGGLE_DIR / "v22b_sft"
KAGGLE_PRETRAIN_CONT_DIR = KAGGLE_DIR / "v20_pretrain_cont"
KAGGLE_SPEED_BENCH_DIR = KAGGLE_DIR / "speed_bench"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

# Flat-import runtime directories. Kaggle notebooks are assembled flat by the
# notebook generator, while local tests/entrypoints expose these folders on
# sys.path so existing `import config` style imports keep working.
SOURCE_DIRS = (CORE_DIR, DATA_DIR, TRAINING_DIR, SERVING_DIR, BENCHMARKS_DIR)


def ensure_repo_on_path(include_scripts: bool = True) -> None:
    """Make flat source modules and optional script-local modules importable."""
    paths = [str(ROOT_DIR), *(str(p) for p in SOURCE_DIRS)]
    if include_scripts:
        paths.append(str(SCRIPTS_DIR))
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)


def repo_path(*parts: str | Path) -> Path:
    """Return an absolute path below the repository root."""
    return ROOT_DIR.joinpath(*parts)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file, skipping blank lines."""
    return list(iter_jsonl(path))


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file, skipping blank lines."""
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number} of {path}") from exc


def write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    atomic: bool = True,
) -> None:
    """Write JSON, creating parent directories.

    Atomic writes reuse the same temp-file/replace policy as telemetry so
    readers never observe a half-written report.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii)
    if atomic:
        from telemetry import write_text_atomic

        write_text_atomic(path, text)
    else:
        path.write_text(text, encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[Any], *, ensure_ascii: bool = False) -> None:
    """Write rows as JSON Lines, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")


def mean(values: Iterable[float | int | None]) -> float:
    """Arithmetic mean ignoring ``None`` values; empty input returns 0.0."""
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def percentile(values: Iterable[float | int], p: float) -> float | None:
    """Nearest-rank percentile used by benchmark reports."""
    ordered = sorted(float(v) for v in values if v is not None)
    if not ordered:
        return None
    idx = max(0, min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(item_id: str | int, base: int) -> int:
    """Derive a stable per-item seed in the same range as PyTorch seeds."""
    raw = str(item_id).encode("utf-8")
    offset = int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "big")
    return (int(base) + offset) % (2**31 - 1)


def chunked(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    """Yield lists of at most ``size`` items."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
