"""Source registry and streaming readers for the six pretraining categories."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

TECHNICAL_DIR_ENV = "TICKER_TECHNICAL_REFERENCE_DIR"
DEFAULT_TECHNICAL_DIRS = [
    "/kaggle/input/ticker-technical-reference",
    "data/raw/technical_reference",
]


class SourceUnavailable(RuntimeError):
    pass


@dataclass
class SourceSpec:
    category: str
    source: str
    config: str | None = None
    split: str = "train"
    text_field: str | None = None
    license: str = "unknown"
    provenance: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def load_source_specs(data_cfg_path: str | Path) -> list[SourceSpec]:
    from ..config import load_yaml

    raw = load_yaml(data_cfg_path)
    specs = []
    for name, entry in raw["categories"].items():
        specs.append(SourceSpec(
            category=name,
            source=entry["source"],
            config=entry.get("config"),
            split=entry.get("split", "train"),
            text_field=entry.get("text_field"),
            license=entry.get("license", "unknown"),
            provenance=entry.get("provenance", ""),
            metadata={"target_tokens": entry["target_tokens"], "share": entry["share"]},
        ))
    return specs


def _extract_text(row: dict[str, Any], preferred: str | None = None) -> str | None:
    if preferred and isinstance(row.get(preferred), str):
        return row[preferred]
    for key in ("text", "content", "document", "markdown", "code"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v
    # Cosmopedia / conversation-like rows sometimes store a list of messages.
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if isinstance(m, dict):
                val = m.get("content") or m.get("value") or m.get("text")
                if isinstance(val, str):
                    parts.append(val)
        if parts:
            return "\n\n".join(parts)
    return None


def _source_id(spec: SourceSpec, row: dict[str, Any], idx: int) -> str:
    for key in ("id", "url", "source_url", "doc_id", "document_id"):
        v = row.get(key)
        if v is not None:
            return f"{spec.source}:{key}:{v}"
    return f"{spec.source}:row:{idx}"


def iter_source(spec: SourceSpec, *, max_docs: int | None = None, skip_docs: int = 0) -> Iterator[dict[str, Any]]:
    """Yield normalized source records with raw text and provenance."""
    if spec.source == "curated_technical_reference":
        yield from _iter_technical(spec, max_docs=max_docs, skip_docs=skip_docs)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - Kaggle image/runtime
        raise SourceUnavailable("datasets package is required for HF streaming") from exc
    kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.config:
        kwargs["name"] = spec.config
    ds = load_dataset(spec.source, **kwargs)
    emitted = 0
    for idx, row in enumerate(ds):
        if idx < skip_docs:
            continue
        text = _extract_text(row, spec.text_field)
        if not text:
            continue
        yield {
            "record_id": f"{spec.category}:{_source_id(spec, row, idx)}",
            "source_dataset": spec.source,
            "source_config": spec.config,
            "source_document_id": _source_id(spec, row, idx),
            "source_url_or_provenance_id": row.get("url") or row.get("source") or spec.provenance,
            "license_id": spec.license,
            "domain": spec.category,
            "raw_text": text,
            "upstream_meta": {k: v for k, v in row.items() if k in ("score", "language", "lang", "url", "int_score")},
        }
        emitted += 1
        if max_docs is not None and emitted >= max_docs:
            return


def _technical_dirs() -> list[Path]:
    dirs = []
    env = os.environ.get(TECHNICAL_DIR_ENV)
    if env:
        dirs.append(Path(env))
    dirs.extend(Path(p) for p in DEFAULT_TECHNICAL_DIRS)
    return [d for d in dirs if d.exists()]


def _iter_technical(spec: SourceSpec, *, max_docs: int | None, skip_docs: int = 0) -> Iterator[dict[str, Any]]:
    dirs = _technical_dirs()
    if not dirs:
        raise SourceUnavailable(
            "technical_reference requires a curated English documentation source. "
            f"Attach a Kaggle dataset with .jsonl/.txt/.md files and set {TECHNICAL_DIR_ENV} "
            "or mount it at /kaggle/input/ticker-technical-reference."
        )
    idx = -1
    emitted = 0
    for base in dirs:
        patterns = ["**/*.jsonl", "**/*.json", "**/*.txt", "**/*.md"]
        files = sorted({p for pat in patterns for p in glob.glob(str(base / pat), recursive=True)})
        for fp in files:
            p = Path(fp)
            if p.suffix == ".jsonl":
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        idx += 1
                        if idx < skip_docs:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        text = row.get("text") if isinstance(row, dict) else None
                        if not text:
                            continue
                        rid = str(row.get("id") or row.get("url") or f"{p.name}:{idx}")
                        yield {
                            "record_id": f"{spec.category}:{rid}",
                            "source_dataset": "curated_technical_reference",
                            "source_config": None,
                            "source_document_id": rid,
                            "source_url_or_provenance_id": row.get("url", spec.provenance),
                            "license_id": row.get("license", spec.license),
                            "domain": spec.category,
                            "raw_text": text,
                            "upstream_meta": {"file": p.name},
                        }
                        emitted += 1
                        if max_docs is not None and emitted >= max_docs:
                            return
            else:
                text = p.read_text(encoding="utf-8", errors="ignore")
                idx += 1
                if idx < skip_docs or not text.strip():
                    continue
                yield {
                    "record_id": f"{spec.category}:{p.name}",
                    "source_dataset": "curated_technical_reference",
                    "source_config": None,
                    "source_document_id": p.name,
                    "source_url_or_provenance_id": spec.provenance or str(p),
                    "license_id": spec.license,
                    "domain": spec.category,
                    "raw_text": text,
                    "upstream_meta": {"file": p.name},
                }
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return
