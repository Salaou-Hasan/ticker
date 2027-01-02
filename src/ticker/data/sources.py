"""Source registry and streaming readers for the six pretraining categories."""
from __future__ import annotations

import gzip
import glob
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

TECHNICAL_DIR_ENV = "TICKER_TECHNICAL_REFERENCE_DIR"
DEFAULT_TECHNICAL_DIRS = [
    "/kaggle/input/ticker-technical-reference",
    "data/raw/technical_reference",
]

# Direct gzip streaming avoids the peS2o loading script downloading all shards
# eagerly (its _split_generators downloads every split file before yielding).
PES2O_SHARD_COUNT = 20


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
    revision: str | None = None
    upstream: str = ""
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
            revision=entry.get("revision"),
            upstream=entry.get("upstream", ""),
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
    for key in ("id", "url", "source_url", "doc_id", "document_id", "blob_id"):
        v = row.get(key)
        if v is not None:
            if isinstance(v, dict):
                v = v.get("WARC-Target-URI") or v.get("url") or json.dumps(v, sort_keys=True)[:200]
            return f"{spec.source}:{key}:{v}"
    return f"{spec.source}:row:{idx}"


def _base_record(spec: SourceSpec, row: dict[str, Any], idx: int, text: str) -> dict[str, Any]:
    source_id = _source_id(spec, row, idx)
    url = row.get("url")
    if not url and isinstance(row.get("metadata"), dict):
        url = row["metadata"].get("WARC-Target-URI")
    prov = url or row.get("repo_name") or spec.provenance
    if row.get("repo_name") and row.get("path"):
        prov = f"{row['repo_name']}/{row['path']}"
    return {
        "record_id": f"{spec.category}:{source_id}",
        "source_dataset": spec.source,
        "source_config": spec.config,
        "source_revision": spec.revision,
        "source_document_id": source_id,
        "source_url_or_provenance_id": prov,
        "license_id": row.get("license") or spec.license,
        "domain": spec.category,
        "raw_text": text,
        "upstream_meta": {
            k: v for k, v in row.items()
            if k in ("score", "language", "lang", "url", "int_score", "repo_name", "path",
                     "source", "format", "audience", "created", "added")
        },
    }


def iter_source(spec: SourceSpec, *, max_docs: int | None = None, skip_docs: int = 0) -> Iterator[dict[str, Any]]:
    """Yield normalized source records with raw text and provenance."""
    if spec.source == "curated_technical_reference":
        yield from _iter_technical(spec, max_docs=max_docs, skip_docs=skip_docs)
        return
    if spec.source == "allenai/peS2o":
        yield from _iter_pes2o(spec, max_docs=max_docs, skip_docs=skip_docs)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - Kaggle image/runtime
        raise SourceUnavailable("datasets package is required for HF streaming") from exc
    kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.config:
        kwargs["name"] = spec.config
    if spec.revision:
        kwargs["revision"] = spec.revision
    ds = load_dataset(spec.source, **kwargs)
    emitted = 0
    for idx, row in enumerate(ds):
        if idx < skip_docs:
            continue
        text = _extract_text(row, spec.text_field)
        if not text:
            continue
        rec = _base_record(spec, row, idx, text)
        rec["language"] = row.get("language") or spec.metadata.get("language")
        yield rec
        emitted += 1
        if max_docs is not None and emitted >= max_docs:
            return


def _hf_resolve_url(repo_id: str, filename: str, revision: str | None) -> str:
    rev = revision or "main"
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/{filename}"


def _iter_pes2o(spec: SourceSpec, *, max_docs: int | None = None, skip_docs: int = 0) -> Iterator[dict[str, Any]]:
    """Stream peS2o v2 JSONL gzip shards directly over HTTP (no full download)."""
    repo = "allenai/peS2o"
    config = spec.config or "v2"
    idx = -1
    emitted = 0
    headers = {"User-Agent": "ticker-v0-data-pipeline/1.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for shard in range(PES2O_SHARD_COUNT):
        filename = f"data/{config}/train-{shard:05d}-of-{PES2O_SHARD_COUNT:05d}.json.gz"
        url = _hf_resolve_url(repo, filename, spec.revision)
        req = urllib.request.Request(url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=180)
        try:
            with gzip.GzipFile(fileobj=resp) as gz:
                for raw_line in gz:
                    idx += 1
                    if idx < skip_docs:
                        continue
                    try:
                        row = json.loads(raw_line)
                    except Exception:
                        continue
                    text = row.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    rec = _base_record(spec, row, idx, text)
                    rec["language"] = "en"  # peS2o is English-filtered per dataset card
                    yield rec
                    emitted += 1
                    if max_docs is not None and emitted >= max_docs:
                        return
        finally:
            resp.close()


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
                        rec = _base_record(spec, row, idx, text)
                        rec["record_id"] = f"{spec.category}:{rid}"
                        rec["source_document_id"] = rid
                        yield rec
                        emitted += 1
                        if max_docs is not None and emitted >= max_docs:
                            return
            else:
                text = p.read_text(encoding="utf-8", errors="ignore")
                idx += 1
                if idx < skip_docs or not text.strip():
                    continue
                rec = _base_record(spec, {"id": p.name}, idx, text)
                yield rec
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return
