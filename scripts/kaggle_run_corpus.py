"""Kaggle corpus stage: discover tokenizer / prior partial corpus, then build."""
from __future__ import annotations

import argparse
import glob
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ticker.telemetry import begin_stage, emit_status, read_git_sha  # noqa: E402

RUN_ID = "ticker-v0-corpus"
STAGE = "corpus"


def _find_input(paths: list[str], root: Path | None = None) -> Path | None:
    for pat in paths:
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            return Path(matches[0])
    return None


def discover_tokenizer_dir() -> Path | None:
    local = ROOT / "tokenizer"
    if (local / "tokenizer_config.json").exists():
        return local
    cfg = _find_input([
        "/kaggle/input/**/tokenizer/tokenizer_config.json",
        "/kaggle/input/**/tokenizer_config.json",
    ])
    return cfg.parent if cfg else None


def restore_previous_corpus(dest: Path) -> bool:
    manifest = _find_input([
        "/kaggle/input/**/data/tokenized/corpus_manifest.json",
        "/kaggle/input/**/tokenized/corpus_manifest.json",
        "/kaggle/input/**/corpus_manifest.json",
    ])
    if manifest is None:
        return False
    src = manifest.parent
    dest.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        target = dest / rel
        if target.exists() and target.stat().st_size == p.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    report = _find_input([
        "/kaggle/input/**/audit/data_quality_report.json",
        "/kaggle/input/**/data_quality_report.json",
    ])
    if report is not None:
        dst = ROOT / "audit" / "data_quality_report.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, dst)
    print(f"Restored prior corpus from {src} into {dest}", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-tokens", type=int, default=None)
    ap.add_argument("--max-docs-per-category", type=int, default=None)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args, extra = ap.parse_known_args()

    begin_stage(
        run_id=RUN_ID, stage=STAGE, status="preparing",
        model="Ticker v0", model_version="ticker-v0",
        git_sha=read_git_sha(ROOT),
        detail="streaming six English sources with exact 1.2B token quotas",
        tokens_total=1_200_000_000,
    )
    tok = discover_tokenizer_dir()
    if tok is None:
        if not (ROOT / "tokenizer" / "tokenizer_config.json").exists():
            emit_status(run_id=RUN_ID, stage=STAGE, status="error",
                        model="Ticker v0", model_version="ticker-v0",
                        detail="no tokenizer found locally or under /kaggle/input")
            raise SystemExit("no tokenizer found locally or under /kaggle/input")
        tok = ROOT / "tokenizer"
    out_dir = ROOT / "data" / "tokenized"
    restored = False
    if not args.no_resume:
        restored = restore_previous_corpus(out_dir)

    from build_corpus import main as build_main
    argv = [
        "--tokenizer-dir", str(tok),
        "--out-dir", str(out_dir),
        "--report", str(ROOT / "audit" / "data_quality_report.json"),
    ]
    if not args.no_resume:
        argv.append("--resume")
    if args.max_train_tokens:
        argv += ["--max-train-tokens", str(args.max_train_tokens)]
    if args.max_docs_per_category:
        argv += ["--max-docs-per-category", str(args.max_docs_per_category)]
    if args.categories:
        argv += ["--categories", *args.categories]
    if args.allow_incomplete:
        argv.append("--allow-incomplete")
    argv += extra
    old_argv = sys.argv
    sys.argv = [old_argv[0], *argv]
    try:
        rc = build_main()
    except Exception as exc:
        emit_status(run_id=RUN_ID, stage=STAGE, status="error",
                    model="Ticker v0", model_version="ticker-v0",
                    detail=f"corpus builder crashed: {type(exc).__name__}")
        raise
    finally:
        sys.argv = old_argv
    emit_status(run_id=RUN_ID, stage=STAGE,
                status="done" if rc == 0 else "error",
                model="Ticker v0", model_version="ticker-v0",
                detail="corpus complete" if rc == 0 else f"corpus builder exited with {rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
