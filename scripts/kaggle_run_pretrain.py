"""Kaggle pretraining stage: discover corpus/tokenizer/checkpoints under /kaggle/input."""
from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _find(paths: list[str]) -> Path | None:
    for pat in paths:
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            return Path(matches[0])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-wall-minutes", type=float, default=660.0)
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "pretrain"))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--resume", default=None)
    args, extra = ap.parse_known_args()

    manifest = ROOT / "data" / "tokenized" / "corpus_manifest.json"
    if not manifest.exists():
        found = _find([
            "/kaggle/input/**/data/tokenized/corpus_manifest.json",
            "/kaggle/input/**/tokenized/corpus_manifest.json",
            "/kaggle/input/**/corpus_manifest.json",
        ])
        if found is None:
            raise SystemExit("no corpus_manifest.json found under /kaggle/input")
        manifest = found
    tok_dir = ROOT / "tokenizer"
    if not (tok_dir / "tokenizer_config.json").exists():
        cfg = _find([
            "/kaggle/input/**/tokenizer/tokenizer_config.json",
            "/kaggle/input/**/tokenizer_config.json",
        ])
        if cfg is None:
            raise SystemExit("no tokenizer_config.json found under /kaggle/input")
        tok_dir = cfg.parent

    resume = args.resume
    if resume is None and not args.no_resume:
        ckpts = sorted(glob.glob("/kaggle/input/**/latest.pt", recursive=True)) + \
            sorted(glob.glob("/kaggle/input/**/final.pt", recursive=True))
        if ckpts:
            resume = "auto"
    cmd = [
        sys.executable, "-m", "ticker.train.pretrain",
        "--corpus-manifest", str(manifest),
        "--tokenizer-dir", str(tok_dir),
        "--out-dir", args.out_dir,
    ]
    if resume:
        cmd += ["--resume", resume]
    if args.max_tokens is not None:
        cmd += ["--max-tokens", str(args.max_tokens)]
    if args.smoke:
        cmd += ["--smoke"]
    if args.max_wall_minutes and args.max_wall_minutes > 0:
        cmd += ["--max-wall-minutes", str(args.max_wall_minutes)]
    cmd += extra
    print("DISCOVERED manifest=", manifest, "tokenizer=", tok_dir, "resume=", resume, flush=True)
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
