"""Package a release bundle: config, tokenizer, checkpoints, code, and model card."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="base pretraining checkpoint")
    ap.add_argument("--sft-checkpoint", default=None)
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer"))
    ap.add_argument("--out", default=str(ROOT / "release" / "ticker-v0"))
    ap.add_argument("--name", default="ticker-v0")
    ap.add_argument("--no-copy-code", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing release directory: {out}")
    out.mkdir(parents=True)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"missing checkpoint: {checkpoint}")
    _copy(checkpoint, out / "checkpoints" / "base.pt")
    sft_info = None
    if args.sft_checkpoint:
        sft = Path(args.sft_checkpoint)
        if not sft.exists():
            raise SystemExit(f"missing SFT checkpoint: {sft}")
        _copy(sft, out / "checkpoints" / "sft.pt")
        sft_info = {"path": "checkpoints/sft.pt", "sha256": sha256_file(sft)}
    tok_dir = Path(args.tokenizer)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens.json"):
        p = tok_dir / name
        if not p.exists():
            raise SystemExit(f"missing tokenizer file: {p}")
        _copy(p, out / "tokenizer" / name)
    for name in ("model.yaml", "data.yaml", "pretrain.yaml", "sft.yaml"):
        p = ROOT / "configs" / name
        if p.exists():
            _copy(p, out / "configs" / name)
    if not args.no_copy_code:
        for rel in ("src/ticker", "scripts"):
            src_dir = ROOT / rel
            for p in sorted(src_dir.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                dst = out / rel / p.relative_to(src_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                _copy(p, dst)
        for rel in ("README.md", "docs/model_card.md", "docs/architecture.md",
                    "docs/data_card.md", "docs/training_plan.md", "docs/rl_readiness.md"):
            p = ROOT / rel
            if p.exists():
                _copy(p, out / rel)
    manifest = {
        "name": args.name,
        "format_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_checkpoint": {"path": "checkpoints/base.pt", "sha256": sha256_file(out / "checkpoints" / "base.pt"),
                            "bytes": (out / "checkpoints" / "base.pt").stat().st_size},
        "sft_checkpoint": sft_info,
        "tokenizer": {
            "dir": "tokenizer",
            "tokenizer_json_sha256": sha256_file(out / "tokenizer" / "tokenizer.json"),
            "config": json.loads((out / "tokenizer" / "tokenizer_config.json").read_text(encoding="utf-8")),
        },
        "configs": sorted(str(p.relative_to(out)) for p in (out / "configs").glob("*.yaml")),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"PACKAGED {out}")
    print(json.dumps(manifest, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
