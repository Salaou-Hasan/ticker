"""Reproducible base-model evaluation: held-out loss, smoke diagnostics, probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ticker.data.tokenized import PackedTokenDataset  # noqa: E402
from ticker.evaluation.diagnostics import run_diagnostics  # noqa: E402
from ticker.evaluation.probes import run_generation_probes  # noqa: E402
from ticker.evaluation.perplexity import evaluate_perplexity  # noqa: E402
from ticker.inference.generate import load_model_for_inference  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer-dir", default=str(ROOT / "tokenizer"))
    ap.add_argument("--corpus-manifest", default=str(ROOT / "data" / "tokenized" / "corpus_manifest.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--splits", nargs="+", default=["validation"])
    ap.add_argument("--max-batches", type=int, default=64)
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--diagnostics", action="store_true")
    ap.add_argument("--lm-eval-tasks", nargs="*", default=[])
    ap.add_argument("--lm-eval-limit", type=int, default=None)
    ap.add_argument("--lm-eval-batch-size", type=int, default=4)
    args = ap.parse_args()

    model, tokenizer, payload = load_model_for_inference(
        args.checkpoint, device=args.device, tokenizer_dir=args.tokenizer_dir)
    if tokenizer is None:
        raise SystemExit("tokenizer not found")
    report: dict = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(Path(args.checkpoint)),
        "tokens_applied": payload.get("tokens_applied"),
        "global_step": payload.get("global_step"),
        "model_config": payload.get("model_config"),
        "tokenizer_sha256": tokenizer.meta.get("tokenizer_sha256"),
        "device": args.device,
        "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.corpus_manifest and Path(args.corpus_manifest).exists():
        for split in args.splits:
            ds = PackedTokenDataset(args.corpus_manifest, splits=[split])
            if len(ds) == 0:
                continue
            report[f"heldout_{split}"] = evaluate_perplexity(
                model, ds, args.device, max_batches=args.max_batches,
                use_amp=args.use_amp,
            )
    if args.diagnostics:
        report["diagnostics"] = run_diagnostics(model, tokenizer, args.device)
    if args.probes:
        report["generation_probes"] = run_generation_probes(model, tokenizer, args.device)
    if args.lm_eval_tasks:
        from ticker.evaluation.lm_eval_adapter import run_lm_eval
        try:
            report["lm_eval"] = run_lm_eval(
                model, tokenizer, tasks=args.lm_eval_tasks, limit=args.lm_eval_limit,
                device=args.device, batch_size=args.lm_eval_batch_size,
            )
        except Exception as exc:
            report["lm_eval_error"] = repr(exc)
            print(f"lm_eval error (non-fatal): {exc}", file=sys.stderr)
    out = Path(args.out) if args.out else (
        Path("audit") / f"eval_{Path(args.checkpoint).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("diagnostics", "generation_probes", "lm_eval")}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
