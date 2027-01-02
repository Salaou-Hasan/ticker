"""Verify a packaged release loads cleanly and generates deterministically."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--checkpoint", default="checkpoints/base.pt")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    release = Path(args.release).resolve()
    if (release / "src").exists():
        sys.path.insert(0, str(release / "src"))
    import torch
    from ticker.inference.generate import generate, load_model_for_inference

    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    model, tokenizer, payload = load_model_for_inference(
        release / args.checkpoint, device=args.device, tokenizer_dir=release / "tokenizer")
    assert tokenizer is not None, "tokenizer missing from release"
    params = sum(p.numel() for p in model.parameters())
    assert params == 151_026_432, f"unexpected parameter count {params}"
    expected_hash = payload.get("extra", {}).get("tokenizer_sha256")
    assert not expected_hash or tokenizer.meta.get("tokenizer_sha256") == expected_hash
    ids = tokenizer.encode(args.prompt)
    out1 = generate(model, ids, max_new_tokens=args.max_new_tokens, temperature=0.0,
                    device=args.device)
    out2 = generate(model, ids, max_new_tokens=args.max_new_tokens, temperature=0.0,
                    device=args.device)
    assert out1 == out2, "deterministic greedy generation mismatch"
    text = tokenizer.decode(out1, skip_special_tokens=False)
    report = {
        "release": str(release),
        "parameters": params,
        "tokens_applied": payload.get("tokens_applied"),
        "global_step": payload.get("global_step"),
        "tokenizer_sha256": tokenizer.meta.get("tokenizer_sha256"),
        "prompt": args.prompt,
        "greedy_output": text,
        "generated_ids": out1,
        "manifest_present": bool(manifest),
        "ok": True,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
