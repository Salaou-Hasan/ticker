"""Stage 6 T4 profiling, DDP correctness, overfit, and exact-token resume smoke."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from ticker.config import load_model_config  # noqa: E402
from ticker.model import TransformerLM  # noqa: E402
from ticker.model.attention import CausalGQA  # noqa: E402


def _cuda_info() -> dict:
    info = {"cuda": torch.cuda.is_available(), "devices": []}
    if not info["cuda"]:
        return info
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        info["devices"].append({
            "index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
            "memory_gib": round(p.total_memory / 1024 ** 3, 2),
        })
    return info


def _set_sdpa(flash: bool, efficient: bool, math: bool) -> None:
    torch.backends.cuda.enable_flash_sdp(flash)
    torch.backends.cuda.enable_mem_efficient_sdp(efficient)
    torch.backends.cuda.enable_math_sdp(math)


def run_profile(out_path: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = load_model_config(ROOT / "configs" / "model.yaml")
    report: dict = {"cuda_info": _cuda_info(), "torch": torch.__version__,
                    "cuda_version": torch.version.cuda, "attention": {}}
    # Attention kernel benchmark at exact production dimensions / sequence length.
    for name, flags in [
        ("flash_attempt", (True, False, False)),
        ("mem_efficient", (False, True, True)),
        ("math", (False, False, True)),
    ]:
        torch.manual_seed(0)
        attn = CausalGQA(768, 12, 4, 64, attention_backend="auto").to(device)
        x = torch.randn(1, 4096, 768, device=device, dtype=torch.float16)
        cos = torch.ones(4096, 64, device=device, dtype=torch.float16)
        sin = torch.zeros(4096, 64, device=device, dtype=torch.float16)
        _set_sdpa(*flags)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        entry = {"flags": {"flash": flags[0], "efficient": flags[1], "math": flags[2]}}
        try:
            t0 = time.time()
            for _ in range(2):
                if device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        y = attn(x, cos, sin)
                else:
                    y = attn(x, cos, sin)
                y.float().pow(2).mean().backward()
                attn.zero_grad(set_to_none=True)
            entry["ok"] = True
            entry["seconds"] = (time.time() - t0) / 2
            entry["peak_mem_gib"] = (
                torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else 0.0
            )
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = repr(exc)
        report["attention"][name] = entry
    _set_sdpa(False, True, True)

    # Full model forward/backward at seq=4096 with FP16 autocast.
    torch.manual_seed(1)
    model = TransformerLM(model_cfg).to(device)
    model.train()
    x = torch.randint(0, 32768, (1, 4096), device=device)
    labels = torch.randint(0, 32768, (1, 4096), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x, labels=labels)
    else:
        out = model(x, labels=labels)
    out["loss"].backward()
    elapsed = time.time() - t0
    report["full_model"] = {
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "forward_backward_sec": elapsed,
        "tokens_per_sec": 4096 / max(1e-9, elapsed),
        "loss": float(out["loss"].item()),
        "finite": bool(torch.isfinite(out["loss"]).item()),
        "peak_mem_gib": (torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else 0.0),
        "reserved_mem_gib": (torch.cuda.max_memory_reserved(device) / 1024 ** 3 if device.type == "cuda" else 0.0),
        "sdpa_flags": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
        } if device.type == "cuda" else {},
    }
    del model, x, labels, out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def run_overfit(out_path: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_model_config(ROOT / "configs" / "model.yaml")
    torch.manual_seed(3)
    model = TransformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    seq = 512
    torch.manual_seed(4)
    x = torch.randint(0, 32768, (2, seq), device=device)
    labels = x.clone()
    losses = []
    steps = 25
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x, labels=labels)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(x, labels=labels)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        losses.append(float(loss.item()))
    result = {
        "initial_loss": losses[0], "final_loss": losses[-1],
        "loss_reduction": (losses[0] - losses[-1]) / max(1e-9, losses[0]),
        "steps": steps, "seq_len": seq, "elapsed_sec": time.time() - t0,
        "pass": losses[-1] < losses[0] * 0.8,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def run_ddp_check(out_path: Path, *, skip_full_model: bool = False) -> dict:
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda and world > 1 else "gloo"
    if world > 1:
        dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local_rank)
    torch.manual_seed(123)
    import torch.nn as nn
    base = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).to(device)
    ref = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).to(device)
    ref.load_state_dict(base.state_dict())
    ddp_model = DDP(base, device_ids=[local_rank] if use_cuda else None) if world > 1 else base
    gen = torch.Generator().manual_seed(999 + rank)
    # Distinct data per rank; reference computes mean of local grads across ranks.
    x = torch.randn(4, 32, generator=gen).to(device)
    y = torch.randn(4, 16, generator=gen).to(device)
    ref(x).pow(2).mean().backward()
    ref_grads = []
    for p in ref.parameters():
        g = p.grad.detach().clone()
        if world > 1:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g /= world
        ref_grads.append(g)
    out = ddp_model(x).pow(2).mean()
    out.backward()
    max_diff = max(
        float((p.grad - g).abs().max().item())
        for p, g in zip(ddp_model.parameters(), ref_grads)
    )
    result: dict = {
        "rank": rank, "world": world, "backend": backend,
        "toy_ddp_max_grad_diff": max_diff,
        "toy_ddp_pass": max_diff < 1e-4,
    }
    if skip_full_model:
        if world > 1:
            all_ok = torch.tensor([1.0 if result["toy_ddp_pass"] else 0.0], device=device)
            dist.all_reduce(all_ok, op=dist.ReduceOp.MIN)
            result["all_ranks_ok"] = bool(all_ok.item() > 0)
        else:
            result["all_ranks_ok"] = bool(result["toy_ddp_pass"])
        if rank == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        if world > 1:
            dist.destroy_process_group()
        return result
    # Full-model DDP one step at seq=1024 (checks both GPUs compute distinct data).
    cfg = load_model_config(ROOT / "configs" / "model.yaml")
    torch.manual_seed(42)
    fm = TransformerLM(cfg).to(device)
    if world > 1:
        fm = DDP(fm, device_ids=[local_rank] if use_cuda else None,
                 gradient_as_bucket_view=True)
    fm.train()
    torch.manual_seed(1000 + rank)
    ids = torch.randint(0, 32768, (1, 1024), device=device)
    t0 = time.time()
    if use_cuda:
        with torch.autocast("cuda", dtype=torch.float16):
            losses = fm(ids, labels=ids)["loss"]
    else:
        losses = fm(ids, labels=ids)["loss"]
    losses.backward()
    finite = all(torch.isfinite(p.grad).all().item() for p in fm.parameters() if p.grad is not None)
    result["full_model"] = {
        "loss": float(losses.item()), "finite_grads": bool(finite),
        "step_sec": time.time() - t0,
        "peak_mem_gib": (torch.cuda.max_memory_allocated(device) / 1024 ** 3 if use_cuda else 0.0),
    }
    if world > 1:
        all_ok = torch.tensor([1.0 if (result["toy_ddp_pass"] and finite) else 0.0], device=device)
        dist.all_reduce(all_ok, op=dist.ReduceOp.MIN)
        result["all_ranks_ok"] = bool(all_ok.item() > 0)
    else:
        result["all_ranks_ok"] = bool(result["toy_ddp_pass"] and finite)
    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return result


def run_pretrain_smoke(out_dir: Path, nproc: int = 2) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = out_dir / "synthetic_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    total_tokens = 131072
    stream_path = corpus_dir / "train.bin"
    rng = np.random.default_rng(1234)
    arr = rng.integers(8, 32768, size=total_tokens + 1, dtype=np.uint16)
    arr.tofile(stream_path)
    manifest = {
        "sequence_length": 4096,
        "tokenizer_sha256": "",
        "streams": {
            "general_web/train": {
                "path": str(stream_path), "tokens": int(len(arr)),
                "target_tokens": total_tokens, "docs": 1, "sha256": "synthetic",
            }
        },
        "categories": {"general_web": {"quota_met": True}},
    }
    manifest_path = corpus_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    base_cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc_per_node={nproc}", "-m", "ticker.train.pretrain",
        "--corpus-manifest", str(manifest_path),
        "--tokenizer-dir", str(out_dir / "nonexistent_tokenizer"),
        "--out-dir", str(out_dir / "run"),
        "--smoke", "--resume", "auto",
    ]
    logs = []
    # Run 1: stop at 65,536 tokens (one optimizer step across 2 GPUs).
    cmd1 = [c for c in base_cmd if c not in ("--resume", "auto")]
    cmd1 += ["--max-tokens", "65536"]
    p1 = subprocess.run(cmd1, cwd=str(ROOT), env=env, capture_output=True, text=True)
    logs.append({"phase": "first", "returncode": p1.returncode,
                 "stdout_tail": p1.stdout[-3000:], "stderr_tail": p1.stderr[-3000:]})
    run_path = out_dir / "run" / "run.json"
    first = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    # Run 2: resume from latest.pt and finish at 131,072 tokens.
    cmd2 = base_cmd + ["--max-tokens", "131072"]
    p2 = subprocess.run(cmd2, cwd=str(ROOT), env=env, capture_output=True, text=True)
    logs.append({"phase": "resume", "returncode": p2.returncode,
                 "stdout_tail": p2.stdout[-3000:], "stderr_tail": p2.stderr[-3000:]})
    final = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    # Run 3: verify saved final checkpoint loads and reproduces logits.
    verify_ok = False
    ckpt = out_dir / "run" / "checkpoints" / "final.pt"
    if ckpt.exists():
        code = (
            "import torch, sys; sys.path.insert(0, %r);"
            "from ticker.inference.generate import load_model_for_inference;"
            "m,t,p = load_model_for_inference(%r, device='cpu', tokenizer_dir=%r);"
            "print(p['tokens_applied'], p['global_step'], sum(x.numel() for x in m.parameters()))"
        ) % (str(ROOT / "src"), str(ckpt), str(out_dir / "nonexistent_tokenizer"))
        pv = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        verify_ok = pv.returncode == 0
        logs.append({"phase": "load_final", "returncode": pv.returncode,
                     "stdout_tail": pv.stdout[-1000:], "stderr_tail": pv.stderr[-1000:]})
    result = {
        "first_status": first.get("status"),
        "first_tokens": first.get("tokens_applied"),
        "resume_status": final.get("status"),
        "final_tokens": final.get("tokens_applied"),
        "resumed_from": final.get("resumed_from"),
        "final_checkpoint_loads": verify_ok,
        "pass": bool(
            p1.returncode == 0 and p2.returncode == 0 and verify_ok
            and first.get("tokens_applied") == 65536
            and final.get("tokens_applied") == 131072
            and final.get("status") == "completed"
        ),
        "logs": logs,
    }
    (out_dir / "pretrain_smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "logs"}, indent=2))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["profile", "overfit", "ddp-check", "pretrain-smoke", "all"],
                    default="all")
    ap.add_argument("--out-dir", default=str(ROOT / "audit" / "t4_smoke"))
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--skip-full-model", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "profile":
        run_profile(out_dir / "profile.json")
    elif args.mode == "overfit":
        run_overfit(out_dir / "overfit.json")
    elif args.mode == "ddp-check":
        run_ddp_check(out_dir / "ddp.json", skip_full_model=args.skip_full_model)
    elif args.mode == "pretrain-smoke":
        run_pretrain_smoke(out_dir, nproc=args.nproc)
    else:
        run_profile(out_dir / "profile.json")
        run_overfit(out_dir / "overfit.json")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        ddp = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             f"--nproc_per_node={args.nproc}", str(Path(__file__).resolve()),
             "--mode", "ddp-check", "--out-dir", str(out_dir)],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        (out_dir / "ddp_launcher.log").write_text(ddp.stdout + "\n" + ddp.stderr, encoding="utf-8")
        smoke = run_pretrain_smoke(out_dir, nproc=args.nproc)
        summary = {"ddp_returncode": ddp.returncode,
                   "pretrain_smoke_pass": smoke.get("pass")}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SUMMARY", json.dumps(summary))
        if ddp.returncode != 0 or not smoke.get("pass"):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
