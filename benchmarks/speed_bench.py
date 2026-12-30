"""Isolated T4 speed benchmark for Ticker training levers.

Runs the exact GPT + Muon + DDP + autocast training-step shape on synthetic
tokens (no token cache needed) so candidate speed changes can be A/B measured
before touching a long training run. Works with torchrun --nproc_per_node=2 or
single-process. Also provides ``--verify`` for loss/gradient equivalence checks.

Example:
  torchrun --standalone --nproc_per_node=2 speed_bench.py \
      --label baseline --batch-size 16 --grad-accum 4 --measure-steps 8

  python speed_bench.py --verify --fused-qkv --fused-gate-up \
      --liger-chunk-mem-const 128 --liger-accum-dtype fp16
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.join(ROOT, "training"))

import torch
import torch.distributed as dist
import torch.nn as nn

import config as cfg
import model as model_mod


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="run")
    p.add_argument("--batch-size", type=int, default=cfg.PRETRAIN_1024_BATCH_SIZE)
    p.add_argument("--grad-accum", type=int, default=cfg.GRAD_ACCUM)
    p.add_argument("--seq", type=int, default=cfg.BLOCK_SIZE)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--measure-steps", type=int, default=8)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile-mode", default="")
    p.add_argument("--force-big-gpu", action="store_true",
                   help="Treat T4 as a big GPU so Inductor max-autotune GEMM templates run")
    p.add_argument("--bucket-cap-mb", type=int, default=50)
    p.add_argument("--ce-backend", default="auto",
                   choices=("auto", "liger_flce", "cut_cross_entropy", "chunked_fallback"))
    p.add_argument("--profile", action="store_true")
    p.add_argument("--allow-fp16-accum", action="store_true")
    p.add_argument("--fused-qkv", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--fused-gate-up", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cache-ce-cast", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--liger-chunk-mem-const", type=int, default=None)
    p.add_argument("--liger-accum-dtype", default=None, choices=("fp32", "fp16", "none"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--verify-batch", type=int, default=4)
    p.add_argument("--verify-seq", type=int, default=1024)
    p.add_argument("--verify-ga", type=int, default=2)
    return p.parse_args(argv)


def _speed_overrides(args, include_env_defaults=False):
    out = {}
    for key, attr in (
        ("fused_qkv", "fused_qkv"),
        ("fused_gate_up", "fused_gate_up"),
        ("cache_ce_cast", "cache_ce_cast"),
    ):
        value = getattr(args, attr)
        if value is not None:
            out[key] = value
    if args.liger_chunk_mem_const is not None:
        out["liger_chunk_mem_const"] = args.liger_chunk_mem_const
    if args.liger_accum_dtype is not None:
        out["liger_accum_dtype"] = args.liger_accum_dtype
    return out


def _effective_flags():
    return {
        "fused_qkv": bool(model_mod.FUSED_QKV),
        "fused_gate_up": bool(model_mod.FUSED_GATE_UP),
        "cache_ce_cast": bool(model_mod.CACHE_CE_CAST),
        "liger_chunk_mem_const": int(model_mod.LIGER_CHUNK_MEM_CONST),
        "liger_accum_dtype": str(model_mod.LIGER_ACCUM_DTYPE).replace("torch.", ""),
    }


def setup_dist(verify=False):
    world = 1 if verify else int(os.environ.get("WORLD_SIZE", "1"))
    rank = 0 if verify else int(os.environ.get("RANK", "0"))
    local_rank = 0 if verify else int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world, device


def _configure_cuda(device, args):
    if device.type != "cuda":
        return torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    if args.allow_fp16_accum and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    cc_major = torch.cuda.get_device_capability(device)[0]
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    # Match trainer.py: T4 must use fp16 (bf16 is emulated and slow/OOM).
    if cc_major < 8:
        amp_dtype = torch.float16
    return amp_dtype


def _select_ce(device, amp_dtype, rank, args):
    if device.type != "cuda":
        return "cpu"
    model_mod.probe_fused_ce(device, amp_dtype)
    backend = model_mod.ce_backend_name()
    if args.ce_backend != "auto":
        model_mod.CE_BACKEND.select(args.ce_backend)
        backend = model_mod.ce_backend_name()
    if rank == 0:
        print("fused CE backend:", backend, flush=True)
        for note in model_mod.ce_probe_notes():
            print("  CE probe:", note, flush=True)
    return backend


def _make_optimizer(raw, device):
    return raw.configure_optimizers(
        weight_decay=cfg.WEIGHT_DECAY,
        learning_rate=cfg.PRETRAIN_CONT_LR,
        betas=(0.9, 0.95),
        device_type=device.type,
        optimizer=cfg.OPTIMIZER,
        muon_lr=cfg.PRETRAIN_CONT_MUON_LR,
        muon_momentum=cfg.MUON_MOMENTUM,
    )


def force_big_gpu():
    """Bypass Inductor's >=68 SM gate so T4 max-autotune GEMM templates run."""
    patched = []
    try:
        import torch._inductor.utils as ind_utils
        ind_utils.is_big_gpu = lambda *a, **k: True
        patched.append("torch._inductor.utils")
    except Exception:
        pass
    for name in ("torch._inductor.kernel.mm", "torch._inductor.kernel.mm_common"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "is_big_gpu"):
            mod.is_big_gpu = lambda *a, **k: True
            patched.append(name)
    return patched


def _build_training(rank, local_rank, world, device, amp_dtype, args):
    torch.manual_seed(cfg.SEED + rank * 1013)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.SEED + rank * 1013)
    M = cfg.model_config(max_seq=args.seq)
    raw = model_mod.GPT(**M).to(device)
    if device.type == "cuda":
        raw.residual_dtype = amp_dtype
    train_model = raw
    if args.force_big_gpu:
        patched = force_big_gpu()
        if rank == 0:
            print("force_big_gpu patched:", patched, flush=True)
    if not args.no_compile:
        try:
            torch._dynamo.config.suppress_errors = True
            kwargs = {}
            if args.compile_mode:
                kwargs["mode"] = args.compile_mode
            train_model = torch.compile(raw, **kwargs)
            if rank == 0:
                print("torch.compile enabled", args.compile_mode or "default", flush=True)
        except Exception as exc:
            train_model = raw
            if rank == 0:
                print("torch.compile failed, disabled:", exc, flush=True)
    if world > 1:
        ddp = nn.parallel.DistributedDataParallel(
            train_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=args.bucket_cap_mb,
        )
    else:
        ddp = train_model
    opt = _make_optimizer(raw, device)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )
    return raw, ddp, opt, scaler, M


def _make_batches(args, device, rank):
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.SEED + 9001 + rank * 1013)
    tokens = torch.randint(
        0, cfg.VOCAB_SIZE, (args.grad_accum, args.batch_size, args.seq + 1),
        device=device, generator=gen,
    )
    return [(tokens[i, :, :-1], tokens[i, :, 1:]) for i in range(args.grad_accum)]


def _train_step(ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device):
    empty_ctx = contextlib.nullcontext
    ddp.train()
    opt.zero_grad(set_to_none=True)
    model_mod.reset_ce_weight_cache()
    accum_loss = torch.zeros((), device=device)
    step_t0 = time.time()
    for micro, (x, y) in enumerate(batches):
        ctx = ddp.no_sync() if (world > 1 and micro < len(batches) - 1) else empty_ctx()
        with ctx:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                _, loss, _ = ddp(x, y, loss_mask=None, doc_ids=None, return_logits=False)
                loss_raw = loss.mean()
                loss = loss_raw / len(batches)
            scaler.scale(loss).backward()
        accum_loss = accum_loss + loss_raw.detach()
    if use_cuda and scaler.is_enabled():
        scaler.unscale_(opt)
    grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.GRAD_CLIP)
    if use_cuda and scaler.is_enabled():
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    train_loss = float((accum_loss / len(batches)).item())
    step_time = time.time() - step_t0
    return step_time, train_loss, float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _profile_one(args, ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device, is_main):
    try:
        if not is_main:
            _train_step(ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device)
            return
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            _train_step(ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device)
        if use_cuda:
            torch.cuda.synchronize()
        for sort_key in ("self_cuda_time_total", "self_device_time_total"):
            try:
                print(prof.key_averages().table(sort_by=sort_key, row_limit=28), flush=True)
                break
            except Exception:
                continue
    except Exception as exc:
        if is_main:
            print("profiler failed:", exc, flush=True)


def run_benchmark(args):
    rank, local_rank, world, device = setup_dist(False)
    is_main = rank == 0
    use_cuda = device.type == "cuda"
    torch.manual_seed(cfg.SEED + rank * 1013)
    if use_cuda:
        torch.cuda.manual_seed_all(cfg.SEED + rank * 1013)
    model_mod.configure_speed(_speed_overrides(args))
    amp_dtype = _configure_cuda(device, args)
    ce_backend = _select_ce(device, amp_dtype, rank, args)
    raw, ddp, opt, scaler, M = _build_training(rank, local_rank, world, device, amp_dtype, args)
    batches = _make_batches(args, device, rank)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq * world

    if is_main:
        print(
            f"SPEED_BENCH start label={args.label} torch={torch.__version__} "
            f"gpus={world} batch={args.batch_size} ga={args.grad_accum} seq={args.seq} "
            f"tokens/step={tokens_per_step} flags={_effective_flags()} "
            f"compile={not args.no_compile} mode={args.compile_mode or 'default'} "
            f"ce={ce_backend} bucket_mb={args.bucket_cap_mb}",
            flush=True,
        )
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(local_rank)
    compile_step_time = None
    for i in range(max(0, args.warmup_steps)):
        t, loss, gn = _train_step(ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device)
        if i == 0:
            compile_step_time = t
        if is_main:
            print(
                f"[warmup {i + 1}/{args.warmup_steps}] step_time={t:.3f}s "
                f"tok/s={tokens_per_step / max(t, 1e-9):.0f} loss={loss:.4f} gnorm={gn:.2f}",
                flush=True,
            )
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(local_rank)
        torch.cuda.reset_accumulated_memory_stats(local_rank)
    times = []
    losses = []
    for i in range(max(1, args.measure_steps)):
        t, loss, gn = _train_step(ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device)
        times.append(float(t))
        losses.append(float(loss))
        if is_main:
            print(
                f"[measure {i + 1}/{args.measure_steps}] step_time={t:.3f}s "
                f"tok/s={tokens_per_step / max(t, 1e-9):.0f} loss={loss:.4f} gnorm={gn:.2f}",
                flush=True,
            )
    if args.profile:
        _profile_one(args, ddp, raw, opt, scaler, batches, amp_dtype, use_cuda, world, device, is_main)

    peak_alloc = 0.0
    peak_reserved = 0.0
    if use_cuda:
        peak_alloc = float(torch.cuda.max_memory_allocated(local_rank) / 1e9)
        peak_reserved = float(torch.cuda.max_memory_reserved(local_rank) / 1e9)
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, (peak_alloc, peak_reserved))
            vals = [v for v in gathered if v is not None]
            peak_alloc = max(v[0] for v in vals)
            peak_reserved = max(v[1] for v in vals)
    sorted_times = sorted(times)
    median_time = _quantile(sorted_times, 0.5)
    result = {
        "kind": "SPEED_BENCH_RESULT",
        "label": args.label,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(local_rank) if use_cuda else "cpu",
        "world": world,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq": args.seq,
        "tokens_per_step": tokens_per_step,
        "flags": _effective_flags(),
        "compile": not args.no_compile,
        "compile_mode": args.compile_mode or ("default" if not args.no_compile else "off"),
        "force_big_gpu": bool(args.force_big_gpu),
        "ce_backend": ce_backend,
        "bucket_cap_mb": args.bucket_cap_mb,
        "allow_fp16_accum": bool(args.allow_fp16_accum),
        "compile_step_time": compile_step_time,
        "times": times,
        "median_step_time": median_time,
        "mean_step_time": sum(times) / len(times),
        "min_step_time": min(times),
        "max_step_time": max(times),
        "p05_step_time": _quantile(sorted_times, 0.05),
        "p95_step_time": _quantile(sorted_times, 0.95),
        "median_tokens_per_sec": tokens_per_step / max(median_time, 1e-9),
        "mean_tokens_per_sec": tokens_per_step / max(sum(times) / len(times), 1e-9),
        "peak_alloc_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "loss_last": losses[-1],
    }
    if is_main:
        print("SPEED_BENCH_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return result


def run_verify(args):
    rank, local_rank, world, device = setup_dist(True)
    use_cuda = device.type == "cuda"
    amp_dtype = _configure_cuda(device, args)
    ce_backend = _select_ce(device, amp_dtype, rank, args)
    torch.manual_seed(cfg.SEED)
    if use_cuda:
        torch.cuda.manual_seed_all(cfg.SEED)
    M = cfg.model_config(max_seq=args.verify_seq)
    base_raw = model_mod.GPT(**M).to(device)
    if use_cuda:
        base_raw.residual_dtype = amp_dtype
    base_state = {k: v.detach().clone() for k, v in base_raw.state_dict().items()}
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.SEED + 77)
    tokens = torch.randint(
        0, cfg.VOCAB_SIZE, (args.verify_ga, args.verify_batch, args.verify_seq + 1),
        device=device, generator=gen,
    )
    base_cfg = {
        "fused_qkv": False,
        "fused_gate_up": False,
        "cache_ce_cast": False,
        "liger_chunk_mem_const": 16,
        "liger_accum_dtype": "fp32",
    }
    cand_cfg = dict(base_cfg)
    cand_cfg.update(_speed_overrides(args))

    def one_run(speed_cfg, backend):
        model_mod.configure_speed(speed_cfg)
        model_mod.CE_BACKEND.select(backend)
        raw = model_mod.GPT(**M).to(device)
        raw.load_state_dict(base_state)
        if use_cuda:
            raw.residual_dtype = amp_dtype
        opt = _make_optimizer(raw, device)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=(use_cuda and amp_dtype == torch.float16)
        )
        opt.zero_grad(set_to_none=True)
        model_mod.reset_ce_weight_cache()
        accum = torch.zeros((), device=device)
        for micro in range(args.verify_ga):
            x = tokens[micro, :, :-1]
            y = tokens[micro, :, 1:]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                _, loss, _ = raw(x, y, loss_mask=None, doc_ids=None, return_logits=False)
                loss_raw = loss.mean()
                loss = loss_raw / args.verify_ga
            scaler.scale(loss).backward()
            accum = accum + loss_raw.detach()
        if use_cuda and scaler.is_enabled():
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.GRAD_CLIP)
        if use_cuda and scaler.is_enabled():
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        loss_val = float((accum / args.verify_ga).item())
        grads = {
            name: p.grad.detach().float().clone()
            for name, p in raw.named_parameters() if p.grad is not None
        }
        params = {
            name: p.detach().float().clone()
            for name, p in raw.named_parameters()
        }
        return loss_val, grads, params

    target_backend = args.ce_backend if args.ce_backend != "auto" else ce_backend
    base_loss, base_grads, base_params = one_run(base_cfg, ce_backend)
    cand_loss, cand_grads, cand_params = one_run(cand_cfg, target_backend)
    diff_sq = 0.0
    base_sq = 0.0
    max_abs = 0.0
    worst_name = ""
    worst_rel = 0.0
    for name, ref in base_grads.items():
        got = cand_grads.get(name)
        if got is None:
            raise RuntimeError(f"missing gradient for {name}")
        d = got - ref
        diff_sq += float(d.pow(2).sum().item())
        base_sq += float(ref.pow(2).sum().item())
        local_max = float(d.abs().max().item())
        if local_max > max_abs:
            max_abs = local_max
        local_rel = float(d.norm().item() / (ref.norm().item() + 1e-12))
        if local_rel > worst_rel:
            worst_rel = local_rel
            worst_name = name
    param_diff_sq = 0.0
    param_base_sq = 0.0
    for name, ref in base_params.items():
        got = cand_params[name]
        param_diff_sq += float((got - ref).pow(2).sum().item())
        param_base_sq += float(ref.pow(2).sum().item())
    result = {
        "kind": "VERIFY_RESULT",
        "batch": args.verify_batch,
        "seq": args.verify_seq,
        "grad_accum": args.verify_ga,
        "base_ce_backend": ce_backend,
        "cand_ce_backend": target_backend,
        "base_cfg": base_cfg,
        "cand_cfg": cand_cfg,
        "loss_base": base_loss,
        "loss_cand": cand_loss,
        "loss_abs_diff": abs(cand_loss - base_loss),
        "grad_rel_l2": math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1e-12),
        "grad_max_abs_diff": max_abs,
        "grad_worst_param": worst_name,
        "grad_worst_param_rel": worst_rel,
        "param_rel_l2_after_step": math.sqrt(param_diff_sq) / max(math.sqrt(param_base_sq), 1e-12),
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "torch": torch.__version__,
    }
    print("VERIFY_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
    model_mod.configure_speed(base_cfg)
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.verify:
        run_verify(args)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
