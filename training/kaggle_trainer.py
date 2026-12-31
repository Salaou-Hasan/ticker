# Ticker trainer — launched by torchrun from the Kaggle notebook (T4 x2).
# Supports two-stage training (pretrain -> sft), sharded uint16 token caches,
# document-aware causal masking + RoPE reset, epoch-based shuffled sampling,
# async CPU->GPU prefetching, deterministic/domain validation, and live eval samples.
import contextlib
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from checkpoint_store import (
    AsyncCheckpointSaver,
    atomic_json,
    atomic_torch_save,
    build_checkpoint,
    load_init_weights,
    load_resume,
    stripped_state,
    to_cpu,
)
from data_plan import DataPlan, MicrobatchLossAccumulator
from eval_runner import load_eval_tokenizer, run_eval


def load_config():
    path = os.environ.get("TRAIN_CONFIG", "/kaggle/working/train_config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def setup_dist():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    force = os.environ.get("TRAIN_DEVICE", "").lower()
    if force == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world, device


def main():
    CFG = load_config()
    M = dict(CFG["model"])
    rank, local_rank, world, device = setup_dist()
    is_main = rank == 0
    use_cuda = device.type == "cuda"

    work_dir = CFG["work_dir"]
    data_dir = CFG.get("data_dir", work_dir)
    os.makedirs(work_dir, exist_ok=True)
    sys.path.insert(0, work_dir)

    import model as model_mod
    from model import GPT, probe_fused_ce, ce_backend_name, ce_probe_notes
    model_mod.configure_speed(CFG)
    from evaluation import git_sha
    from telemetry import build_run_payload, sanitize_json

    stage = CFG.get("stage", "pretrain")
    loss_mode = CFG.get("loss_mode", "assistant_only" if stage == "sft" else "all_tokens")
    tokenizer_version = CFG.get("tokenizer_version", "1.1.0")
    checkpoint_version = CFG.get("checkpoint_version", "3.0.0")
    use_doc_mask = bool(CFG.get("use_doc_mask", False))
    doc_boundary_id = CFG.get("doc_boundary_id", 50260) if use_doc_mask else None
    need_mask = loss_mode == "assistant_only"
    eval_samples_enabled = bool(CFG.get("eval_samples", False))
    eval_samples_interval = int(CFG.get("eval_samples_interval", CFG.get("save_interval", CFG["eval_interval"])))
    eval_samples_limit = CFG.get("eval_samples_limit", 4)
    seed = int(CFG["seed"])
    run_git_sha = CFG.get("git_sha") or git_sha()
    run_id = CFG.get("run_id") or os.environ.get("TICKER_RUN_ID") or str(CFG.get("model_version") or CFG.get("model_name") or "run")

    torch.manual_seed(seed + rank * 1013)
    ce_backend = "cpu"
    if use_cuda:
        torch.cuda.manual_seed_all(seed + rank * 1013)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        # Only use bf16 on native Ampere+ hardware. Newer PyTorch versions report
        # is_bf16_supported() == True on T4 via fp32 emulation, which is much
        # slower and blows up memory (caused CUDA OOM in v17).
        cc_major = torch.cuda.get_device_capability(device)[0]
        amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        probe_fused_ce(device, amp_dtype)
        ce_backend = ce_backend_name()
        if is_main:
            print("amp dtype:", amp_dtype, flush=True)
            print("fused CE backend:", ce_backend, flush=True)
            for note in ce_probe_notes():
                print("  CE probe:", note, flush=True)
    else:
        amp_dtype = torch.float16

    block = int(M["max_seq"])
    batch = int(CFG["batch_size"])
    grad_accum = int(CFG["grad_accum"])
    max_steps = int(CFG["max_steps"])
    eval_interval = int(CFG["eval_interval"])
    save_interval = int(CFG["save_interval"])
    grad_clip = float(CFG["grad_clip"])
    base_lr = float(CFG["lr"])
    min_lr = float(CFG["min_lr"])
    warmup = int(CFG["warmup_steps"])
    eval_batches = int(CFG["eval_batches"])
    weight_decay = float(CFG.get("weight_decay", 0.1))
    bench_steps = int(CFG.get("benchmark_steps") or os.environ.get("BENCH_STEPS") or 0)
    benchmark = bench_steps > 0
    if benchmark:
        max_steps = min(max_steps, bench_steps)
        eval_interval = max_steps + 1
        save_interval = max_steps + 1

    metrics_file = os.path.join(work_dir, CFG.get("metrics_file", "metrics.json"))
    latest_path = os.path.join(work_dir, CFG.get("latest_file") or "latest.pt")
    best_path = os.path.join(work_dir, CFG.get("best_file") or "best.pt")
    final_path = os.path.join(work_dir, CFG.get("final_file") or "final.pt")
    model_name = CFG.get("model_name", "Ticker")
    model_version = CFG.get("model_version")

    tokenizer_fp = None
    eval_tok = None
    if eval_samples_enabled:
        eval_tok, tokenizer_fp = load_eval_tokenizer()
        if eval_tok is None:
            eval_samples_enabled = False
            if is_main:
                print("eval_samples disabled (tokenizer load failed)", flush=True)

    raw = GPT(**M).to(device)
    if use_cuda:
        raw.residual_dtype = amp_dtype
    n_params = raw.num_params()

    start_step = 1
    best_val = float("inf")
    history = []
    pending_opt_state = None
    pending_scaler_state = None
    resumed = False

    ck, resume_status = load_resume(latest_path, M, stage, tokenizer_version, loss_mode)
    if ck is not None:
        raw.load_state_dict(stripped_state(ck))
        pending_opt_state = ck.get("optimizer_state")
        pending_scaler_state = ck.get("scaler_state")
        start_step = int(ck.get("step", 0)) + 1
        best_val = float(ck.get("best_val", float("inf")))
        history = ck.get("history", []) or []
        resumed = True
        if is_main:
            print(f"[{stage}] resuming from step {start_step}", flush=True)
    elif resume_status == "incompatible" and is_main:
        print(f"[{stage}] latest checkpoint incompatible with this stage; starting from init", flush=True)

    if not resumed and CFG.get("init_from"):
        # Warm-start (continuation pretrain or SFT): load weights only, fresh optimizer/step.
        init_from = CFG["init_from"]
        if not os.path.exists(init_from):
            raise FileNotFoundError(f"[{stage}] init_from checkpoint not found: {init_from}")
        raw.load_state_dict(load_init_weights(init_from))
        if is_main:
            print(f"[{stage}] initialized weights from {init_from}", flush=True)

    train_model = raw
    if CFG.get("compile", False):
        try:
            torch._dynamo.config.suppress_errors = bool(CFG.get("compile_suppress_errors", True))
            compile_mode = CFG.get("compile_mode")
            compile_options = CFG.get("compile_options")
            if compile_mode and compile_options:
                train_model = torch.compile(raw, mode=compile_mode, options=compile_options)
            elif compile_mode:
                train_model = torch.compile(raw, mode=compile_mode)
            elif compile_options:
                train_model = torch.compile(raw, options=compile_options)
            else:
                train_model = torch.compile(raw)
            if is_main:
                print("torch.compile enabled", compile_mode or "default", compile_options or "", flush=True)
        except Exception as e:
            train_model = raw
            if is_main:
                print("torch.compile failed, disabled:", e, flush=True)

    if world > 1:
        ddp = nn.parallel.DistributedDataParallel(
            train_model,
            device_ids=[local_rank] if use_cuda else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=50,
        )
    else:
        ddp = train_model

    optimizer_name = str(CFG.get("optimizer", "muon")).lower()
    muon_lr = float(CFG.get("muon_lr", 0.02))
    muon_momentum = float(CFG.get("muon_momentum", 0.95))
    opt = raw.configure_optimizers(
        weight_decay=weight_decay,
        learning_rate=base_lr,
        betas=(0.9, 0.95),
        device_type=device.type,
        optimizer=optimizer_name,
        muon_lr=muon_lr,
        muon_momentum=muon_momentum,
    )
    if is_main:
        print("optimizer:", optimizer_name, flush=True)
    if pending_opt_state is not None:
        try:
            opt.load_state_dict(pending_opt_state)
        except Exception:
            pass
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))
    if pending_scaler_state is not None:
        try:
            scaler.load_state_dict(pending_scaler_state)
        except Exception:
            pass

    plan = DataPlan(
        CFG, data_dir, block, batch, eval_batches, seed, rank, world,
        stage, doc_boundary_id, need_mask, use_cuda,
    )
    dataset_tokens = plan.dataset_tokens
    dataset_fp = plan.dataset_fp
    train_ds, val_ds = plan.train_ds, plan.val_ds

    tokens_per_step = batch * grad_accum * block * world
    total_tokens = max_steps * tokens_per_step

    if use_cuda:
        gpu_name = torch.cuda.get_device_name(local_rank)
        gpu_label = f"{gpu_name} x{world}" if world > 1 else gpu_name
    else:
        gpu_label = "cpu"

    run_meta = {
        "model": model_name,
        "model_version": model_version,
        "run_id": run_id,
        "stage": stage,
        "n_params": n_params,
        "total_steps": max_steps,
        "n_tokens": dataset_tokens,
        "train_tokens": int(len(train_ds)),
        "val_tokens": int(len(val_ds)),
        "tokens_total": total_tokens,
        "grad_clip": grad_clip,
        "git_sha": run_git_sha,
        "dataset_fingerprint": dataset_fp,
        "tokenizer_fingerprint": tokenizer_fp,
        "gpu": gpu_label,
        "gpu_count": world,
        "ce_backend": ce_backend,
    }

    if is_main:
        print(
            f"Ticker [{stage}] | params {n_params / 1e6:.1f}M | dropout {M.get('dropout')} | "
            f"block {block} | qk_norm {M.get('qk_norm')} | doc_mask {use_doc_mask} | "
            f"gpus {world} | batch/step {tokens_per_step} tokens | "
            f"dataset {dataset_tokens / 1e6:.1f}M tokens | planned {total_tokens / 1e6:.1f}M tokens",
            flush=True,
        )
        print("LIVE_RUN " + json.dumps({
            "run_id": run_id,
            "model": model_name,
            "model_version": model_version,
            "stage": stage,
            "git_sha": run_git_sha,
            "dataset_fingerprint": dataset_fp,
        }, separators=(",", ":")), flush=True)
        print("LIVE_META " + json.dumps(run_meta, separators=(",", ":")), flush=True)

    def make_payload(status, step, metric, latest_samples=None):
        return build_run_payload(
            run_meta,
            history,
            best_val if best_val != float("inf") else None,
            latest_samples,
            latest=metric,
            status=status,
            step=step,
        )

    def base_ckpt(step):
        return build_checkpoint(
            raw,
            M,
            model_name=model_name,
            model_version=model_version,
            stage=stage,
            step=step,
            best_val=best_val,
            tokenizer_version=tokenizer_version,
            tokenizer_fingerprint=tokenizer_fp,
            dataset_fingerprint=dataset_fp,
            loss_mode=loss_mode,
            checkpoint_version=checkpoint_version,
            git_sha=run_git_sha,
        )

    empty_ctx = contextlib.nullcontext
    saver = AsyncCheckpointSaver()
    latest_samples = None
    last_gpu_mems = [0.0] * world
    last_gpu_mem = 0.0
    benchmark_stats = []

    try:
        for step in range(start_step, max_steps + 1):
            if step <= warmup:
                lr = base_lr * step / max(1, warmup)
            else:
                progress = (step - warmup) / max(1, max_steps - warmup)
                lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            for g in opt.param_groups:
                if g.get("muon"):
                    muon_base = float(g.get("initial_lr", float(CFG.get("muon_lr", 0.02))))
                    g["lr"] = muon_base * (lr / max(1e-12, base_lr))
                else:
                    g["lr"] = lr

            ddp.train()
            opt.zero_grad(set_to_none=True)
            model_mod.reset_ce_weight_cache()
            accum_loss = torch.zeros((), device=device)
            loss_accum = MicrobatchLossAccumulator()
            # Avoid per-step cuda.synchronize() stalls; time asynchronously between steps.
            step_t0 = time.time()

            for micro in range(grad_accum):
                global_micro = (step - 1) * grad_accum + micro
                x, y, mask, d, use_replay = plan.next_batch(
                    global_micro, device, use_cuda, need_mask
                )
                ctx = ddp.no_sync() if (world > 1 and micro < grad_accum - 1) else empty_ctx()
                with ctx:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        _, loss, _ = ddp(
                            x, y, loss_mask=mask, doc_ids=d, return_logits=False
                        )
                        loss_raw = loss.mean()
                        loss = loss_raw / grad_accum
                    scaler.scale(loss).backward()
                # Keep losses on device; one host read per step instead of one per microbatch.
                loss_val = loss_raw.detach()
                accum_loss = accum_loss + loss_val
                if use_replay:
                    loss_accum.add_replay(loss_val)
                else:
                    loss_accum.add_base(loss_val)

            if use_cuda:
                scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), grad_clip)
            if use_cuda:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

            is_eval = (step % eval_interval == 0 or (step == max_steps and not benchmark))
            # .item() synchronizes the stream; measure true end-to-end step time.
            train_loss = float((accum_loss / grad_accum).item())
            step_time = time.time() - step_t0
            tokens_seen = step * tokens_per_step
            if use_cuda and (step == start_step or step % 50 == 0 or is_eval):
                last_gpu_mem = float(torch.cuda.max_memory_allocated(local_rank) / 1e9)
                last_gpu_mems = [last_gpu_mem]
                if world > 1:
                    gathered = [None] * world
                    dist.all_gather_object(gathered, last_gpu_mem)
                    last_gpu_mems = [float(v) if v is not None else 0.0 for v in gathered]
            if plan.has_replay:
                train_chat_mean = loss_accum.base_mean()
                train_prose_mean = loss_accum.replay_mean()
                train_chat_loss = float(train_chat_mean.item()) if train_chat_mean is not None else None
                train_prose_loss = float(train_prose_mean.item()) if train_prose_mean is not None else None
            elif stage.startswith("pretrain"):
                train_chat_loss = None
                train_prose_loss = train_loss
            else:
                train_chat_loss = train_loss
                train_prose_loss = None
            metric = sanitize_json({
                "step": step,
                "train_loss": train_loss,
                "train_loss_chat": train_chat_loss,
                "train_loss_prose": train_prose_loss,
                "lr": float(lr),
                "grad_norm": float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm),
                "step_time": float(step_time),
                "tokens_per_sec": float(tokens_per_step / max(step_time, 1e-6)),
                "gpu_mem_gb": (max(last_gpu_mems) if last_gpu_mems else last_gpu_mem),
                "gpu_mem_gb_all": last_gpu_mems,
                "val_loss": None,
                "val_loss_chat": None,
                "val_loss_prose": None,
                "avg_repetition": None,
                "tokens_seen": int(tokens_seen),
                "tokens_remaining": int(max(0, total_tokens - tokens_seen)),
            })

            if is_eval:
                raw.eval()
                updates, new_samples, should_sample, avg_rep = run_eval(
                    raw,
                    plan,
                    CFG,
                    stage,
                    loss_mode,
                    device,
                    world,
                    use_cuda,
                    amp_dtype,
                    eval_tok,
                    eval_samples_enabled,
                    eval_samples_limit,
                    seed,
                    step,
                    max_steps,
                    eval_samples_interval,
                    is_main,
                )
                metric.update(updates)
                val_loss = updates["val_loss"]
                if is_main:
                    if should_sample:
                        latest_samples = new_samples
                        metric["avg_repetition"] = avg_rep
                        metric["samples_fresh"] = True
                    else:
                        metric["samples_fresh"] = False

                    prose_txt = ""
                    if metric.get("val_loss_prose") is not None:
                        prose_txt = f" | prose {metric['val_loss_prose']:.4f}"
                    gnorm = metric.get("grad_norm")
                    gnorm_txt = f"{gnorm:.2f}" if isinstance(gnorm, (int, float)) else "nan"
                    print(
                        f"[{stage}] step {step}/{max_steps} | train {train_loss:.4f} | val {val_loss:.4f}{prose_txt} | "
                        f"lr {lr:.2e} | gnorm {gnorm_txt} | "
                        f"{metric['tokens_per_sec']:.0f} tok/s | tokens {tokens_seen / 1e6:.1f}M",
                        flush=True,
                    )
                    if val_loss is not None and val_loss < best_val:
                        best_val = val_loss
                        saver.save(best_path, base_ckpt(step))
                        print(f"  saved {os.path.basename(best_path)}", flush=True)

            if is_main:
                live = dict(metric)
                live["best_val"] = float(best_val) if best_val != float("inf") else None
                # Attach only freshly generated samples to avoid stale-sample confusion.
                if metric.get("samples_fresh") and latest_samples is not None and metric["val_loss"] is not None:
                    live["samples"] = latest_samples
                print(
                    "LIVE_METRIC "
                    + json.dumps(sanitize_json(live), separators=(",", ":"), allow_nan=False),
                    flush=True,
                )
                if benchmark:
                    benchmark_stats.append((step_time, metric["tokens_per_sec"]))
                    print(
                        f"[bench] step {step} | {step_time:.3f}s | "
                        f"{metric['tokens_per_sec']:.0f} tok/s | ce {ce_backend}",
                        flush=True,
                    )
                else:
                    history.append(metric)
                should_save = (step % save_interval == 0 or (step == max_steps and not benchmark))
                should_flush_metrics = (
                    step == start_step
                    or step % 10 == 0
                    or step % eval_interval == 0
                    or should_save
                )
                if should_flush_metrics and not benchmark:
                    atomic_json(metrics_file, make_payload("training", step, metric, latest_samples=latest_samples))
                if should_save and not benchmark:
                    ckpt = base_ckpt(step)
                    ckpt["history"] = history
                    ckpt["optimizer_state"] = to_cpu(opt.state_dict())
                    ckpt["scaler_state"] = to_cpu(scaler.state_dict())
                    saver.save(latest_path, ckpt)

        if is_main:
            if benchmark and benchmark_stats:
                avg_time = sum(t for t, _ in benchmark_stats) / len(benchmark_stats)
                avg_tps = sum(v for _, v in benchmark_stats) / len(benchmark_stats)
                print(
                    f"[{stage}] benchmark: {len(benchmark_stats)} steps | avg step_time {avg_time:.3f}s | "
                    f"avg {avg_tps:.0f} tok/s | ce {ce_backend}",
                    flush=True,
                )
            metric = history[-1] if history else None
            if metric is not None and not benchmark:
                ckpt = base_ckpt(max_steps)
                ckpt["history"] = history
                saver.save(final_path, ckpt)
                atomic_json(metrics_file, make_payload("done", max_steps, metric, latest_samples=latest_samples))
                live = dict(metric)
                live["best_val"] = float(best_val) if best_val != float("inf") else None
                if latest_samples is not None:
                    live["samples"] = latest_samples
                print(
                    "LIVE_DONE "
                    + json.dumps(sanitize_json(live), separators=(",", ":"), allow_nan=False),
                    flush=True,
                )
            if not benchmark:
                print(f"[{stage}] training done, best val loss: {best_val}", flush=True)
            saver.wait()
    finally:
        plan.close()
        try:
            saver.wait()
        except Exception:
            pass

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
