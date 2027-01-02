"""Official 1.2B-token pretraining loop for Kaggle T4 x2 (DDP, FP16 AMP, token schedule)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import load_model_config, load_yaml, model_config_to_dict
from ..data.tokenized import PackedTokenDataset
from ..model import TransformerLM, parameter_breakdown
from .checkpoint import load_checkpoint, save_checkpoint
from .data_loader import ShuffledBlockSampler, collate_blocks
from .distributed import (all_reduce_max, all_reduce_sum, barrier, cleanup_distributed,
                          hardware_summary, is_dist, seed_everything, setup_distributed)
from .optim import build_optimizer, lr_at_tokens, set_lr


def _autocast(device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def evaluate(model, dataset: PackedTokenDataset, device, *,
             max_batches: int, use_amp: bool, rank: int, world: int) -> dict:
    model.eval()
    # Distributed shard of the validation block list.
    indices = [i for i in range(min(len(dataset), max_batches * world)) if i % world == rank]
    loss_sum = 0.0
    tokens = 0.0
    for idx in indices:
        inp, lab = collate_blocks(dataset, [idx])
        inp, lab = inp.to(device, non_blocking=True), lab.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            out = model(inp, labels=lab)
        loss_sum += float(out["loss_sum"].item())
        tokens += float(out["n_tokens"].item())
    loss_sum = all_reduce_sum(loss_sum, device)
    tokens = all_reduce_sum(tokens, device)
    model.train()
    return {"val_loss": loss_sum / max(1.0, tokens), "val_tokens": tokens, "val_batches": len(indices) * world}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain.yaml")
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--data-config", default=None)
    ap.add_argument("--corpus-manifest", default="data/tokenized/corpus_manifest.json")
    ap.add_argument("--tokenizer-dir", default="tokenizer")
    ap.add_argument("--out-dir", default="runs/pretrain")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="override budget (smoke tests only)")
    ap.add_argument("--smoke", action="store_true", help="short correctness run; not official")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    model_path = args.model_config or cfg.get("model_config", "configs/model.yaml")
    model_cfg = load_model_config(model_path)
    model_dict = model_config_to_dict(model_cfg)
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    rank, world, local_rank, device = setup_distributed()
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 1337))
    seed_everything(seed, rank)

    total_tokens = int(args.max_tokens if args.max_tokens is not None else cfg["train_tokens"])
    if args.smoke and args.max_tokens is None:
        total_tokens = min(total_tokens, 1_000_000)
    micro = int(cfg["batch"]["micro_batch_per_gpu"])
    accum = int(cfg["batch"]["grad_accum_steps"])
    seq_len = int(cfg["batch"]["sequence_length"])
    if seq_len != model_cfg.max_seq_len:
        raise SystemExit("sequence_length must equal baseline max_seq_len=4096")
    if torch.cuda.is_available() and device.type == "cuda":
        # Prefer FP16-safe speed; SDPA backend selection left to PyTorch.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    use_amp = str(cfg.get("precision", "fp16")).lower() == "fp16" and device.type == "cuda"

    dataset = PackedTokenDataset(args.corpus_manifest, splits=["train"])
    val_manifest = Path(args.corpus_manifest)
    val_dataset = None
    try:
        candidate = PackedTokenDataset(args.corpus_manifest, splits=["validation"])
        if len(candidate) > 0:
            val_dataset = candidate
    except Exception:
        val_dataset = None
    if len(dataset) == 0:
        raise SystemExit(f"no training blocks in {args.corpus_manifest}")
    available_targets = dataset.count_target_tokens()
    if available_targets < total_tokens:
        raise SystemExit(
            f"corpus has {available_targets} target tokens, less than requested {total_tokens}"
        )

    out_dir = Path(args.out_dir)
    run_id = args.run_id or cfg.get("run_id", "pretrain")
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    ckpt_dir = out_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = TransformerLM(model_cfg, attention_backend=cfg.get("attention_backend", "auto")).to(device)
    if cfg.get("gradient_checkpointing", False):
        # Compatibility hook; implement only when T4 memory report requires it.
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    breakdown = parameter_breakdown(model)
    if rank == 0:
        print("PARAMETER_BREAKDOWN", json.dumps(breakdown), flush=True)
        print("HARDWARE", json.dumps(hardware_summary()), flush=True)
        if breakdown["actual_total"] != 151_026_432:
            raise SystemExit(f"unexpected parameter count: {breakdown}")
    if world > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    output_device=local_rank if device.type == "cuda" else None,
                    gradient_as_bucket_view=True)
    raw_model = model.module if hasattr(model, "module") else model
    optimizer = build_optimizer(raw_model, cfg)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg.get("schedule", {})
    peak_lr = float(opt_cfg["lr"])
    warmup_frac = float(sched_cfg.get("warmup_fraction", 0.02))
    min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 0.1))

    sampler = ShuffledBlockSampler(
        len(dataset), seed=seed, world=world, micro_batch=micro,
        grad_accum=accum, start_block=0,
    )
    tokens_applied = 0
    attempted_tokens = 0
    global_step = 0
    if args.resume:
        payload = load_checkpoint(args.resume, model=model, optimizer=optimizer, scaler=scaler,
                                  rank=rank, world=world, map_location="cpu")
        tokens_applied = int(payload["tokens_applied"])
        attempted_tokens = int(payload.get("attempted_tokens", tokens_applied))
        global_step = int(payload["global_step"])
        if rank == 0:
            print(f"RESUMED {args.resume} tokens_applied={tokens_applied} step={global_step}", flush=True)

    tokenizer_hash = ""
    try:
        tokenizer_hash = json.loads((Path(args.tokenizer_dir) / "tokenizer_config.json").read_text(
            encoding="utf-8")).get("tokenizer_sha256", "")
    except Exception:
        pass
    manifest_hash = __import__("hashlib").sha256(Path(args.corpus_manifest).read_bytes()).hexdigest()
    git_sha = os.environ.get("TICKER_GIT_SHA", "")
    extra_meta = {
        "run_id": run_id,
        "tokenizer_sha256": tokenizer_hash,
        "corpus_manifest_sha256": manifest_hash,
        "git_sha": git_sha,
        "hardware": hardware_summary(),
        "parameter_breakdown": breakdown,
        "precision": "fp16" if use_amp else "fp32",
        "sampler": {"seed": seed, "n_blocks": len(dataset), "available_targets": available_targets},
    }
    train_cfg_snapshot = {
        "config": cfg, "model_config": model_dict, "max_tokens": total_tokens,
        "smoke": bool(args.smoke), "run_id": run_id,
    }
    if rank == 0:
        (out_dir / "config_snapshot.json").write_text(
            json.dumps({"train": train_cfg_snapshot, "meta": extra_meta}, indent=2), encoding="utf-8")
        with open(out_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "total_tokens": total_tokens,
                       "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "status": "running"}, f, indent=2)

    log_cfg = cfg.get("logging", {})
    ckpt_cfg = cfg.get("checkpoint", {})
    save_every = int(ckpt_cfg.get("save_every_tokens", log_cfg.get("save_every_tokens", 25_000_000)))
    log_every = int(log_cfg.get("log_every_tokens", 1_000_000))
    eval_every = int(log_cfg.get("eval_every_tokens", 50_000_000))
    eval_batches = int(log_cfg.get("eval_batches", 32))
    milestone_every = int(ckpt_cfg.get("keep_milestones_every_tokens", 200_000_000))
    if args.smoke:
        save_every = max(save_every, total_tokens)
        eval_every = max(eval_every, total_tokens)
        milestone_every = max(milestone_every, total_tokens)

    next_log = (tokens_applied // max(1, log_every) + 1) * log_every if tokens_applied else log_every
    next_eval = (tokens_applied // max(1, eval_every) + 1) * eval_every if tokens_applied else eval_every
    next_save = (tokens_applied // max(1, save_every) + 1) * save_every if tokens_applied else save_every

    params = [p for p in raw_model.parameters() if p.requires_grad]
    train_log = logs_dir / "train.jsonl"
    run_log = logs_dir / "run.log"

    def log_line(record: dict) -> None:
        if rank != 0:
            return
        line = json.dumps(record, ensure_ascii=False)
        with open(train_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    tokens_at_start = tokens_applied
    step_time_acc = 0.0
    step_count_for_avg = 0
    max_steps = sampler.global_steps()
    if args.smoke:
        max_steps = min(max_steps, max(2, math.ceil(total_tokens / (world * micro * accum * seq_len)) + 1))
    save_final = True
    try:
        while tokens_applied < total_tokens and global_step < max_steps:
            step_started = time.time()
            step_idx = global_step
            # Collect this rank's microbatches first so global token count is exact.
            block_indices = sampler.step_blocks(step_idx, rank)
            batches = []
            local_tokens = 0
            for mi in range(accum):
                idxs = block_indices[mi * micro:(mi + 1) * micro]
                inp, lab = collate_blocks(dataset, idxs)
                local_tokens += int((lab != -100).sum().item())
                batches.append((inp, lab))
            global_tokens = all_reduce_sum(local_tokens, device)
            if global_tokens <= 0:
                break
            lr = lr_at_tokens(tokens_applied, total_tokens, peak_lr, warmup_frac, min_lr_ratio)
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            loss_scale = (world * 1.0) / global_tokens
            step_loss_sum = 0.0
            overflow = False
            for mi, (inp, lab) in enumerate(batches):
                inp = inp.to(device, non_blocking=True)
                lab = lab.to(device, non_blocking=True)
                sync_ctx = nullcontext()
                if world > 1 and mi < accum - 1:
                    sync_ctx = model.no_sync()
                with sync_ctx:
                    with _autocast(device, use_amp):
                        out = model(inp, labels=lab)
                        loss = out["loss_sum"] * loss_scale
                    if not torch.isfinite(loss):
                        overflow = True
                        break
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                step_loss_sum += float(out["loss_sum"].item())
            if overflow:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update()
                if rank == 0:
                    log_line({"event": "overflow_skip", "step": global_step, "tokens": tokens_applied})
                global_step += 1
                continue
            grad_norm = 0.0
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(opt_cfg.get("grad_clip", 1.0))))
            bad = (not math.isfinite(grad_norm)) or any(
                (p.grad is not None and not torch.isfinite(p.grad).all()) for p in params)
            bad_global = all_reduce_max(1.0 if bad else 0.0, device) > 0
            if bad_global:
                optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                if bad_global:
                    scaler.update()
                else:
                    scaler.step(optimizer)
                    scaler.update()
            elif not bad_global:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            attempted_tokens += int(global_tokens)
            if bad_global:
                if rank == 0:
                    log_line({"event": "nonfinite_skip", "step": global_step, "grad_norm": grad_norm})
                global_step += 1
                continue
            tokens_applied += int(global_tokens)
            global_step += 1
            sampler.cursor = global_step * sampler.blocks_per_step
            step_time = time.time() - step_started
            step_time_acc += step_time
            step_count_for_avg += 1

            if tokens_applied >= next_log or tokens_applied >= total_tokens:
                elapsed = max(1e-6, time.time() - started)
                recent_tps = (tokens_applied - tokens_at_start) / elapsed
                rec = {
                    "event": "train_step", "step": global_step, "tokens_applied": tokens_applied,
                    "attempted_tokens": attempted_tokens, "total_tokens": total_tokens,
                    "loss": step_loss_sum / max(1, global_tokens),
                    "lr": lr, "grad_norm": grad_norm,
                    "grad_scale": float(scaler.get_scale()) if scaler else 1.0,
                    "tokens_per_sec": recent_tps,
                    "tokens_per_sec_per_gpu": recent_tps / max(1, world),
                    "step_time_sec": step_time,
                    "peak_mem_gib": (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0,
                    "reserved_mem_gib": (torch.cuda.max_memory_reserved(device) / 1024**3) if device.type == "cuda" else 0.0,
                    "elapsed_sec": elapsed, "world_size": world, "rank": rank,
                }
                log_line(rec)
                next_log += log_every
                if tokens_applied >= next_eval and val_dataset is not None and device.type == "cuda":
                    ev = evaluate(model, val_dataset, device, max_batches=eval_batches,
                                  use_amp=use_amp, rank=rank, world=world)
                    ev.update({"event": "eval", "step": global_step, "tokens_applied": tokens_applied})
                    log_line(ev)
                    next_eval += eval_every
            if tokens_applied >= next_save or tokens_applied >= total_tokens:
                ckpt_path = ckpt_dir / "latest.pt"
                state = {
                    "seed": seed, "cursor": global_step * sampler.blocks_per_step,
                    "n_blocks": len(dataset), "step": global_step,
                }
                save_checkpoint(
                    ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                    tokens_applied=tokens_applied, global_step=global_step,
                    attempted_tokens=attempted_tokens, model_cfg=model_dict,
                    train_cfg=train_cfg_snapshot, sampler_state=state,
                    rank=rank, world=world, extra=extra_meta,
                )
                if rank == 0:
                    log_line({"event": "checkpoint", "path": str(ckpt_path),
                              "tokens_applied": tokens_applied, "step": global_step,
                              "save_seconds": time.time() - step_started})
                next_save += save_every
                # Milestone copy on at least 200M-token boundaries (bounded disk use).
                if milestone_every > 0 and tokens_applied >= milestone_every:
                    milestone = (tokens_applied // milestone_every) * milestone_every
                    ms_path = ckpt_dir / f"milestone_{milestone//1_000_000}M.pt"
                    if rank == 0 and not ms_path.exists():
                        import shutil
                        shutil.copy2(ckpt_path, ms_path)
                if tokens_applied >= total_tokens:
                    break
    finally:
        if tokens_applied > 0 and save_final:
            final_path = ckpt_dir / "final.pt"
            state = {"seed": seed, "cursor": global_step * sampler.blocks_per_step,
                     "n_blocks": len(dataset), "step": global_step}
            save_checkpoint(
                final_path, model=model, optimizer=optimizer, scaler=scaler,
                tokens_applied=tokens_applied, global_step=global_step,
                attempted_tokens=attempted_tokens, model_cfg=model_dict,
                train_cfg=train_cfg_snapshot, sampler_state=state,
                rank=rank, world=world, extra=extra_meta,
            )
            if rank == 0:
                with open(out_dir / "run.json", "w", encoding="utf-8") as f:
                    json.dump({
                        "run_id": run_id, "total_tokens": total_tokens,
                        "tokens_applied": tokens_applied, "attempted_tokens": attempted_tokens,
                        "steps": global_step, "status": "completed" if tokens_applied >= total_tokens else "stopped",
                        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "elapsed_sec": time.time() - started,
                    }, f, indent=2)
                log_line({"event": "done", "tokens_applied": tokens_applied,
                          "attempted_tokens": attempted_tokens, "steps": global_step})
        cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
