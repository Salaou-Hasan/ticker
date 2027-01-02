"""Official 1.2B-token pretraining loop for Kaggle T4 x2 (DDP, FP16 AMP, token schedule)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import load_model_config, load_yaml, model_config_to_dict
from ..data.tokenized import PackedTokenDataset
from ..model import TransformerLM, parameter_breakdown
from .checkpoint import load_checkpoint, save_checkpoint
from .data_loader import ShuffledBlockSampler, collate_blocks
from .distributed import (all_reduce_max, all_reduce_sum, cleanup_distributed,
                          hardware_summary, seed_everything, setup_distributed)
from .optim import build_optimizer, lr_at_tokens, set_lr
from ..telemetry import (
    apply_eval_to_live_metric,
    emit_done,
    emit_meta,
    emit_metric,
    emit_run,
    emit_status,
    live_metric_from_train_record,
    pretrain_meta,
    short_fingerprint,
)

IGNORE_INDEX = -100
LIVE_MODEL_NAME = "Ticker v0"


def _autocast(device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _configure_sdpa(device, backend: str) -> None:
    if device.type != "cuda":
        return
    # T4 is Turing (sm75): FlashAttention-2 / flash SDPA is unsupported.
    # Prefer PyTorch's memory-efficient SDPA kernel; keep math only as fallback.
    try:
        if backend in ("auto", "efficient", "mem_efficient"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            if backend == "efficient":
                torch.backends.cuda.enable_math_sdp(False)
            else:
                torch.backends.cuda.enable_math_sdp(True)
        elif backend == "math":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass


def _mask_labels_to_budget(batches: list, allowed: int) -> None:
    """Mask labels beyond `allowed` valid positions (batches are ordered)."""
    remaining = allowed
    for _inp, lab, _cats in batches:
        pos = lab != IGNORE_INDEX
        n = int(pos.sum().item())
        if n <= remaining:
            remaining -= n
            continue
        if remaining <= 0:
            lab.fill_(IGNORE_INDEX)
        else:
            flat = lab.view(-1)
            idx = torch.nonzero(flat != IGNORE_INDEX, as_tuple=False).view(-1)
            flat[idx[remaining:]] = IGNORE_INDEX
        remaining = 0


def _all_gather_counts(local: int, world: int) -> list[int]:
    if world <= 1 or not dist.is_initialized():
        return [local]
    out = [None for _ in range(world)]
    dist.all_gather_object(out, int(local))
    return [int(x) for x in out]


@torch.no_grad()
def evaluate_by_category(model, dataset: PackedTokenDataset, device, *,
                         max_batches: int, use_amp: bool, rank: int, world: int,
                         block_indices: list[int] | None = None) -> dict:
    """Evaluate held-out loss per category (and aggregate) with token weighting."""
    model.eval()
    if block_indices is None:
        block_indices = list(range(len(dataset)))
    cats = sorted({dataset.blocks[i]["cat"] for i in block_indices})
    per_cat_budget = max(2, max_batches // max(1, len(cats)))
    totals: dict[str, list[float]] = {c: [0.0, 0.0] for c in cats}
    # Deterministic sharding of the first per_cat_budget * world blocks per category.
    by_cat: dict[str, list[int]] = {c: [] for c in cats}
    for idx in block_indices:
        c = dataset.blocks[idx]["cat"]
        if len(by_cat[c]) < per_cat_budget * world:
            by_cat[c].append(idx)
    for c in cats:
        local_indices = [idx for pos, idx in enumerate(by_cat[c]) if pos % world == rank]
        for idx in local_indices:
            inp, lab = collate_blocks(dataset, [idx])
            inp, lab = inp.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with _autocast(device, use_amp):
                out = model(inp, labels=lab)
            totals[c][0] += float(out["loss_sum"].item())
            totals[c][1] += float(out["n_tokens"].item())
    result: dict[str, float] = {}
    total_loss = 0.0
    total_tokens = 0.0
    for c in cats:
        ls = all_reduce_sum(totals[c][0], device)
        nt = all_reduce_sum(totals[c][1], device)
        result[f"val_loss/{c}"] = ls / max(1.0, nt)
        result[f"val_tokens/{c}"] = nt
        total_loss += ls
        total_tokens += nt
    result["val_loss"] = total_loss / max(1.0, total_tokens)
    result["val_tokens"] = total_tokens
    result["val_batches_per_rank"] = sum(
        len([idx for pos, idx in enumerate(by_cat[c]) if pos % world == rank]) for c in cats
    )
    model.train()
    return result


def resolve_resume_path(value: str | None, out_dir: Path) -> Path | None:
    if not value:
        return None
    if value != "auto":
        p = Path(value)
        if not p.exists():
            raise SystemExit(f"resume checkpoint not found: {p}")
        return p
    candidates = [out_dir / "checkpoints" / "latest.pt"]
    input_root = Path("/kaggle/input")
    if input_root.exists():
        candidates.extend(sorted(input_root.rglob("latest.pt"), reverse=True))
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return None
    # Prefer the checkpoint with the largest tokens_applied from its payload metadata.
    best = existing[0]
    best_tokens = -1
    for p in existing:
        try:
            payload = torch.load(p, map_location="meta", weights_only=False)
            tok = int(payload.get("tokens_applied", -1))
        except Exception:
            try:
                payload = torch.load(p, map_location="cpu", weights_only=False)
                tok = int(payload.get("tokens_applied", -1))
            except Exception:
                tok = -1
        if tok > best_tokens:
            best, best_tokens = p, tok
    return best


def _load_corpus_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain.yaml")
    ap.add_argument("--model-config", default=None)
    ap.add_argument("--corpus-manifest", default="data/tokenized/corpus_manifest.json")
    ap.add_argument("--tokenizer-dir", default="tokenizer")
    ap.add_argument("--out-dir", default="runs/pretrain")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint path or 'auto'")
    ap.add_argument("--max-tokens", type=int, default=None, help="override budget (smoke tests only)")
    ap.add_argument("--smoke", action="store_true", help="short correctness run; not official")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0,
                    help="graceful stop before Kaggle session limit; 0 = unlimited")
    ap.add_argument("--attention-backend", default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    model_path = args.model_config or cfg.get("model_config", "configs/model.yaml")
    model_cfg = load_model_config(model_path)
    model_dict = model_config_to_dict(model_cfg)
    if not Path(args.corpus_manifest).exists():
        raise SystemExit(f"missing corpus manifest: {args.corpus_manifest}")
    corpus_manifest = json.loads(Path(args.corpus_manifest).read_text(encoding="utf-8"))
    tokenizer_hash = ""
    tok_cfg = Path(args.tokenizer_dir) / "tokenizer_config.json"
    if tok_cfg.exists():
        tokenizer_hash = json.loads(tok_cfg.read_text(encoding="utf-8")).get("tokenizer_sha256", "")
    manifest_tok_hash = corpus_manifest.get("tokenizer_sha256")
    if tokenizer_hash and manifest_tok_hash and tokenizer_hash != manifest_tok_hash:
        raise SystemExit(
            f"tokenizer hash mismatch: tokenizer={tokenizer_hash} corpus={manifest_tok_hash}"
        )

    rank, world, local_rank, device = setup_distributed()
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 1337))
    seed_everything(seed, rank)
    attention_backend = args.attention_backend or cfg.get("attention_backend", "auto")
    _configure_sdpa(device, attention_backend)

    total_tokens = int(args.max_tokens if args.max_tokens is not None else cfg["train_tokens"])
    if args.smoke and args.max_tokens is None:
        total_tokens = min(total_tokens, 1_000_000)
    micro = int(cfg["batch"]["micro_batch_per_gpu"])
    accum = int(cfg["batch"]["grad_accum_steps"])
    seq_len = int(cfg["batch"]["sequence_length"])
    if seq_len != model_cfg.max_seq_len:
        raise SystemExit("sequence_length must equal baseline max_seq_len=4096")
    use_amp = str(cfg.get("precision", "fp16")).lower() == "fp16" and device.type == "cuda"
    if str(cfg.get("precision", "fp16")).lower() not in ("fp16", "fp32"):
        raise SystemExit("T4 precision policy supports fp16 or fp32 diagnostics only (no bf16 default)")

    dataset = PackedTokenDataset(args.corpus_manifest, splits=["train"])
    if len(dataset) == 0:
        raise SystemExit(f"no training blocks in {args.corpus_manifest}")
    available_targets = dataset.count_target_tokens()
    if available_targets < total_tokens:
        raise SystemExit(
            f"corpus has {available_targets} train target tokens, less than requested {total_tokens}"
        )
    if args.max_tokens is None and not args.smoke and not corpus_manifest.get("complete", False):
        raise SystemExit("refusing official training: corpus manifest is not marked complete")
    if args.max_tokens is None and not args.smoke:
        quota_ok = all(v.get("quota_met") for v in corpus_manifest.get("categories", {}).values())
        if not quota_ok:
            raise SystemExit("refusing official training: one or more category quotas not met")
        if available_targets != total_tokens:
            raise SystemExit(
                f"official corpus targets {available_targets} != requested {total_tokens}; "
                "exact quota accounting required"
            )
    val_dataset = None
    try:
        candidate = PackedTokenDataset(args.corpus_manifest, splits=["validation"])
        if len(candidate) > 0:
            val_dataset = candidate
    except Exception:
        val_dataset = None

    out_dir = Path(args.out_dir)
    run_id = args.run_id or cfg.get("run_id", "pretrain")
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    ckpt_dir = out_dir / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = TransformerLM(model_cfg, attention_backend=attention_backend).to(device)
    breakdown = parameter_breakdown(model)
    if breakdown["actual_total"] != 151_026_432:
        raise SystemExit(f"unexpected parameter count: {breakdown}")
    if rank == 0:
        print("PARAMETER_BREAKDOWN", json.dumps(breakdown), flush=True)
        print("HARDWARE", json.dumps(hardware_summary()), flush=True)
        print("SDPA_FLAGS", json.dumps({
            "flash": getattr(torch.backends.cuda, "flash_sdp_enabled", lambda: None)(),
            "mem_efficient": getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: None)(),
            "math": getattr(torch.backends.cuda, "math_sdp_enabled", lambda: None)(),
        }) if device.type == "cuda" else "{}", flush=True)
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
    grad_clip = float(opt_cfg.get("grad_clip", 1.0))

    blocks_per_step = world * micro * accum
    sampler = ShuffledBlockSampler(
        len(dataset), seed=seed, world=world, micro_batch=micro,
        grad_accum=accum, start_block=0,
    )
    max_data_steps = sampler.global_steps()

    tokens_applied = 0
    attempted_tokens = 0
    global_step = 0
    resume_path = resolve_resume_path(args.resume, out_dir)
    if resume_path is not None:
        payload = load_checkpoint(resume_path, model=model, optimizer=optimizer, scaler=scaler,
                                  rank=rank, world=world, map_location="cpu")
        saved_model_cfg = payload.get("model_config") or {}
        for k, v in model_dict.items():
            if saved_model_cfg.get(k) != v:
                raise SystemExit(f"resume config mismatch on {k}: {saved_model_cfg.get(k)} != {v}")
        saved_extra = payload.get("extra", {})
        if saved_extra.get("tokenizer_sha256") and tokenizer_hash and \
                saved_extra["tokenizer_sha256"] != tokenizer_hash:
            raise SystemExit("resume tokenizer hash mismatch")
        tokens_applied = int(payload["tokens_applied"])
        attempted_tokens = int(payload.get("attempted_tokens", tokens_applied))
        global_step = int(payload["global_step"])
        saved_sampler = payload.get("sampler_state") or {}
        if int(saved_sampler.get("n_blocks", len(dataset))) != len(dataset):
            raise SystemExit("resume sampler block count mismatch")
        if rank == 0:
            print(f"RESUMED {resume_path} tokens_applied={tokens_applied} step={global_step}", flush=True)

    manifest_hash = _load_corpus_hash(Path(args.corpus_manifest))
    git_sha = os.environ.get("TICKER_GIT_SHA", "")
    if not git_sha:
        for bp in (Path("build_info.json"), Path(__file__).resolve().parents[3] / "build_info.json"):
            if bp.exists():
                try:
                    git_sha = json.loads(bp.read_text(encoding="utf-8")).get("git_sha", "")
                except Exception:
                    pass
                if git_sha:
                    break
    extra_meta = {
        "run_id": run_id,
        "tokenizer_sha256": tokenizer_hash,
        "corpus_manifest_sha256": manifest_hash,
        "git_sha": git_sha,
        "git_sha_short": git_sha[:12],
        "hardware": hardware_summary(),
        "parameter_breakdown": breakdown,
        "precision": "fp16" if use_amp else "fp32",
        "attention_backend": attention_backend,
        "sampler": {
            "seed": seed, "n_blocks": len(dataset), "available_targets": available_targets,
            "blocks_per_step": blocks_per_step,
        },
        "category_target_tokens": dataset.category_token_counts(),
        "corpus_complete": bool(corpus_manifest.get("complete", False)),
        "corpus_categories": corpus_manifest.get("categories", {}),
    }
    train_cfg_snapshot = {
        "config": cfg, "model_config": model_dict, "max_tokens": total_tokens,
        "smoke": bool(args.smoke), "run_id": run_id,
        "optimizer": opt_cfg, "batch": cfg["batch"],
    }
    if rank == 0:
        (out_dir / "config_snapshot.json").write_text(
            json.dumps({"train": train_cfg_snapshot, "meta": extra_meta}, indent=2), encoding="utf-8")
        with open(out_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "total_tokens": total_tokens,
                       "resumed_from": str(resume_path) if resume_path else None,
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
        save_every = max(1, total_tokens)
        eval_every = max(1, total_tokens)
        milestone_every = max(milestone_every, total_tokens)

    next_log = (tokens_applied // max(1, log_every) + 1) * log_every if tokens_applied else log_every
    next_eval = (tokens_applied // max(1, eval_every) + 1) * eval_every if tokens_applied else eval_every
    next_save = (tokens_applied // max(1, save_every) + 1) * save_every if tokens_applied else save_every
    milestones_saved: set[int] = set()
    if rank == 0 and ckpt_dir.exists():
        for p in ckpt_dir.glob("milestone_*M.pt"):
            try:
                milestones_saved.add(int(p.stem.split("_")[1].rstrip("M")))
            except Exception:
                pass

    params = [p for p in raw_model.parameters() if p.requires_grad]
    train_log = logs_dir / "train.jsonl"
    run_log = logs_dir / "run.log"

    def log_line(record: dict, *, force_rank0: bool = False) -> None:
        if rank != 0 and not force_rank0:
            return
        line = json.dumps(record, ensure_ascii=False)
        with open(train_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    model_version = str(model_cfg.name)
    hw = extra_meta.get("hardware") or {}
    hw_devices = hw.get("devices") or []
    gpu_count = int(hw.get("device_count") or 0)
    if hw_devices:
        gpu_name = str(hw_devices[0].get("name", "GPU"))
        gpu_label = f"{gpu_name} x{gpu_count}" if gpu_count > 1 else gpu_name
    else:
        gpu_label = "CPU"
        gpu_count = 1
    tokens_per_step = world * micro * accum * seq_len
    total_steps = max(1, math.ceil(total_tokens / max(1, tokens_per_step)))
    live_meta = pretrain_meta(
        run_id=run_id,
        model=LIVE_MODEL_NAME,
        model_version=model_version,
        n_params=int(breakdown["actual_total"]),
        total_tokens=total_tokens,
        total_steps=total_steps,
        grad_clip=grad_clip,
        git_sha=str(extra_meta.get("git_sha", "")),
        dataset_fingerprint=short_fingerprint(manifest_hash),
        tokenizer_fingerprint=short_fingerprint(tokenizer_hash),
        gpu=gpu_label,
        gpu_count=gpu_count,
        ce_backend=attention_backend,
        extra={"model_config": model_dict, "precision": extra_meta.get("precision")},
    )
    if rank == 0:
        sha_short = str(extra_meta.get("git_sha_short", ""))
        emit_run(run_id=run_id, stage="pretrain", model=LIVE_MODEL_NAME,
                 model_version=model_version, git_sha=sha_short)
        emit_status(run_id=run_id, stage="pretrain", status="preparing",
                    model=LIVE_MODEL_NAME, model_version=model_version)
        emit_meta(**live_meta)

    def make_state() -> dict:
        return {
            "seed": seed, "cursor": global_step * blocks_per_step,
            "n_blocks": len(dataset), "step": global_step,
        }

    call_kwargs = dict(
        model=model, optimizer=optimizer, scaler=scaler,
        model_cfg=model_dict, train_cfg=train_cfg_snapshot,
        rank=rank, world=world, extra=extra_meta,
    )

    def save_full(path: Path, *, step_tokens: int, step_attempted: int, step_num: int) -> Path:
        p = save_checkpoint(
            path, tokens_applied=step_tokens, attempted_tokens=step_attempted,
            global_step=step_num, sampler_state=make_state(), **call_kwargs,
        )
        return p

    def save_milestone(milestone_tokens: int) -> None:
        key = milestone_tokens // 1_000_000
        if key in milestones_saved:
            return
        if world > 1 and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            p = ckpt_dir / f"milestone_{key}M.pt"
            if not p.exists():
                payload = {
                    "format_version": 1,
                    "kind": "milestone_weights",
                    "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "model": raw_model.state_dict(),
                    "tokens_applied": tokens_applied,
                    "global_step": global_step,
                    "model_config": model_dict,
                    "extra": extra_meta,
                }
                tmp = p.with_suffix(".pt.tmp")
                torch.save(payload, tmp)
                check = torch.load(tmp, map_location="cpu", weights_only=False)
                if check.get("tokens_applied") != tokens_applied:
                    raise RuntimeError("milestone checkpoint verification failed")
                del check
                os.replace(tmp, p)
                log_line({"event": "milestone", "path": str(p), "tokens_applied": tokens_applied})
        milestones_saved.add(key)
        if world > 1 and dist.is_initialized():
            dist.barrier()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.time()
    tokens_at_start = tokens_applied
    wall_limit = args.max_wall_minutes * 60.0 if args.max_wall_minutes > 0 else 0.0
    local_mix: dict[str, int] = {}
    stopped_reason = "complete"
    completed = False
    last_lr = 0.0
    best_val: float | None = None
    live_metric: dict | None = None

    def global_mixture() -> dict[str, int]:
        cats = list(dataset.category_token_counts().keys())
        vec = torch.tensor([float(local_mix.get(c, 0)) for c in cats], device=device, dtype=torch.float64)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        return {c: int(vec[i].item()) for i, c in enumerate(cats)}

    def wall_reached() -> bool:
        if wall_limit <= 0:
            return False
        if world > 1 and dist.is_initialized():
            flag = torch.tensor(
                [1.0 if (rank == 0 and (time.time() - started) >= wall_limit) else 0.0],
                device=device, dtype=torch.float64,
            )
            dist.broadcast(flag, src=0)
            return bool(flag.item() > 0)
        return (time.time() - started) >= wall_limit

    if rank == 0:
        emit_status(run_id=run_id, stage="pretrain", status="training",
                    model=LIVE_MODEL_NAME, model_version=model_version)

    try:
        while tokens_applied < total_tokens:
            if wall_reached():
                stopped_reason = "wall_time"
                break
            if global_step >= max_data_steps:
                stopped_reason = "data_exhausted"
                break

            data_t0 = time.time()
            step_idx = global_step
            block_indices = sampler.step_blocks(step_idx, rank)
            batches = []
            for mi in range(accum):
                idxs = block_indices[mi * micro:(mi + 1) * micro]
                inp, lab = collate_blocks(dataset, idxs)
                cats = [dataset.blocks[i]["cat"] if i >= 0 else None for i in idxs]
                batches.append([inp, lab, cats])
            local_valid = sum(int((lab != IGNORE_INDEX).sum().item()) for _inp, lab, _c in batches)
            all_counts = _all_gather_counts(local_valid, world)
            remaining = total_tokens - tokens_applied
            prefix = 0
            allowed_local = local_valid
            for r in range(world):
                budget_r = max(0, min(all_counts[r], remaining - prefix))
                if r == rank:
                    allowed_local = budget_r
                prefix += all_counts[r]
            if allowed_local != local_valid:
                _mask_labels_to_budget(batches, allowed_local)
                local_valid = sum(int((lab != IGNORE_INDEX).sum().item()) for _inp, lab, _c in batches)
            global_tokens = int(all_reduce_sum(local_valid, device))
            if global_tokens <= 0:
                stopped_reason = "no_tokens_in_step"
                break
            data_sec = time.time() - data_t0

            retry = 0
            while True:
                attempt_t0 = time.time()
                lr = lr_at_tokens(
                    min(total_tokens, tokens_applied + global_tokens),
                    total_tokens, peak_lr, warmup_frac, min_lr_ratio,
                )
                last_lr = lr
                set_lr(optimizer, lr)
                optimizer.zero_grad(set_to_none=True)
                loss_scale = float(world) / float(global_tokens)
                step_loss_sum = 0.0
                fwd_bwd_t0 = time.time()
                for mi, (inp, lab, _cats) in enumerate(batches):
                    inp = inp.to(device, non_blocking=True)
                    lab = lab.to(device, non_blocking=True)
                    sync_ctx = nullcontext()
                    if world > 1 and mi < accum - 1:
                        sync_ctx = model.no_sync()
                    with sync_ctx:
                        with _autocast(device, use_amp):
                            out = model(inp, labels=lab)
                            loss = out["loss_sum"] * loss_scale
                        if scaler is not None:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                    step_loss_sum += float(out["loss_sum"].item())
                fwd_bwd_sec = time.time() - fwd_bwd_t0
                attempted_tokens += int(global_tokens)
                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
                bad = (not math.isfinite(grad_norm)) or any(
                    (p.grad is not None and not bool(torch.isfinite(p.grad).all().item())) for p in params
                )
                bad_global = all_reduce_max(1.0 if bad else 0.0, device) > 0
                if scaler is not None:
                    if bad_global:
                        # Ensure the scaler observes an inf so it skips the step and backs off.
                        marked = False
                        for p in params:
                            if p.grad is not None:
                                p.grad.view(-1)[0] = float("inf")
                                marked = True
                                break
                        if not marked:
                            bad_global = False
                            scaler.step(optimizer)
                        else:
                            scaler.step(optimizer)  # skipped due to inf
                        scaler.update()
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                elif not bad_global:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if bad_global:
                    retry += 1
                    log_line({
                        "event": "overflow_skip", "step": global_step, "retry": retry,
                        "tokens_applied": tokens_applied, "attempted_tokens": attempted_tokens,
                        "grad_norm": grad_norm,
                        "grad_scale": float(scaler.get_scale()) if scaler else 1.0,
                    })
                    if retry > 20:
                        raise RuntimeError("repeated non-finite gradients; aborting instead of corrupting data order")
                    continue

                # Successful optimizer update.
                for _inp, lab, cats in batches:
                    for row_idx, cat in enumerate(cats):
                        if cat is not None:
                            n = int((lab[row_idx] != IGNORE_INDEX).sum().item())
                            if n:
                                local_mix[cat] = local_mix.get(cat, 0) + n
                tokens_applied += int(global_tokens)
                global_step += 1
                step_sec = time.time() - attempt_t0
                break

            step_time = time.time() - attempt_t0
            wall_stop = wall_reached()
            do_log = tokens_applied >= next_log or tokens_applied >= total_tokens
            mix_now = global_mixture() if do_log else None
            if do_log:
                elapsed = max(1e-6, time.time() - started)
                recent_tps = (tokens_applied - tokens_at_start) / elapsed
                local_peak = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                    if device.type == "cuda" else 0.0
                )
                if world > 1 and dist.is_initialized():
                    mem_all = [None for _ in range(world)]
                    dist.all_gather_object(mem_all, round(float(local_peak), 3))
                else:
                    mem_all = [round(float(local_peak), 3)]
                rec = {
                    "event": "train_step", "step": global_step, "tokens_applied": tokens_applied,
                    "attempted_tokens": attempted_tokens, "total_tokens": total_tokens,
                    "loss": step_loss_sum / max(1, global_tokens),
                    "lr": lr, "grad_norm": grad_norm,
                    "grad_scale": float(scaler.get_scale()) if scaler else 1.0,
                    "tokens_per_sec": recent_tps,
                    "tokens_per_sec_per_gpu": recent_tps / max(1, world),
                    "step_time_sec": step_time, "fwd_bwd_sec": fwd_bwd_sec,
                    "data_wait_sec": data_sec,
                    "peak_mem_gib": local_peak,
                    "gpu_mem_gb_all": [float(v) for v in mem_all],
                    "reserved_mem_gib": (torch.cuda.max_memory_reserved(device) / 1024**3) if device.type == "cuda" else 0.0,
                    "elapsed_sec": elapsed, "world_size": world, "rank": rank,
                    "mixture_tokens": mix_now,
                }
                if device.type == "cuda":
                    try:
                        rec["gpu_utilization_pct"] = torch.cuda.utilization(device)
                    except Exception:
                        rec["gpu_utilization_pct"] = None
                log_line(rec)
                if rank == 0:
                    live_metric = live_metric_from_train_record(rec, total_steps=total_steps)
                    emit_metric(live_metric)
                next_log += log_every
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            if tokens_applied >= next_eval and val_dataset is not None:
                val_block_indices = list(range(len(val_dataset)))
                ev = evaluate_by_category(
                    model, val_dataset, device, max_batches=eval_batches, use_amp=use_amp,
                    rank=rank, world=world, block_indices=val_block_indices,
                )
                ev.update({"event": "eval", "step": global_step, "tokens_applied": tokens_applied})
                log_line(ev)
                if rank == 0:
                    base_metric = dict(live_metric) if live_metric is not None else {
                        "step": global_step,
                        "total_steps": total_steps,
                        "stage": "pretrain",
                        "tokens_seen": tokens_applied,
                        "tokens_total": total_tokens,
                    }
                    base_metric["step"] = global_step
                    base_metric["tokens_seen"] = tokens_applied
                    base_metric["tokens_remaining"] = max(0, total_tokens - tokens_applied)
                    live_eval = apply_eval_to_live_metric(base_metric, ev)
                    try:
                        val_loss_value = float(ev.get("val_loss"))
                    except (TypeError, ValueError):
                        val_loss_value = float("nan")
                    if math.isfinite(val_loss_value):
                        if best_val is None or val_loss_value < best_val:
                            best_val = val_loss_value
                        live_eval["best_val"] = best_val
                    live_metric = live_eval
                    emit_metric(live_eval)
                next_eval += eval_every
            if tokens_applied >= next_save or tokens_applied >= total_tokens or wall_stop:
                save_t0 = time.time()
                save_full(ckpt_dir / "latest.pt", step_tokens=tokens_applied,
                          step_attempted=attempted_tokens, step_num=global_step)
                log_line({"event": "checkpoint", "path": str(ckpt_dir / "latest.pt"),
                          "tokens_applied": tokens_applied, "step": global_step,
                          "save_seconds": time.time() - save_t0})
                next_save = (tokens_applied // max(1, save_every) + 1) * save_every
                if milestone_every > 0:
                    qual = (tokens_applied // milestone_every) * milestone_every
                    if qual > 0 and (qual // 1_000_000) not in milestones_saved:
                        save_milestone(qual)
            if wall_stop:
                stopped_reason = "wall_time"
                break
        completed = tokens_applied >= total_tokens
        if completed:
            stopped_reason = "complete"
        elif stopped_reason == "complete":
            stopped_reason = "stopped_early"

        final_mixture = global_mixture()
        final_extra = dict(extra_meta)
        final_extra["category_training_tokens"] = final_mixture
        final_extra["completed"] = completed
        extra_meta = final_extra
        call_kwargs["extra"] = extra_meta

        if completed:
            save_full(ckpt_dir / "final.pt", step_tokens=tokens_applied,
                      step_attempted=attempted_tokens, step_num=global_step)
            log_line({"event": "final_saved", "path": str(ckpt_dir / "final.pt"),
                      "tokens_applied": tokens_applied, "sha256": hashlib.sha256(
                          (ckpt_dir / "final.pt").read_bytes()).hexdigest()})
        else:
            # Graceful timeout / early stop: persist the latest resumable state.
            save_full(ckpt_dir / "latest.pt", step_tokens=tokens_applied,
                      step_attempted=attempted_tokens, step_num=global_step)
        if rank == 0:
            elapsed_total = time.time() - started
            run_info = {
                "run_id": run_id, "total_tokens": total_tokens,
                "tokens_applied": tokens_applied, "attempted_tokens": attempted_tokens,
                "steps": global_step, "status": "completed" if completed else stopped_reason,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_sec": elapsed_total,
                "tokens_per_sec": (tokens_applied - tokens_at_start) / max(1e-6, elapsed_total),
                "category_training_tokens": final_mixture,
                "category_target_tokens": dataset.category_token_counts(),
                "final_lr": last_lr,
                "resumed_from": str(resume_path) if resume_path else None,
                "checkpoint": str(ckpt_dir / ("final.pt" if completed else "latest.pt")),
            }
            with open(out_dir / "run.json", "w", encoding="utf-8") as f:
                json.dump(run_info, f, indent=2)
            log_line({"event": "done", **run_info})
            final_live = dict(live_metric) if live_metric is not None else {
                "step": global_step,
                "total_steps": total_steps,
                "stage": "pretrain",
                "tokens_total": total_tokens,
            }
            final_live["step"] = global_step
            final_live["tokens_seen"] = tokens_applied
            final_live["tokens_remaining"] = max(0, total_tokens - tokens_applied)
            if best_val is not None:
                final_live["best_val"] = best_val
            if not completed:
                final_live["stopped_reason"] = stopped_reason
            emit_done(final_live)
    except Exception as exc:
        if rank == 0:
            emit_status(run_id=run_id, stage="pretrain", status="error",
                        model=LIVE_MODEL_NAME, model_version=model_version,
                        error=repr(exc)[:300])
        raise
    finally:
        cleanup_distributed()
    return 0 if completed or stopped_reason in ("wall_time",) else 0


if __name__ == "__main__":
    raise SystemExit(main())
