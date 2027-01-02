"""Supervised fine-tuning on pre-tokenized assistant-masked conversations."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import load_model_config, load_yaml, model_config_to_dict
from ..model import TransformerLM
from .checkpoint import load_checkpoint, save_checkpoint
from .distributed import (all_reduce_sum, cleanup_distributed, hardware_summary,
                          seed_everything, setup_distributed)
from .optim import build_optimizer, lr_at_tokens, set_lr


def _autocast(device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    from contextlib import nullcontext
    return nullcontext()


class SFTDataset:
    """Indexed, lazy JSONL dataset; retains only offsets and token counts in RAM."""

    def __init__(self, path: str | Path, max_seq_len: int = 4096):
        self.path = Path(path)
        self.max_seq_len = max_seq_len
        self.index: list[dict[str, Any]] = []
        self._fh = None
        with open(self.path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                labels = row["labels"][:max_seq_len]
                ids = row["input_ids"][:max_seq_len]
                if len(ids) == 0 or not any(x != -100 for x in labels):
                    continue
                self.index.append({
                    "id": row.get("id"), "source": row.get("source"),
                    "split": row.get("split"), "offset": offset,
                    "byte_len": len(line),
                    "n_tokens": sum(1 for x in labels if x != -100),
                })

    def __len__(self) -> int:
        return len(self.index)

    def token_count(self) -> int:
        return sum(r["n_tokens"] for r in self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.index[idx]
        if self._fh is None:
            self._fh = open(self.path, "rb")
        self._fh.seek(meta["offset"])
        row = json.loads(self._fh.read(meta["byte_len"]))
        return {
            "id": meta["id"], "source": meta["source"],
            "input_ids": row["input_ids"][:self.max_seq_len],
            "labels": row["labels"][:self.max_seq_len],
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fh"] = None
        return state


def collate_sft(batch: list[dict[str, Any]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(r["input_ids"]) for r in batch)
    b = len(batch)
    inp = torch.full((b, max_len), pad_id, dtype=torch.long)
    lab = torch.full((b, max_len), -100, dtype=torch.long)
    for i, r in enumerate(batch):
        n = len(r["input_ids"])
        inp[i, :n] = torch.tensor(r["input_ids"], dtype=torch.long)
        lab[i, :n] = torch.tensor(r["labels"], dtype=torch.long)
    return inp, lab


def build_sft_shards(examples: list[dict], out_dir: str | Path, tokenizer_hash: str,
                     stats: dict) -> dict:
    """Write deterministic JSONL splits and manifest; returns manifest."""
    import hashlib
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    files = {}
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e.get("split") == split]
        p = out / f"{split}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
        files[split] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "tokenizer_sha256": tokenizer_hash,
        "splits": counts,
        "stats": stats,
        "files": files,
    }
    (out / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _evaluate_sft(model, dataset: SFTDataset, device, *, use_amp: bool,
                  max_batches: int, rank: int, world: int, pad_id: int = 0) -> float:
    if len(dataset) == 0:
        return float("nan")
    model.eval()
    count = min(len(dataset), max_batches * world)
    loss_sum = 0.0
    tokens = 0.0
    with torch.no_grad():
        for pos in range(rank, count, world):
            inp, lab = collate_sft([dataset[pos]], pad_id=pad_id)
            inp, lab = inp.to(device), lab.to(device)
            with _autocast(device, use_amp):
                out = model(inp, labels=lab)
            loss_sum += float(out["loss_sum"].item())
            tokens += float(out["n_tokens"].item())
    model.train()
    ls = all_reduce_sum(loss_sum, device)
    nt = all_reduce_sum(tokens, device)
    return ls / max(1.0, nt)


def train_sft(cfg: dict, *, base_checkpoint: str | Path, tokenizer_hash: str = "",
              out_dir: str | Path | None = None, smoke: bool = False,
              resume: str | None = None) -> dict:
    rank, world, local_rank, device = setup_distributed()
    seed = int(cfg.get("seed", 42))
    seed_everything(seed, rank)
    from ..config import ModelConfig
    base_payload = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    model_cfg_dict = base_payload.get("model_config") or {}
    model_cfg = ModelConfig(**{k: v for k, v in model_cfg_dict.items()
                               if k in ModelConfig.__dataclass_fields__})
    model_cfg.validate()
    if base_payload.get("extra", {}).get("tokenizer_sha256") and tokenizer_hash and \
            base_payload["extra"]["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("SFT tokenizer hash does not match base checkpoint tokenizer hash")
    tokenizer_hash = tokenizer_hash or base_payload.get("extra", {}).get("tokenizer_sha256", "")

    data_dir = Path(cfg.get("sft_data_dir", "data/sft"))
    max_len = int(cfg.get("max_seq_len", 4096))
    train_ds = SFTDataset(data_dir / "train.jsonl", max_seq_len=max_len)
    val_ds = SFTDataset(data_dir / "validation.jsonl", max_seq_len=max_len)
    if len(train_ds) == 0:
        raise SystemExit(f"empty SFT training split at {data_dir / 'train.jsonl'}")
    if smoke:
        train_ds.index = train_ds.index[:min(len(train_ds.index), 32)]
        if len(val_ds.index) > 8:
            val_ds.index = val_ds.index[:8]

    model = TransformerLM(model_cfg).to(device)
    state = base_payload["model"]
    missing = model.load_state_dict(state, strict=True)
    del base_payload
    if world > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    output_device=local_rank if device.type == "cuda" else None,
                    gradient_as_bucket_view=True)
    raw_model = model.module if hasattr(model, "module") else model
    optimizer = build_optimizer(raw_model, cfg)
    opt_cfg = cfg.get("optimizer", {})
    peak_lr = float(opt_cfg.get("lr", 5e-5))
    warmup_frac = float(opt_cfg.get("warmup_fraction", 0.03))
    min_lr_ratio = float(opt_cfg.get("min_lr_ratio", 0.1))
    grad_clip = float(opt_cfg.get("grad_clip", 1.0))
    batch_cfg = cfg.get("batch", {})
    micro = int(batch_cfg.get("micro_batch_per_gpu", 1))
    accum = int(batch_cfg.get("grad_accum_steps", 4))
    use_amp = str(cfg.get("precision", "fp16")).lower() == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    out_dir = Path(out_dir or cfg.get("out_dir", "runs/sft"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "logs" / "sft.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(rec: dict) -> None:
        if rank != 0:
            return
        line = json.dumps(rec, ensure_ascii=False)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    epochs = int(cfg.get("epochs", 1)) if not smoke else 1
    step = 0
    tokens_applied = 0
    max_tokens = int(cfg.get("max_tokens", 0)) if not smoke else 4096
    tokens_per_epoch = train_ds.token_count()
    total_budget = max_tokens if max_tokens > 0 else max(1, tokens_per_epoch * epochs)
    log_every = int(cfg.get("logging", {}).get("log_every_steps", 20))
    eval_every = int(cfg.get("logging", {}).get("eval_every_steps", 200))
    save_every = int(cfg.get("checkpoint", {}).get("save_every_steps", 200))
    train_cfg_snapshot = {"config": cfg, "model_config": model_config_to_dict(model_cfg),
                          "base_checkpoint": str(base_checkpoint),
                          "tokenizer_sha256": tokenizer_hash, "smoke": smoke}
    extra = {
        "stage": "sft", "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": __import__("hashlib").sha256(Path(base_checkpoint).read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_hash, "hardware": hardware_summary(),
        "assistant_only_loss": bool(cfg.get("assistant_only_loss", True)),
    }
    resume_epoch = 0
    resume_step_in_epoch = 0
    if resume:
        payload = load_checkpoint(resume, model=model, optimizer=optimizer, scaler=scaler,
                                  rank=rank, world=world)
        step = int(payload["global_step"])
        tokens_applied = int(payload["tokens_applied"])
        sampler = payload.get("sampler_state") or {}
        resume_epoch = int(sampler.get("epoch", 0))
        resume_step_in_epoch = int(sampler.get("step_in_epoch", 0))

    model.train()
    done = False
    for epoch in range(epochs):
        if epoch < resume_epoch:
            continue
        rng = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(train_ds), generator=rng).tolist()
        # Every rank gets a contiguous distinct shard per optimizer step.
        total_blocks = len(order)
        pos_per_step = world * micro * accum
        # Drop the final incomplete step so every rank runs identical DDP steps.
        n_steps = total_blocks // pos_per_step
        start_s = resume_step_in_epoch if epoch == resume_epoch else 0
        for s in range(start_s, n_steps):
            if max_tokens and tokens_applied >= max_tokens:
                done = True
                break
            batches = []
            local_tokens = 0
            for mi in range(accum):
                batch_rows = []
                for m in range(micro):
                    pos = s * pos_per_step + rank * micro * accum + mi * micro + m
                    if pos < total_blocks:
                        batch_rows.append(train_ds[order[pos]])
                if not batch_rows:
                    continue
                inp, lab = collate_sft(batch_rows, pad_id=0)
                local_tokens += int((lab != -100).sum().item())
                batches.append((inp, lab))
            global_tokens = int(all_reduce_sum(local_tokens, device))
            if global_tokens <= 0:
                continue
            lr = lr_at_tokens(
                min(total_budget, tokens_applied + global_tokens),
                total_budget, peak_lr, warmup_frac, min_lr_ratio,
            )
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for mi, (inp, lab) in enumerate(batches):
                inp, lab = inp.to(device), lab.to(device)
                from contextlib import nullcontext
                sync = model.no_sync() if (world > 1 and mi < len(batches) - 1) else nullcontext()
                with sync:
                    with _autocast(device, use_amp):
                        out = model(inp, labels=lab)
                        # DDP averages grads across ranks; sum-loss is scaled by world/global_tokens.
                        loss = out["loss_sum"] * (float(world) / global_tokens)
                    if scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                loss_sum += float(out["loss_sum"].item())
            if scaler:
                scaler.unscale_(optimizer)
            gn = float(torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad], grad_clip))
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_applied += global_tokens
            if step % log_every == 0 or tokens_applied >= (max_tokens or 10**18):
                log({"event": "sft_step", "step": step, "epoch": epoch,
                     "tokens_applied": tokens_applied, "loss": loss_sum / max(1, global_tokens),
                     "lr": lr, "grad_norm": gn})
            if step % eval_every == 0 and len(val_ds):
                vl = _evaluate_sft(model, val_ds, device, use_amp=use_amp,
                                   max_batches=16, rank=rank, world=world)
                log({"event": "sft_eval", "step": step, "val_loss": vl,
                     "tokens_applied": tokens_applied})
            if step % save_every == 0 or (max_tokens and tokens_applied >= max_tokens):
                save_checkpoint(
                    ckpt_dir / "latest.pt", model=model, optimizer=optimizer, scaler=scaler,
                    tokens_applied=tokens_applied, global_step=step,
                    attempted_tokens=tokens_applied, model_cfg=model_config_to_dict(model_cfg),
                    train_cfg=train_cfg_snapshot, sampler_state={"epoch": epoch, "step_in_epoch": s + 1},
                    rank=rank, world=world, extra=extra,
                )
                if world > 1:
                    dist.barrier()
        if done:
            break

    vl = _evaluate_sft(model, val_ds, device, use_amp=use_amp,
                       max_batches=32, rank=rank, world=world) if len(val_ds) else float("nan")
    save_checkpoint(
        ckpt_dir / "final.pt", model=model, optimizer=optimizer, scaler=scaler,
        tokens_applied=tokens_applied, global_step=step, attempted_tokens=tokens_applied,
        model_cfg=model_config_to_dict(model_cfg), train_cfg=train_cfg_snapshot,
        sampler_state={"epoch": epochs, "step_in_epoch": 0}, rank=rank, world=world, extra=extra,
    )
    summary = {
        "stage": "sft", "steps": step, "tokens_applied": tokens_applied,
        "val_loss": vl, "final_checkpoint": str(ckpt_dir / "final.pt"),
        "base_checkpoint": str(base_checkpoint), "smoke": smoke,
    }
    if rank == 0:
        (out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log({"event": "sft_done", **summary})
    cleanup_distributed()
    return summary
