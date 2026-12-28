# Ticker trainer — launched by torchrun from the Kaggle notebook (T4 x2).
# Supports two-stage training (pretrain -> sft), sharded uint16 token caches,
# document-aware causal masking + RoPE reset, epoch-based shuffled sampling,
# async CPU->GPU prefetching, deterministic/domain validation, and live eval samples.
import contextlib
import json
import math
import os
import pickle
import queue
import sys
import threading
import time

import torch
import torch.distributed as dist
import torch.nn as nn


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


def atomic_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp, path)


def atomic_torch_save(payload, path):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


class AsyncPrefetcher:
    """Prefetch CPU batches on a background thread with optional CUDA pinning."""

    def __init__(self, next_batch_fn, use_cuda=False, buffer_size=4):
        self._fn = next_batch_fn
        self._use_cuda = use_cuda
        self._q = queue.Queue(maxsize=max(1, buffer_size))
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                batch = self._fn()
                if self._use_cuda:
                    batch = tuple(t.pin_memory() if torch.is_tensor(t) else t for t in batch)
                while not self._stop.is_set():
                    try:
                        self._q.put(batch, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self._error = e
            self._stop.set()

    def next(self):
        while True:
            if self._error is not None:
                raise self._error
            try:
                return self._q.get(timeout=0.5)
            except queue.Empty:
                continue

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class _MemmapArrayDataset:
    """Pure-PyTorch adapter for legacy flat train.bin/val.bin arrays."""

    def __init__(self, data_path, mask_path=None, dtype=None):
        dtype_name = str(dtype) if dtype is not None else "uint16"
        self.storage_dtype = torch.int16 if "16" in dtype_name else torch.int32
        elem = 2 if self.storage_dtype == torch.int16 else 4
        n_tokens = os.path.getsize(data_path) // elem
        self.data = torch.from_file(data_path, shared=False, size=n_tokens, dtype=self.storage_dtype)
        if mask_path and os.path.exists(mask_path):
            m_n = os.path.getsize(mask_path)
            self.mask = torch.from_file(mask_path, shared=False, size=m_n, dtype=torch.uint8)
        else:
            self.mask = None
        self.fingerprint = None
        self.domain = "default"

    def __len__(self):
        return int(self.data.numel())

    def _pack_starts(self, starts, block_size, doc_boundary_id=None, need_mask=True):
        from data_cache import compute_doc_ids, unpack_tokens

        starts_list = starts.tolist() if torch.is_tensor(starts) else list(starts)
        B = len(starts_list)
        T = int(block_size)
        x = torch.empty((B, T), dtype=self.storage_dtype)
        y = torch.empty((B, T), dtype=self.storage_dtype)
        m = torch.empty((B, T), dtype=torch.uint8) if need_mask else None
        for i, s in enumerate(starts_list):
            s = int(s)
            x[i] = self.data[s:s + T]
            y[i] = self.data[s + 1:s + 1 + T]
            if need_mask:
                if self.mask is not None:
                    m[i] = self.mask[s + 1:s + 1 + T]
                else:
                    m[i] = 1
        if doc_boundary_id is not None:
            d = compute_doc_ids(unpack_tokens(x), doc_boundary_id)
            return x, y, m, d
        return x, y, m

    def get_val_batches(self, batch_size, block_size, n_batches, seed=1337, doc_boundary_id=None, need_mask=True):
        max_start = len(self.data) - block_size - 1
        if max_start <= 0:
            raise ValueError("dataset smaller than block size")
        total = max(1, n_batches * batch_size)
        if max_start >= total:
            starts = torch.linspace(0, max_start - 1, steps=total, dtype=torch.float64).long()
        else:
            g = torch.Generator().manual_seed(int(seed))
            starts = torch.randint(0, max_start, (total,), generator=g)
        out = []
        for i in range(n_batches):
            chunk = starts[i * batch_size:(i + 1) * batch_size]
            if len(chunk) < batch_size:
                break
            out.append(self._pack_starts(chunk, block_size, doc_boundary_id=doc_boundary_id, need_mask=need_mask))
        return out


def _load_dataset_pair(CFG, data_dir):
    from data_cache import load_cache

    train_cache_dir = CFG.get("train_cache_dir")
    val_cache_dir = CFG.get("val_cache_dir")
    if train_cache_dir and os.path.exists(os.path.join(train_cache_dir, "metadata.json")):
        train_ds = load_cache(train_cache_dir)
        val_ds = load_cache(val_cache_dir) if (val_cache_dir and os.path.exists(os.path.join(val_cache_dir, "metadata.json"))) else train_ds
        dataset_tokens = int(len(train_ds) + (len(val_ds) if val_ds is not train_ds else 0))
        return train_ds, val_ds, dataset_tokens, train_ds.fingerprint

    dtype = "uint32"
    meta_path = os.path.join(data_dir, "meta.pkl")
    dataset_tokens = None
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        dataset_tokens = int(meta["n_tokens"]) if "n_tokens" in meta else None
        if meta.get("dtype"):
            dtype = str(meta["dtype"])
    train_ds = _MemmapArrayDataset(
        os.path.join(data_dir, "train.bin"),
        os.path.join(data_dir, "train_mask.bin"),
        dtype=dtype,
    )
    val_ds = _MemmapArrayDataset(
        os.path.join(data_dir, "val.bin"),
        os.path.join(data_dir, "val_mask.bin"),
        dtype=dtype,
    )
    if dataset_tokens is None:
        dataset_tokens = int(len(train_ds) + len(val_ds))
    return train_ds, val_ds, dataset_tokens, None


def _load_domain_val_datasets(CFG):
    from data_cache import load_cache
    domain_dirs = CFG.get("val_cache_dirs") or {}
    out = {}
    for name, d in domain_dirs.items():
        if d and os.path.exists(os.path.join(d, "metadata.json")):
            out[name] = load_cache(d)
    return out


def _reduce_mean(val, device, world):
    if val is None:
        return None
    t = torch.tensor([float(val)], device=device, dtype=torch.float32)
    if world > 1:
        dist.all_reduce(t)
        t /= world
    return float(t.item())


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

    from model import GPT, probe_fused_ce, ce_backend_name, ce_probe_notes
    from data_cache import EpochBatchSampler, unpack_tokens
    from evaluation import avg_repetition, eval_loss_deterministic, generate_samples, git_sha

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

    torch.manual_seed(seed + rank * 1013)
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
        if is_main:
            print("amp dtype:", amp_dtype, flush=True)
            print("fused CE backend:", ce_backend_name(), flush=True)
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

    metrics_file = os.path.join(work_dir, CFG.get("metrics_file", "metrics.json"))
    latest_path = os.path.join(work_dir, CFG.get("latest_file") or "latest.pt")
    best_path = os.path.join(work_dir, CFG.get("best_file") or "best.pt")
    final_path = os.path.join(work_dir, CFG.get("final_file") or "final.pt")
    model_name = CFG.get("model_name", "Ticker")
    model_version = CFG.get("model_version")

    train_ds, val_ds, dataset_tokens, dataset_fp = _load_dataset_pair(CFG, data_dir)
    domain_val_ds = _load_domain_val_datasets(CFG)

    prose_replay_every = int(CFG.get("prose_replay_every", 0) or 0)
    prose_replay_ds = None
    prose_replay_dir = CFG.get("prose_replay_train_cache_dir")
    if prose_replay_every > 0 and prose_replay_dir and os.path.exists(os.path.join(prose_replay_dir, "metadata.json")):
        from data_cache import load_cache
        prose_replay_ds = load_cache(prose_replay_dir)

    tokenizer_fp = None
    eval_tok = None
    if eval_samples_enabled:
        try:
            from tokenizer import ConversationalTokenizer
            eval_tok = ConversationalTokenizer()
            tokenizer_fp = eval_tok.fingerprint()
        except Exception as e:
            eval_samples_enabled = False
            if is_main:
                print("eval_samples disabled (tokenizer load failed):", e, flush=True)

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

    if os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        compatible = (
            ck.get("config") == M
            and ck.get("stage", stage) == stage
            and ck.get("tokenizer_version") == tokenizer_version
            and ck.get("loss_mode") == loss_mode
        )
        if compatible:
            state = {k.removeprefix("_orig_mod."): v for k, v in ck["model_state"].items()}
            raw.load_state_dict(state)
            pending_opt_state = ck.get("optimizer_state")
            pending_scaler_state = ck.get("scaler_state")
            start_step = int(ck.get("step", 0)) + 1
            best_val = float(ck.get("best_val", float("inf")))
            history = ck.get("history", []) or []
            resumed = True
            if is_main:
                print(f"[{stage}] resuming from step {start_step}", flush=True)
        elif is_main:
            print(f"[{stage}] latest checkpoint incompatible with this stage; starting from init", flush=True)
    if not resumed and CFG.get("init_from") and os.path.exists(CFG["init_from"]):
        # Warm-start (continuation pretrain or SFT): load weights only, fresh optimizer/step.
        ck = torch.load(CFG["init_from"], map_location="cpu", weights_only=False)
        state = {k.removeprefix("_orig_mod."): v for k, v in ck["model_state"].items()}
        raw.load_state_dict(state)
        if is_main:
            print(f"[{stage}] initialized weights from {CFG['init_from']}", flush=True)

    train_model = raw
    if CFG.get("compile", False):
        try:
            torch._dynamo.config.suppress_errors = True
            train_model = torch.compile(raw)
            if is_main:
                print("torch.compile enabled", flush=True)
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

    n_eval = max(1, eval_batches // max(1, world))
    val_batches = val_ds.get_val_batches(
        batch_size=batch,
        block_size=block,
        n_batches=n_eval,
        seed=seed + rank,
        doc_boundary_id=doc_boundary_id,
        need_mask=need_mask,
    )
    domain_val_batches = {
        name: ds.get_val_batches(
            batch_size=batch,
            block_size=block,
            n_batches=n_eval,
            seed=seed + rank,
            doc_boundary_id=doc_boundary_id,
            need_mask=(name == "chat" and stage == "sft"),
        )
        for name, ds in domain_val_ds.items()
    }

    sampler = EpochBatchSampler(
        train_ds,
        block_size=block,
        batch_size=batch,
        seed=seed,
        rank=rank,
        world_size=world,
        doc_boundary_id=doc_boundary_id,
        need_mask=need_mask,
    )
    prefetcher = AsyncPrefetcher(sampler.next_batch, use_cuda=use_cuda, buffer_size=4)
    prose_sampler = None
    prose_prefetcher = None
    if prose_replay_ds is not None:
        prose_sampler = EpochBatchSampler(
            prose_replay_ds,
            block_size=block,
            batch_size=batch,
            seed=seed + 7919,
            rank=rank,
            world_size=world,
            doc_boundary_id=doc_boundary_id,
            need_mask=False,
        )
        prose_prefetcher = AsyncPrefetcher(prose_sampler.next_batch, use_cuda=use_cuda, buffer_size=4)

    tokens_per_step = batch * grad_accum * block * world
    total_tokens = max_steps * tokens_per_step

    if use_cuda:
        gpu_name = torch.cuda.get_device_name(local_rank)
        gpu_label = f"{gpu_name} x{world}" if world > 1 else gpu_name
    else:
        gpu_label = "cpu"

    if is_main:
        print(
            f"Ticker [{stage}] | params {n_params / 1e6:.1f}M | dropout {M.get('dropout')} | "
            f"block {block} | qk_norm {M.get('qk_norm')} | doc_mask {use_doc_mask} | "
            f"gpus {world} | batch/step {tokens_per_step} tokens | "
            f"dataset {dataset_tokens / 1e6:.1f}M tokens | planned {total_tokens / 1e6:.1f}M tokens",
            flush=True,
        )
        meta = {
            "model": model_name,
            "model_version": model_version,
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
        }
        print("LIVE_META " + json.dumps(meta, separators=(",", ":")), flush=True)

    def make_payload(status, step, metric, latest_samples=None):
        return {
            "status": status,
            "model": model_name,
            "model_version": model_version,
            "stage": stage,
            "latest": metric,
            "history": history,
            "best_val": best_val if best_val != float("inf") else None,
            "n_params": n_params,
            "step": step,
            "total_steps": max_steps,
            "n_tokens": dataset_tokens,
            "train_tokens": int(len(train_ds)),
            "val_tokens": int(len(val_ds)),
            "tokens_seen": metric["tokens_seen"] if metric else None,
            "tokens_total": total_tokens,
            "tokens_remaining": metric["tokens_remaining"] if metric else None,
            "grad_clip": grad_clip,
            "git_sha": run_git_sha,
            "dataset_fingerprint": dataset_fp,
            "tokenizer_fingerprint": tokenizer_fp,
            "samples": latest_samples,
            "gpu": gpu_label,
            "gpu_count": world,
        }

    def base_ckpt(step):
        return {
            "model_state": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
            "config": M,
            "model_name": model_name,
            "model_version": model_version,
            "stage": stage,
            "step": step,
            "best_val": best_val,
            "tokenizer_version": tokenizer_version,
            "tokenizer_fingerprint": tokenizer_fp,
            "dataset_fingerprint": dataset_fp,
            "loss_mode": loss_mode,
            "checkpoint_version": checkpoint_version,
            "git_sha": run_git_sha,
        }

    empty_ctx = contextlib.nullcontext
    latest_samples = None
    last_gpu_mems = [0.0] * world
    last_gpu_mem = 0.0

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
            accum_loss = torch.zeros((), device=device)
            base_loss_sum = torch.zeros((), device=device)
            replay_loss_sum = torch.zeros((), device=device)
            base_count = 0
            replay_count = 0
            # Avoid per-step cuda.synchronize() stalls; time asynchronously between steps.
            step_t0 = time.time()

            for micro in range(grad_accum):
                global_micro = (step - 1) * grad_accum + micro
                use_replay = (
                    prose_prefetcher is not None
                    and prose_replay_every > 0
                    and (global_micro % prose_replay_every) == (prose_replay_every - 1)
                )
                b = (prose_prefetcher if use_replay else prefetcher).next()
                if len(b) == 4:
                    x, y, m, d = b
                    d = d.to(device, non_blocking=use_cuda)
                else:
                    x, y, m = b
                    d = None
                x = x.to(device, non_blocking=use_cuda)
                y = y.to(device, non_blocking=use_cuda)
                if x.dtype in (torch.int16, torch.int32):
                    x = unpack_tokens(x)
                if y.dtype in (torch.int16, torch.int32):
                    y = unpack_tokens(y)
                mask = m.to(device, non_blocking=use_cuda) if (need_mask and m is not None) else None
                ctx = ddp.no_sync() if (world > 1 and micro < grad_accum - 1) else empty_ctx()
                with ctx:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        _, loss, _ = ddp(
                            x, y, loss_mask=mask, doc_ids=d, return_logits=False
                        )
                        loss_raw = loss.mean()
                        loss = loss_raw / grad_accum
                    scaler.scale(loss).backward()
                loss_val = loss_raw.detach().float()
                accum_loss = accum_loss + loss_val
                if use_replay:
                    replay_loss_sum = replay_loss_sum + loss_val
                    replay_count += 1
                else:
                    base_loss_sum = base_loss_sum + loss_val
                    base_count += 1

            if use_cuda:
                scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), grad_clip)
            if use_cuda:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

            is_eval = (step % eval_interval == 0 or step == max_steps)
            # .item() synchronizes the stream; measure true end-to-end step time.
            train_loss = float((accum_loss / grad_accum).item())
            if use_cuda and (step == start_step or step % 25 == 0 or is_eval):
                torch.cuda.synchronize()
            step_time = time.time() - step_t0
            tokens_seen = step * tokens_per_step
            if use_cuda and (step == start_step or step % 50 == 0 or is_eval):
                last_gpu_mem = float(torch.cuda.max_memory_allocated(local_rank) / 1e9)
                last_gpu_mems = [last_gpu_mem]
                if world > 1:
                    gathered = [None] * world
                    dist.all_gather_object(gathered, last_gpu_mem)
                    last_gpu_mems = [float(v) if v is not None else 0.0 for v in gathered]
            if prose_prefetcher is not None:
                train_chat_loss = float((base_loss_sum / max(1, base_count)).item()) if base_count else None
                train_prose_loss = float((replay_loss_sum / max(1, replay_count)).item()) if replay_count else None
            elif stage.startswith("pretrain"):
                train_chat_loss = None
                train_prose_loss = train_loss
            else:
                train_chat_loss = train_loss
                train_prose_loss = None
            metric = {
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
            }

            if is_eval:
                raw.eval()
                vl = eval_loss_deterministic(raw, val_batches, device, use_cuda=use_cuda, loss_mode=loss_mode, amp_dtype=amp_dtype)
                val_loss = _reduce_mean(vl, device, world)
                metric["val_loss"] = val_loss
                main_val_dir = os.path.abspath(CFG.get("val_cache_dir", ""))
                dom_dirs = CFG.get("val_cache_dirs") or {}
                for dom_name, dom_batches in domain_val_batches.items():
                    ddir = dom_dirs.get(dom_name)
                    if ddir and os.path.abspath(ddir) == main_val_dir:
                        # Same cache/loss mode as the main validation set: reuse.
                        metric[f"val_loss_{dom_name}"] = val_loss
                        continue
                    dom_mode = "assistant_only" if (dom_name == "chat" and stage == "sft") else "all_tokens"
                    dvl = eval_loss_deterministic(raw, dom_batches, device, use_cuda=use_cuda, loss_mode=dom_mode, amp_dtype=amp_dtype)
                    metric[f"val_loss_{dom_name}"] = _reduce_mean(dvl, device, world)

                if is_main:
                    should_sample = eval_samples_enabled and eval_tok is not None and (
                        step % eval_samples_interval == 0 or step == max_steps
                    )
                    if should_sample:
                        latest_samples = generate_samples(
                            raw,
                            eval_tok,
                            device=device,
                            max_new_tokens=int(CFG.get("eval_max_new_tokens", 128)),
                            temperature=float(CFG.get("eval_temperature", 0.8)),
                            top_k=int(CFG.get("eval_top_k", 50)),
                            top_p=float(CFG.get("eval_top_p", 0.95)),
                            min_p=float(CFG.get("eval_min_p", 0.05)),
                            repetition_penalty=float(CFG.get("eval_repetition_penalty", 1.1)),
                            limit=int(eval_samples_limit) if eval_samples_limit else None,
                            seed=seed + step,
                        )
                        metric["avg_repetition"] = round(avg_repetition(latest_samples), 4)
                        metric["samples_fresh"] = True
                    else:
                        metric["samples_fresh"] = False

                    prose_txt = ""
                    if metric.get("val_loss_prose") is not None:
                        prose_txt = f" | prose {metric['val_loss_prose']:.4f}"
                    print(
                        f"[{stage}] step {step}/{max_steps} | train {train_loss:.4f} | val {val_loss:.4f}{prose_txt} | "
                        f"lr {lr:.2e} | gnorm {metric['grad_norm']:.2f} | "
                        f"{metric['tokens_per_sec']:.0f} tok/s | tokens {tokens_seen / 1e6:.1f}M",
                        flush=True,
                    )
                    if val_loss is not None and val_loss < best_val:
                        best_val = val_loss
                        atomic_torch_save(base_ckpt(step), best_path)
                        print(f"  saved {os.path.basename(best_path)}", flush=True)

            if is_main:
                live = dict(metric)
                live["best_val"] = float(best_val) if best_val != float("inf") else None
                # Attach only freshly generated samples to avoid stale-sample confusion.
                if metric.get("samples_fresh") and latest_samples is not None and metric["val_loss"] is not None:
                    live["samples"] = latest_samples
                print("LIVE_METRIC " + json.dumps(live, separators=(",", ":")), flush=True)
                history.append(metric)
                should_save = (step % save_interval == 0 or step == max_steps)
                should_flush_metrics = (
                    step == start_step
                    or step % 10 == 0
                    or step % eval_interval == 0
                    or should_save
                )
                if should_flush_metrics:
                    atomic_json(metrics_file, make_payload("training", step, metric, latest_samples=latest_samples))
                if should_save:
                    ckpt = base_ckpt(step)
                    ckpt["history"] = history
                    ckpt["optimizer_state"] = opt.state_dict()
                    ckpt["scaler_state"] = scaler.state_dict()
                    atomic_torch_save(ckpt, latest_path)

        if is_main:
            metric = history[-1] if history else None
            if metric is not None:
                ckpt = base_ckpt(max_steps)
                ckpt["history"] = history
                atomic_torch_save(ckpt, final_path)
                atomic_json(metrics_file, make_payload("done", max_steps, metric, latest_samples=latest_samples))
                live = dict(metric)
                live["best_val"] = float(best_val) if best_val != float("inf") else None
                if latest_samples is not None:
                    live["samples"] = latest_samples
                print("LIVE_DONE " + json.dumps(live, separators=(",", ":")), flush=True)
            print(f"[{stage}] training done, best val loss: {best_val}", flush=True)
    finally:
        prefetcher.close()
        if prose_prefetcher is not None:
            prose_prefetcher.close()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
