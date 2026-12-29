"""Data plan for the trainer: datasets, validation batches, samplers and replay."""
import json
import os
import queue
import threading

import torch

from data_cache import EpochBatchSampler, LegacyMemmapDataset, load_cache, unpack_tokens


class MicrobatchLossAccumulator:
    """Accumulate base (non-replay) and prose-replay microbatch losses on device.

    Values may be GPU tensors; nothing is read back to the host until the
    trainer builds the step metric once.
    """

    def __init__(self):
        self.base_sum = None
        self.base_count = 0
        self.replay_sum = None
        self.replay_count = 0

    def add_base(self, value) -> None:
        self.base_sum = value if self.base_sum is None else self.base_sum + value
        self.base_count += 1

    def add_replay(self, value) -> None:
        self.replay_sum = value if self.replay_sum is None else self.replay_sum + value
        self.replay_count += 1

    def base_mean(self):
        if self.base_count == 0:
            return None
        return self.base_sum / self.base_count

    def replay_mean(self):
        if self.replay_count == 0:
            return None
        return self.replay_sum / self.replay_count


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


def load_dataset_pair(CFG, data_dir):
    train_cache_dir = CFG.get("train_cache_dir")
    val_cache_dir = CFG.get("val_cache_dir")
    if train_cache_dir and os.path.exists(os.path.join(train_cache_dir, "metadata.json")):
        train_ds = load_cache(train_cache_dir)
        val_ds = load_cache(val_cache_dir) if (val_cache_dir and os.path.exists(os.path.join(val_cache_dir, "metadata.json"))) else train_ds
        dataset_tokens = int(len(train_ds) + (len(val_ds) if val_ds is not train_ds else 0))
        return train_ds, val_ds, dataset_tokens, train_ds.fingerprint

    dtype = "uint32"
    dataset_tokens = None
    meta_json = os.path.join(data_dir, "meta.json")
    meta_pkl = os.path.join(data_dir, "meta.pkl")
    meta = None
    if os.path.exists(meta_json):
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
    elif os.path.exists(meta_pkl):
        raise RuntimeError(
            f"Refusing to load legacy pickle metadata at {meta_pkl}. "
            "Convert cache metadata to JSON (meta.json) before loading."
        )
    if isinstance(meta, dict):
        dataset_tokens = int(meta["n_tokens"]) if "n_tokens" in meta else None
        if meta.get("dtype"):
            dtype = str(meta["dtype"])
    train_ds = LegacyMemmapDataset(
        os.path.join(data_dir, "train.bin"),
        os.path.join(data_dir, "train_mask.bin"),
        dtype=dtype,
    )
    val_ds = LegacyMemmapDataset(
        os.path.join(data_dir, "val.bin"),
        os.path.join(data_dir, "val_mask.bin"),
        dtype=dtype,
    )
    if dataset_tokens is None:
        dataset_tokens = int(len(train_ds) + len(val_ds))
    return train_ds, val_ds, dataset_tokens, None


def load_domain_val_datasets(CFG):
    domain_dirs = CFG.get("val_cache_dirs") or {}
    out = {}
    for name, d in domain_dirs.items():
        if d and os.path.exists(os.path.join(d, "metadata.json")):
            out[name] = load_cache(d)
    return out


class DataPlan:
    """All train/val/replay data sources and batchers for one training stage."""

    def __init__(self, CFG, data_dir, block, batch, eval_batches, seed, rank, world,
                 stage, doc_boundary_id, need_mask, use_cuda):
        self.train_ds, self.val_ds, self.dataset_tokens, self.dataset_fp = load_dataset_pair(CFG, data_dir)
        self.domain_val_ds = load_domain_val_datasets(CFG)
        self.prose_replay_every = int(CFG.get("prose_replay_every", 0) or 0)
        prose_replay_ds = None
        prose_replay_dir = CFG.get("prose_replay_train_cache_dir")
        if (
            self.prose_replay_every > 0
            and prose_replay_dir
            and os.path.exists(os.path.join(prose_replay_dir, "metadata.json"))
        ):
            prose_replay_ds = load_cache(prose_replay_dir)

        n_eval = max(1, eval_batches // max(1, world))
        self.val_batches = self.val_ds.get_val_batches(
            batch_size=batch,
            block_size=block,
            n_batches=n_eval,
            seed=seed + rank,
            doc_boundary_id=doc_boundary_id,
            need_mask=need_mask,
        )
        self.domain_val_batches = {
            name: ds.get_val_batches(
                batch_size=batch,
                block_size=block,
                n_batches=n_eval,
                seed=seed + rank,
                doc_boundary_id=doc_boundary_id,
                need_mask=(name == "chat" and stage == "sft"),
            )
            for name, ds in self.domain_val_ds.items()
        }

        self.sampler = EpochBatchSampler(
            self.train_ds,
            block_size=block,
            batch_size=batch,
            seed=seed,
            rank=rank,
            world_size=world,
            doc_boundary_id=doc_boundary_id,
            need_mask=need_mask,
        )
        self.prefetcher = AsyncPrefetcher(self.sampler.next_batch, use_cuda=use_cuda, buffer_size=8)
        self.prose_prefetcher = None
        if prose_replay_ds is not None:
            self.prose_sampler = EpochBatchSampler(
                prose_replay_ds,
                block_size=block,
                batch_size=batch,
                seed=seed + 7919,
                rank=rank,
                world_size=world,
                doc_boundary_id=doc_boundary_id,
                need_mask=False,
            )
            self.prose_prefetcher = AsyncPrefetcher(
                self.prose_sampler.next_batch, use_cuda=use_cuda, buffer_size=8
            )

    @property
    def has_replay(self):
        return self.prose_prefetcher is not None

    def next_batch(self, global_micro, device, use_cuda, need_mask):
        use_replay = (
            self.prose_prefetcher is not None
            and self.prose_replay_every > 0
            and (global_micro % self.prose_replay_every) == (self.prose_replay_every - 1)
        )
        b = (self.prose_prefetcher if use_replay else self.prefetcher).next()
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
        return x, y, mask, d, use_replay

    def close(self):
        self.prefetcher.close()
        if self.prose_prefetcher is not None:
            self.prose_prefetcher.close()
