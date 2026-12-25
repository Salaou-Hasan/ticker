"""Persistent, sharded, memory-mapped uint16 token cache with document IDs."""

import bisect
import hashlib
import json
import os
import uuid
import numpy as np
import torch

CACHE_FORMAT_VERSION = "2.0"


def _dtype_for_vocab(vocab_size):
    if vocab_size <= 65535:
        return np.uint16
    return np.uint32


def compute_fingerprint(dataset_id, tokenizer, loss_mode, config):
    payload = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "dataset_id": dataset_id,
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "loss_mode": loss_mode,
        "config": config,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compute_doc_ids(token_batch, boundary_token_id):
    """Build per-token integer document IDs, resetting right after boundary_token_id."""
    # token_batch: (B, T) numpy integer array
    is_end = (token_batch == boundary_token_id).astype(np.int32)
    doc_ids = np.zeros_like(is_end)
    if token_batch.shape[1] > 1:
        doc_ids[:, 1:] = np.cumsum(is_end[:, :-1], axis=1)
    return doc_ids


class CachedTokenDataset:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "metadata.json"), encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.dtype = np.dtype(self.metadata["dtype"])
        self.total_tokens = int(self.metadata["total_tokens"])
        self.shards = []
        self.mask_shards = []
        self.shard_lengths = self.metadata["shard_lengths"]
        for token_file, mask_file in self.metadata["shards"]:
            t = np.memmap(os.path.join(cache_dir, token_file), dtype=self.dtype, mode="r")
            m = np.memmap(os.path.join(cache_dir, mask_file), dtype=np.uint8, mode="r")
            self.shards.append(t)
            self.mask_shards.append(m)
        self.cumulative = []
        acc = 0
        for ln in self.shard_lengths:
            acc += ln
            self.cumulative.append(acc)

    @property
    def fingerprint(self):
        return self.metadata["fingerprint"]

    @property
    def domain(self):
        return self.metadata.get("domain", "default")

    def _locate(self, global_idx):
        i = bisect.bisect_right(self.cumulative, global_idx)
        if i >= len(self.cumulative):
            raise IndexError("global index out of range")
        prev = 0 if i == 0 else self.cumulative[i - 1]
        return i, int(global_idx - prev)

    def read_range(self, start, length):
        if start + length > self.total_tokens:
            raise IndexError("range exceeds dataset")
        out_t = np.empty(length, dtype=self.dtype)
        out_m = np.empty(length, dtype=np.uint8)
        pos = start
        remaining = length
        offset = 0
        while remaining > 0:
            shard_idx, local = self._locate(pos)
            avail = self.shard_lengths[shard_idx] - local
            take = min(avail, remaining)
            out_t[offset:offset + take] = self.shards[shard_idx][local:local + take]
            out_m[offset:offset + take] = self.mask_shards[shard_idx][local:local + take]
            pos += take
            remaining -= take
            offset += take
        return out_t, out_m

    def _read_tokens_fast(self, start, length):
        shard_idx, local = self._locate(start)
        if local + length <= self.shard_lengths[shard_idx]:
            return self.shards[shard_idx][local:local + length]
        out_t = np.empty(length, dtype=self.dtype)
        pos = start
        remaining = length
        offset = 0
        while remaining > 0:
            si, loc = self._locate(pos)
            take = min(self.shard_lengths[si] - loc, remaining)
            out_t[offset:offset + take] = self.shards[si][loc:loc + take]
            pos += take
            remaining -= take
            offset += take
        return out_t

    def _read_masks_fast(self, start, length):
        shard_idx, local = self._locate(start)
        if local + length <= self.shard_lengths[shard_idx]:
            return self.mask_shards[shard_idx][local:local + length]
        out_m = np.empty(length, dtype=np.uint8)
        pos = start
        remaining = length
        offset = 0
        while remaining > 0:
            si, loc = self._locate(pos)
            take = min(self.shard_lengths[si] - loc, remaining)
            out_m[offset:offset + take] = self.mask_shards[si][loc:loc + take]
            pos += take
            remaining -= take
            offset += take
        return out_m

    def _pack_starts(self, starts, block_size, doc_boundary_id=None, need_mask=True):
        xs = []
        ys = []
        ms = [] if need_mask else None
        for s in starts:
            s_int = int(s)
            toks = self._read_tokens_fast(s_int, block_size + 1)
            xs.append(toks[:-1])
            ys.append(toks[1:])
            if need_mask:
                masks = self._read_masks_fast(s_int, block_size + 1)
                ms.append(masks[1:])
        x_np = np.stack(xs)
        y_np = np.stack(ys)
        x = torch.from_numpy(x_np.astype(np.int64))
        y = torch.from_numpy(y_np.astype(np.int64))
        m = torch.from_numpy(np.stack(ms).astype(np.float32)) if need_mask else None
        if doc_boundary_id is not None:
            d = torch.from_numpy(compute_doc_ids(x_np, doc_boundary_id)).long()
            return x, y, m, d
        return x, y, m

    def get_batch(self, batch_size, block_size, rng=None, doc_boundary_id=None, need_mask=True):
        if rng is None:
            rng = np.random.default_rng()
        max_start = self.total_tokens - block_size - 1
        if max_start <= 0:
            raise ValueError("dataset smaller than block size")
        starts = rng.integers(0, max_start, size=batch_size)
        return self._pack_starts(starts, block_size, doc_boundary_id=doc_boundary_id, need_mask=need_mask)

    def get_val_batches(self, batch_size, block_size, n_batches, seed=1337, doc_boundary_id=None, need_mask=True):
        """Deterministic validation batches evenly spread over the dataset."""
        max_start = self.total_tokens - block_size - 1
        if max_start <= 0:
            raise ValueError("dataset smaller than block size")
        total_needed = max(1, n_batches * batch_size)
        if max_start >= total_needed:
            all_starts = np.linspace(0, max_start - 1, num=total_needed, dtype=np.int64)
        else:
            rng = np.random.default_rng(seed)
            all_starts = rng.integers(0, max_start, size=total_needed)
        batches = []
        for i in range(n_batches):
            chunk = all_starts[i * batch_size:(i + 1) * batch_size]
            if len(chunk) < batch_size:
                break
            batches.append(self._pack_starts(chunk, block_size, doc_boundary_id=doc_boundary_id, need_mask=need_mask))
        return batches

    def __len__(self):
        return self.total_tokens


class EpochBatchSampler:
    """Shuffled non-overlapping chunk sampler across DDP ranks."""

    def __init__(self, dataset, block_size, batch_size, seed=1337, rank=0, world_size=1, doc_boundary_id=None, need_mask=True):
        self.dataset = dataset
        self.block_size = int(block_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.doc_boundary_id = doc_boundary_id
        self.need_mask = bool(need_mask)
        self.n_chunks = max(0, (len(dataset) - 1) // self.block_size)
        if self.n_chunks == 0:
            raise ValueError("dataset smaller than block size")
        self.epoch = 0
        self.cursor = 0
        self._order = None
        self._reshuffle()

    def _reshuffle(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(self.n_chunks)
        # Partition chunks across DDP ranks so workers see disjoint slices.
        if self.world_size > 1:
            order = order[self.rank::self.world_size]
            if len(order) == 0:
                order = rng.permutation(self.n_chunks)
        self._order = order
        self.cursor = 0

    def next_batch(self):
        starts = []
        while len(starts) < self.batch_size:
            if self.cursor >= len(self._order):
                self.epoch += 1
                self._reshuffle()
            chunk_idx = int(self._order[self.cursor])
            self.cursor += 1
            starts.append(chunk_idx * self.block_size)
        return self.dataset._pack_starts(starts, self.block_size, doc_boundary_id=self.doc_boundary_id, need_mask=self.need_mask)


def _write_sharded_cache(items_iter, tokenizer, loss_mode, cache_dir, dataset_id, config, domain, shard_size):
    os.makedirs(cache_dir, exist_ok=True)
    fp = compute_fingerprint(dataset_id, tokenizer, loss_mode, config)
    meta_path = os.path.join(cache_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("fingerprint") == fp:
            return CachedTokenDataset(cache_dir)

    for name in os.listdir(cache_dir):
        if name.endswith(".bin"):
            try:
                os.remove(os.path.join(cache_dir, name))
            except OSError:
                pass

    dtype = _dtype_for_vocab(tokenizer.n_vocab)
    token_buffer = []
    mask_buffer = []
    shard_files = []
    shard_lengths = []
    run_id = uuid.uuid4().hex[:8]

    def flush():
        nonlocal token_buffer, mask_buffer
        if not token_buffer:
            return
        arr = np.array(token_buffer, dtype=dtype)
        marr = np.array(mask_buffer, dtype=np.uint8)
        idx = len(shard_files)
        tf = f"shard_{run_id}_{idx:04d}.bin"
        mf = f"shard_{run_id}_{idx:04d}.mask.bin"
        arr.tofile(os.path.join(cache_dir, tf))
        marr.tofile(os.path.join(cache_dir, mf))
        shard_files.append([tf, mf])
        shard_lengths.append(len(token_buffer))
        token_buffer = []
        mask_buffer = []

    for toks, masks in items_iter:
        token_buffer.extend(toks)
        mask_buffer.extend(masks)
        if len(token_buffer) >= shard_size:
            flush()
    flush()

    metadata = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "fingerprint": fp,
        "dataset_id": dataset_id,
        "domain": domain,
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "loss_mode": loss_mode,
        "config": config,
        "dtype": np.dtype(dtype).name,
        "total_tokens": int(sum(shard_lengths)),
        "shards": shard_files,
        "shard_lengths": shard_lengths,
    }
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp_meta, meta_path)
    return CachedTokenDataset(cache_dir)


def build_cache(conversations, tokenizer, loss_mode, cache_dir, dataset_id, config,
                shard_size=1_000_000, domain="chat"):
    """Tokenize structured conversations and write a persistent sharded uint16 cache."""
    import conversations as conv_mod

    def _iter():
        for conv in conversations:
            encoded = conv_mod.encode_conversation(conv, tokenizer, loss_mode)
            yield encoded["input_ids"], encoded["loss_mask"]

    return _write_sharded_cache(_iter(), tokenizer, loss_mode, cache_dir, dataset_id, config, domain, shard_size)


def build_text_cache(texts, tokenizer, cache_dir, dataset_id, config,
                     shard_size=1_000_000, domain="prose", boundary_token="<|end_conversation|>"):
    """Tokenize raw pretraining documents with boundary tokens for doc-aware masking."""
    boundary_id = tokenizer.special_tokens[boundary_token] if boundary_token in tokenizer.special_tokens else None

    def _iter():
        for text in texts:
            text = (text or "").strip()
            if not text:
                continue
            ids = tokenizer.encode(text, allowed_special="all")
            if boundary_id is not None:
                ids.append(boundary_id)
            masks = [1] * len(ids)
            yield ids, masks

    return _write_sharded_cache(_iter(), tokenizer, "all_tokens", cache_dir, dataset_id, config, domain, shard_size)


def load_cache(cache_dir, expected_fingerprint=None):
    ds = CachedTokenDataset(cache_dir)
    if expected_fingerprint is not None and ds.fingerprint != expected_fingerprint:
        raise ValueError("Cache fingerprint mismatch")
    return ds
