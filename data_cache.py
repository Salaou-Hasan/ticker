"""Persistent, sharded, memory-mapped token cache (pure PyTorch, no NumPy).

Tokens are stored as uint16 raw bytes (vocabulary fits in 16 bits) and mapped
into PyTorch via signed ``torch.int16`` bit patterns, which every PyTorch/CUDA
op supports. Use :func:`unpack_tokens` to recover int64 token ids on device.

Format version 3.0:
- Tokens: raw uint16 (viewed as int16 bit patterns in PyTorch).
- Masks: optional uint8 shards (omitted for all_tokens/pretrain caches).
- Shards written through a writable mmap in buffered chunks (no Python list
  of the whole dataset, no NumPy).
"""

import bisect
import hashlib
import json
import mmap
import os
import uuid

import torch

CACHE_FORMAT_VERSION = "3.0"


def _storage_dtype_for_vocab(vocab_size):
    # Store raw uint16 bits (PyTorch supports int16 everywhere, uint16 does not
    # have full CUDA op coverage). Vocab <= 65535 fits in 16 bits.
    if vocab_size <= 65536:
        return torch.int16
    return torch.int32  # vocab <= 2**31-1; signed storage is plenty


def _dtype_name(storage_dtype):
    return "uint16" if storage_dtype == torch.int16 else "uint32"


def _storage_dtype_from_name(name):
    if name == "uint16":
        return torch.int16
    if name == "uint32":
        return torch.int32
    raise ValueError(f"Unsupported cache dtype: {name}")


def unpack_tokens(tokens):
    """Convert raw signed storage tokens (int16/int32) to int64 token ids."""
    if tokens.dtype == torch.int16:
        return (tokens.to(torch.int32) & 0xFFFF).long()
    return tokens.long()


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
    is_end = (token_batch == boundary_token_id).to(torch.int32)
    doc_ids = torch.zeros_like(is_end)
    if token_batch.shape[1] > 1:
        doc_ids[:, 1:] = torch.cumsum(is_end[:, :-1], dim=1)
    return doc_ids


def _write_raw_tensor(path, tensor):
    """Write a contiguous CPU tensor to a raw binary file via a writable mmap."""
    t = tensor.contiguous()
    n = int(t.numel())
    nbytes = n * t.element_size()
    with open(path, "wb") as f:
        f.truncate(nbytes)
    if nbytes == 0:
        return
    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), nbytes)
        try:
            buf = torch.frombuffer(mm, dtype=t.dtype, count=n)
            buf.copy_(t)
            del buf
            mm.flush()
        finally:
            mm.close()


class TokenDataset:
    """Batch packing, doc-id masking and validation batches over a token store.

    Storage adapters only provide ``total_tokens``, ``storage_dtype``,
    ``has_masks`` and the two read methods. Everything a sampler or trainer
    needs lives here so both storage forms share one implementation.
    """

    fingerprint = None
    domain = "default"
    has_masks = False

    def __len__(self):
        return int(self.total_tokens)

    def _read_tokens(self, start, length):
        raise NotImplementedError

    def _read_masks(self, start, length):
        raise NotImplementedError

    def read_range(self, start, length):
        if start < 0 or start + length > self.total_tokens:
            raise IndexError("range exceeds dataset")
        out_t = self._read_tokens(start, length)
        out_m = self._read_masks(start, length)
        if out_m is None:
            out_m = torch.ones(length, dtype=torch.uint8)
        return out_t, out_m

    def pack_starts(self, starts, block_size, doc_boundary_id=None, need_mask=True):
        starts_list = starts.tolist() if torch.is_tensor(starts) else list(starts)
        B = len(starts_list)
        T = int(block_size)
        x = torch.empty((B, T), dtype=self.storage_dtype)
        y = torch.empty((B, T), dtype=self.storage_dtype)
        m = torch.empty((B, T), dtype=torch.uint8) if need_mask else None
        use_masks = need_mask and self.has_masks
        for i, s in enumerate(starts_list):
            s_int = int(s)
            toks = self._read_tokens(s_int, T + 1)
            x[i] = toks[:-1]
            y[i] = toks[1:]
            if need_mask:
                if use_masks:
                    masks = self._read_masks(s_int, T + 1)
                    m[i] = masks[1:].to(torch.uint8)
                else:
                    m[i] = 1
        if doc_boundary_id is not None:
            x_ids = unpack_tokens(x)
            d = compute_doc_ids(x_ids, doc_boundary_id)
            return x, y, m, d
        return x, y, m

    def get_batch(self, batch_size, block_size, rng=None, doc_boundary_id=None, need_mask=True):
        max_start = self.total_tokens - block_size - 1
        if max_start <= 0:
            raise ValueError("dataset smaller than block size")
        starts = torch.randint(0, max_start, (batch_size,), generator=rng if isinstance(rng, torch.Generator) else None)
        return self.pack_starts(starts, block_size, doc_boundary_id=doc_boundary_id, need_mask=need_mask)

    def get_val_batches(self, batch_size, block_size, n_batches, seed=1337, doc_boundary_id=None, need_mask=True):
        """Deterministic validation batches evenly spread over the dataset."""
        max_start = self.total_tokens - block_size - 1
        if max_start <= 0:
            raise ValueError("dataset smaller than block size")
        total_needed = max(1, n_batches * batch_size)
        if max_start >= total_needed:
            all_starts = torch.linspace(0, max_start - 1, steps=total_needed, dtype=torch.float64).long()
        else:
            g = torch.Generator().manual_seed(int(seed))
            all_starts = torch.randint(0, max_start, (total_needed,), generator=g)
        batches = []
        for i in range(n_batches):
            chunk = all_starts[i * batch_size:(i + 1) * batch_size]
            if len(chunk) < batch_size:
                break
            batches.append(self.pack_starts(chunk, block_size, doc_boundary_id=doc_boundary_id, need_mask=need_mask))
        return batches


def _safe_cache_path(cache_dir, name):
    if not isinstance(name, str) or not name:
        raise ValueError("invalid shard name")
    if os.path.isabs(name) or os.path.splitdrive(name)[0]:
        raise ValueError(f"absolute shard path not allowed: {name!r}")
    base = os.path.realpath(cache_dir)
    full = os.path.realpath(os.path.join(base, name))
    if os.path.commonpath([base, full]) != base:
        raise ValueError(f"shard path escapes cache dir: {name!r}")
    return full


class CachedTokenDataset(TokenDataset):
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "metadata.json"), encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.dtype_name = self.metadata.get("dtype", "uint16")
        self.storage_dtype = _storage_dtype_from_name(self.dtype_name)
        self.dtype = self.storage_dtype
        self.total_tokens = int(self.metadata["total_tokens"])
        self.shards = []
        self.mask_shards = []
        self.shard_lengths = [int(x) for x in self.metadata["shard_lengths"]]
        for entry in self.metadata["shards"]:
            token_file, mask_file = entry[0], entry[1]
            idx = len(self.shards)
            t = torch.from_file(
                _safe_cache_path(cache_dir, token_file),
                shared=False,
                size=self.shard_lengths[idx],
                dtype=self.storage_dtype,
            )
            self.shards.append(t)
            if mask_file:
                m = torch.from_file(
                    _safe_cache_path(cache_dir, mask_file),
                    shared=False,
                    size=self.shard_lengths[idx],
                    dtype=torch.uint8,
                )
            else:
                m = None
            self.mask_shards.append(m)
        self.cumulative = []
        acc = 0
        for ln in self.shard_lengths:
            acc += ln
            self.cumulative.append(acc)
        self.has_masks = any(m is not None for m in self.mask_shards)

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

    def _read_tokens(self, start, length):
        shard_idx, local = self._locate(start)
        if local + length <= self.shard_lengths[shard_idx]:
            return self.shards[shard_idx][local:local + length]
        out_t = torch.empty(length, dtype=self.storage_dtype)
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

    def _read_masks(self, start, length):
        shard_idx, local = self._locate(start)
        ms = self.mask_shards[shard_idx]
        if ms is None:
            return None
        if local + length <= self.shard_lengths[shard_idx]:
            return ms[local:local + length]
        out_m = torch.empty(length, dtype=torch.uint8)
        pos = start
        remaining = length
        offset = 0
        while remaining > 0:
            si, loc = self._locate(pos)
            take = min(self.shard_lengths[si] - loc, remaining)
            ms_i = self.mask_shards[si]
            if ms_i is not None:
                out_m[offset:offset + take] = ms_i[loc:loc + take]
            else:
                out_m[offset:offset + take] = 1
            pos += take
            remaining -= take
            offset += take
        return out_m


class LegacyMemmapDataset(TokenDataset):
    """Storage adapter for legacy flat train.bin/val.bin arrays."""

    def __init__(self, data_path, mask_path=None, dtype=None):
        dtype_name = str(dtype) if dtype is not None else "uint16"
        self.storage_dtype = torch.int16 if "16" in dtype_name else torch.int32
        elem = 2 if self.storage_dtype == torch.int16 else 4
        self.total_tokens = os.path.getsize(data_path) // elem
        self.data = torch.from_file(data_path, shared=False, size=self.total_tokens, dtype=self.storage_dtype)
        if mask_path and os.path.exists(mask_path):
            m_n = os.path.getsize(mask_path)
            self.mask = torch.from_file(mask_path, shared=False, size=m_n, dtype=torch.uint8)
        else:
            self.mask = None
        self.has_masks = self.mask is not None

    def _read_tokens(self, start, length):
        return self.data[start:start + length]

    def _read_masks(self, start, length):
        if self.mask is None:
            return None
        return self.mask[start:start + length]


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
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.n_chunks, generator=g)
        # Partition chunks across DDP ranks so workers see disjoint slices.
        if self.world_size > 1:
            order = order[self.rank::self.world_size]
            if len(order) == 0:
                order = torch.randperm(self.n_chunks, generator=g)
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
        return self.dataset.pack_starts(
            starts, self.block_size, doc_boundary_id=self.doc_boundary_id, need_mask=self.need_mask
        )


class ShardedCacheWriter:
    """Streaming sharded cache writer (pure PyTorch + mmap, bounded RAM)."""

    def __init__(self, cache_dir, tokenizer, loss_mode, dataset_id, config, domain="default",
                 shard_size=8_000_000, write_masks=None, extra_metadata=None, reuse=True):
        self.cache_dir = cache_dir
        self.tokenizer = tokenizer
        self.loss_mode = loss_mode
        self.dataset_id = dataset_id
        self.config = config
        self.domain = domain
        self.shard_size = int(shard_size)
        self.fingerprint = compute_fingerprint(dataset_id, tokenizer, loss_mode, config)
        os.makedirs(cache_dir, exist_ok=True)
        meta_path = os.path.join(self.cache_dir, "metadata.json")
        self.reused = False
        if reuse and os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as f:
                    old = json.load(f)
                if old.get("fingerprint") == self.fingerprint:
                    self.reused = True
                    self.dataset = CachedTokenDataset(cache_dir)
                    return
            except Exception:
                pass
        # Fresh write: clean stale shards.
        for name in os.listdir(cache_dir):
            if name.endswith(".bin"):
                try:
                    os.remove(os.path.join(cache_dir, name))
                except OSError:
                    pass
        self.storage_dtype = _storage_dtype_for_vocab(tokenizer.n_vocab)
        self.write_masks = (loss_mode == "assistant_only") if write_masks is None else bool(write_masks)
        self.token_chunks = []
        self.mask_chunks = []
        self.buffered = 0
        self.shard_files = []
        self.shard_lengths = []
        self.run_id = uuid.uuid4().hex[:8]
        self.extra_metadata = dict(extra_metadata or {})
        self.total_added = 0
        self.dataset = None

    def add_tensor(self, tokens, masks=None):
        """Add a 1-D CPU tensor or Python sequence of token ids (and optional masks)."""
        if not torch.is_tensor(tokens):
            tokens = torch.tensor(tokens, dtype=torch.int32)
        if tokens.dtype != self.storage_dtype:
            tokens = tokens.to(self.storage_dtype)
        if tokens.ndim != 1:
            tokens = tokens.reshape(-1)
        n = int(tokens.numel())
        if n == 0:
            return
        self.token_chunks.append(tokens.clone())
        if self.write_masks:
            if masks is None:
                self.mask_chunks.append(torch.ones(n, dtype=torch.uint8))
            else:
                mt = masks if torch.is_tensor(masks) else torch.tensor(masks, dtype=torch.uint8)
                if mt.dtype != torch.uint8:
                    mt = mt.to(torch.uint8)
                self.mask_chunks.append(mt.reshape(-1))
        self.buffered += n
        self.total_added += n
        if self.buffered >= self.shard_size:
            self._flush()

    def add(self, tokens, masks=None):
        self.add_tensor(tokens, masks)

    def _flush(self):
        if self.buffered == 0:
            return
        toks = torch.cat(self.token_chunks) if len(self.token_chunks) > 1 else self.token_chunks[0]
        idx = len(self.shard_files)
        tf = f"shard_{self.run_id}_{idx:04d}.bin"
        _write_raw_tensor(os.path.join(self.cache_dir, tf), toks)
        mf = None
        if self.write_masks:
            ms = torch.cat(self.mask_chunks) if len(self.mask_chunks) > 1 else self.mask_chunks[0]
            mf = f"shard_{self.run_id}_{idx:04d}.mask.bin"
            _write_raw_tensor(os.path.join(self.cache_dir, mf), ms)
        self.shard_files.append([tf, mf])
        self.shard_lengths.append(int(toks.numel()))
        self.token_chunks = []
        self.mask_chunks = []
        self.buffered = 0

    def finalize(self):
        if self.reused:
            return self.dataset
        self._flush()
        metadata = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "fingerprint": self.fingerprint,
            "dataset_id": self.dataset_id,
            "domain": self.domain,
            "tokenizer_fingerprint": self.tokenizer.fingerprint(),
            "loss_mode": self.loss_mode,
            "config": self.config,
            "dtype": _dtype_name(self.storage_dtype),
            "total_tokens": int(sum(self.shard_lengths)),
            "shards": self.shard_files,
            "shard_lengths": self.shard_lengths,
        }
        if self.extra_metadata:
            metadata["stats"] = self.extra_metadata
        meta_path = os.path.join(self.cache_dir, "metadata.json")
        tmp_meta = meta_path + ".tmp"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        os.replace(tmp_meta, meta_path)
        self.dataset = CachedTokenDataset(self.cache_dir)
        return self.dataset


def open_cache_writer(cache_dir, tokenizer, loss_mode, dataset_id, config, domain="default",
                      shard_size=8_000_000, write_masks=None, extra_metadata=None, reuse=True):
    return ShardedCacheWriter(
        cache_dir, tokenizer, loss_mode, dataset_id, config, domain=domain,
        shard_size=shard_size, write_masks=write_masks, extra_metadata=extra_metadata, reuse=reuse,
    )


def build_cache(conversations, tokenizer, loss_mode, cache_dir, dataset_id, config,
                shard_size=8_000_000, domain="chat"):
    """Tokenize structured conversations and write a persistent sharded cache."""
    import conversations as conv_mod

    writer = open_cache_writer(cache_dir, tokenizer, loss_mode, dataset_id, config, domain=domain, shard_size=shard_size)
    if writer.reused:
        return writer.dataset
    for conv in conversations:
        encoded = conv_mod.encode_conversation(conv, tokenizer, loss_mode)
        writer.add(encoded["input_ids"], encoded["loss_mask"])
    return writer.finalize()


def build_text_cache(texts, tokenizer, cache_dir, dataset_id, config,
                     shard_size=8_000_000, domain="prose", boundary_token="<|end_conversation|>"):
    """Tokenize raw pretraining documents with boundary tokens."""
    boundary_id = tokenizer.special_tokens[boundary_token] if boundary_token in tokenizer.special_tokens else None
    writer = open_cache_writer(
        cache_dir, tokenizer, "all_tokens", dataset_id, config,
        domain=domain, shard_size=shard_size, write_masks=False,
    )
    if writer.reused:
        return writer.dataset
    for text in texts:
        text = (text or "").strip()
        if not text:
            continue
        ids = tokenizer.encode(text, allowed_special="all")
        if boundary_id is not None:
            ids.append(boundary_id)
        writer.add(ids, None)
    return writer.finalize()


def load_cache(cache_dir, expected_fingerprint=None):
    ds = CachedTokenDataset(cache_dir)
    if expected_fingerprint is not None and ds.fingerprint != expected_fingerprint:
        raise ValueError("Cache fingerprint mismatch")
    return ds
