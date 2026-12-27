import torch

from tokenizer import ConversationalTokenizer
from data_cache import (
    EpochBatchSampler,
    build_cache,
    build_text_cache,
    compute_doc_ids,
    unpack_tokens,
)

tok = ConversationalTokenizer()


def test_cache_build_reuse(tmp_path):
    convs = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]]
    d = str(tmp_path)
    cfg = {"block_size": 8}
    ds1 = build_cache(convs, tok, "all_tokens", d, "ds1", cfg)
    assert len(ds1) > 0
    assert ds1.metadata["dtype"] == "uint16"
    assert ds1.storage_dtype == torch.int16
    ds2 = build_cache(convs, tok, "all_tokens", d, "ds1", cfg)
    assert ds1.fingerprint == ds2.fingerprint
    x, y, m = ds2.get_batch(2, 4)
    assert x.shape == (2, 4)
    # Raw int16 storage must round-trip vocab ids above 32767 exactly.
    raw = torch.tensor([0, 50257, 50260, 65535, 42], dtype=torch.int32)
    packed = raw.to(torch.int16)
    assert packed.tolist()[1] < 0
    assert torch.equal(unpack_tokens(packed), raw.long())


def test_cache_invalidation(tmp_path):
    convs = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]]
    d = str(tmp_path)
    cfg = {"block_size": 8}
    ds1 = build_cache(convs, tok, "all_tokens", d, "ds1", cfg)
    fp1 = ds1.fingerprint
    ds2 = build_cache(convs, tok, "assistant_only", d, "ds1", cfg)
    assert ds2.fingerprint != fp1


def test_memmap_range(tmp_path):
    convs = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}]]
    d = str(tmp_path)
    cfg = {"block_size": 8}
    ds = build_cache(convs, tok, "all_tokens", d, "ds1", cfg)
    t, m = ds.read_range(0, min(5, len(ds)))
    assert len(t) == min(5, len(ds))
    assert len(m) == len(t)


def test_text_cache_doc_ids_and_epoch_sampler(tmp_path):
    boundary_id = tok.special_tokens["<|end_conversation|>"]
    ds = build_text_cache(
        ["Hello world one two three.", "Second document four five six."] * 4,
        tok,
        str(tmp_path / "prose"),
        "prose_test",
        {"block_size": 8},
    )
    assert ds.metadata["dtype"] == "uint16"
    assert ds.domain == "prose"

    val_a = ds.get_val_batches(2, 8, 2, seed=42, doc_boundary_id=boundary_id)
    val_b = ds.get_val_batches(2, 8, 2, seed=42, doc_boundary_id=boundary_id)
    assert len(val_a) == 2
    assert len(val_a[0]) == 4
    assert (val_a[0][0] == val_b[0][0]).all()

    sampler = EpochBatchSampler(ds, block_size=8, batch_size=2, seed=0, doc_boundary_id=boundary_id)
    x, y, m, d = sampler.next_batch()
    assert x.shape == (2, 8) and d.shape == (2, 8)

    fast_sampler = EpochBatchSampler(ds, block_size=8, batch_size=2, seed=0, need_mask=False)
    fx, fy, fm = fast_sampler.next_batch()
    assert fx.shape == (2, 8) and fm is None

    doc_ids = compute_doc_ids(torch.tensor([[1, boundary_id, 2, 3, boundary_id, 4]]), boundary_id)
    assert doc_ids.tolist() == [[0, 0, 1, 1, 1, 2]]

