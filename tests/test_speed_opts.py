import copy

import pytest
import torch

import model


def _grad_norms(module):
    return {name: p.grad.detach().clone() for name, p in module.named_parameters() if p.requires_grad}


def _assert_grads_close(a, b, atol=1e-4, rtol=1e-3):
    assert set(a) == set(b)
    for name in a:
        assert torch.allclose(a[name], b[name], atol=atol, rtol=rtol), name


def test_fused_gate_up_matches_baseline(monkeypatch):
    torch.manual_seed(0)
    base = model.SwiGLU(32, 64)
    fused = copy.deepcopy(base)
    x = torch.randn(4, 7, 32)

    monkeypatch.setattr(model, "FUSED_GATE_UP", False)
    out_base = base(x)
    (out_base.pow(2).mean()).backward()
    grads_base = _grad_norms(base)

    monkeypatch.setattr(model, "FUSED_GATE_UP", True)
    out_fused = fused(x)
    (out_fused.pow(2).mean()).backward()
    grads_fused = _grad_norms(fused)

    assert torch.allclose(out_base, out_fused, atol=1e-5, rtol=1e-4)
    _assert_grads_close(grads_base, grads_fused)


def test_fused_qkv_matches_baseline(monkeypatch):
    torch.manual_seed(1)
    base = model.GQA(dim=64, n_head=4, n_kv_head=2, max_seq=32, dropout=0.0, qk_norm=True)
    fused = copy.deepcopy(base)
    base.eval()
    fused.eval()
    x = torch.randn(2, 16, 64)

    monkeypatch.setattr(model, "FUSED_QKV", False)
    out_base, cache_base = base(x, return_cache=False)
    (out_base.pow(2).mean()).backward()
    grads_base = _grad_norms(base)

    monkeypatch.setattr(model, "FUSED_QKV", True)
    out_fused, cache_fused = fused(x, return_cache=False)
    (out_fused.pow(2).mean()).backward()
    grads_fused = _grad_norms(fused)

    assert cache_base is None and cache_fused is None
    assert torch.allclose(out_base, out_fused, atol=1e-5, rtol=1e-4)
    _assert_grads_close(grads_base, grads_fused)


def test_fused_projections_preserve_full_model_loss_and_grads(monkeypatch):
    torch.manual_seed(2)
    kwargs = dict(
        vocab_size=128,
        max_seq=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        dim=64,
        mlp_hidden=128,
        dropout=0.0,
        qk_norm=True,
    )
    base = model.GPT(**kwargs)
    fused = copy.deepcopy(base)
    idx = torch.randint(0, 100, (2, 16))
    targets = torch.randint(0, 100, (2, 16))

    monkeypatch.setattr(model, "FUSED_QKV", False)
    monkeypatch.setattr(model, "FUSED_GATE_UP", False)
    _, loss_base, _ = base(idx, targets=targets, return_logits=False)
    loss_base.backward()
    grads_base = _grad_norms(base)

    monkeypatch.setattr(model, "FUSED_QKV", True)
    monkeypatch.setattr(model, "FUSED_GATE_UP", True)
    _, loss_fused, _ = fused(idx, targets=targets, return_logits=False)
    loss_fused.backward()
    grads_fused = _grad_norms(fused)

    assert torch.allclose(loss_base, loss_fused, atol=1e-5, rtol=1e-4)
    _assert_grads_close(grads_base, grads_fused, atol=2e-4, rtol=2e-3)


def test_cached_ce_cast_matches_baseline_and_invalidates(monkeypatch):
    monkeypatch.setattr(model, "CE_CHUNK_SIZE", 32)
    monkeypatch.setattr(model, "CE_BACKEND", model.LinearCEBackend())
    model.CE_BACKEND.name = "chunked_fallback"

    def run_two_microbatches(cache_cast):
        torch.manual_seed(3)
        w = torch.randn(96, 32, requires_grad=True)
        e1 = torch.randn(64, 32, dtype=torch.float16, requires_grad=True)
        e2 = torch.randn(64, 32, dtype=torch.float16, requires_grad=True)
        t1 = torch.randint(0, 96, (64,))
        t2 = torch.randint(0, 96, (64,))
        monkeypatch.setattr(model, "CACHE_CE_CAST", cache_cast)
        model.reset_ce_weight_cache()
        l1 = model.linear_cross_entropy_loss(e1, w, t1)
        l1.backward()
        l2 = model.linear_cross_entropy_loss(e2, w, t2)
        l2.backward()
        return (l1.detach(), l2.detach(), w.grad.detach().clone(), e1.grad.detach().clone(), e2.grad.detach().clone())

    base = run_two_microbatches(False)
    cached = run_two_microbatches(True)
    for got, ref in zip(cached, base):
        assert torch.allclose(got.float(), ref.float(), atol=1e-3, rtol=2e-3)

    # Cache reuse is observable and weight mutation triggers a fresh cast.
    monkeypatch.setattr(model, "CACHE_CE_CAST", True)
    model.reset_ce_weight_cache()
    w = torch.randn(96, 32, requires_grad=True)
    e = torch.randn(16, 32, dtype=torch.float16, requires_grad=True)
    t = torch.randint(0, 96, (16,))
    model.linear_cross_entropy_loss(e, w, t)
    first = model._CE_WEIGHT_CAST_CACHE
    assert first is not None
    ptr = first[2].data_ptr()
    model.linear_cross_entropy_loss(e, w, t)
    assert model._CE_WEIGHT_CAST_CACHE is first and model._CE_WEIGHT_CAST_CACHE[2].data_ptr() == ptr
    with torch.no_grad():
        w.add_(0.25)
    model.linear_cross_entropy_loss(e, w, t)
    assert model._CE_WEIGHT_CAST_CACHE is not first
    assert model._CE_WEIGHT_CAST_CACHE[2].data_ptr() != ptr
    model.reset_ce_weight_cache()


def test_configure_speed_defaults_and_overrides(monkeypatch):
    monkeypatch.setattr(model, "FUSED_QKV", False)
    monkeypatch.setattr(model, "FUSED_GATE_UP", False)
    monkeypatch.setattr(model, "CACHE_CE_CAST", False)
    monkeypatch.setattr(model, "LIGER_CHUNK_MEM_CONST", 16)
    monkeypatch.setattr(model, "LIGER_ACCUM_DTYPE", torch.float32)

    model.configure_speed({})
    assert model.FUSED_QKV is False
    assert model.LIGER_CHUNK_MEM_CONST == 16
    assert model.LIGER_ACCUM_DTYPE is torch.float32

    model.configure_speed({
        "fused_qkv": True,
        "fused_gate_up": True,
        "cache_ce_cast": True,
        "liger_chunk_mem_const": 64,
        "liger_accum_dtype": "fp16",
    })
    assert model.FUSED_QKV is True
    assert model.FUSED_GATE_UP is True
    assert model.CACHE_CE_CAST is True
    assert model.LIGER_CHUNK_MEM_CONST == 64
    assert model.LIGER_ACCUM_DTYPE is torch.float16

    model.configure_speed({
        "fused_qkv": False,
        "fused_gate_up": False,
        "cache_ce_cast": False,
        "liger_chunk_mem_const": 16,
        "liger_accum_dtype": "fp32",
    })
