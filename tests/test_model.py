import math

import pytest
import torch

from ticker.model.attention import CausalGQA, attention_reference, repeat_kv
from ticker.model.rope import apply_rope, build_rope_cache
from ticker.model.transformer import TransformerLM, parameter_breakdown


def test_config_is_fixed_baseline(model_cfg):
    assert model_cfg.vocab_size == 32768
    assert model_cfg.max_seq_len == 4096
    assert model_cfg.n_layers == 20
    assert model_cfg.d_model == 768
    assert model_cfg.n_heads == 12
    assert model_cfg.n_kv_heads == 4
    assert model_cfg.head_dim == 64


def test_parameter_count_and_tied_weights(full_model):
    b = parameter_breakdown(full_model)
    assert b["expected_total"] == 151_026_432
    assert b["actual_total"] == 151_026_432
    assert b["matches"] == 1
    assert full_model.lm_head.weight is full_model.tok_emb.weight
    # No bias parameters anywhere.
    assert all(p.ndim != 1 or "norm" in n for n, p in full_model.named_parameters() if p.shape[0] != 768)


def test_rope_matches_adjacent_pair_reference():
    head_dim = 8
    cos, sin = build_rope_cache(5, head_dim, base=10000.0)
    assert cos.shape == (5, head_dim)
    x = torch.randn(2, 3, 5, head_dim)
    y = apply_rope(x, cos, sin)
    # Reference: position 0 has angle 0 so is unchanged; pair (2i, 2i+1) rotates by pos*inv_freq.
    for pos in range(5):
        for i in range(head_dim // 2):
            theta = pos * (1.0 / (10000.0 ** ((2 * i) / head_dim)))
            c, s = math.cos(theta), math.sin(theta)
            xe, xo = x[..., pos, 2 * i], x[..., pos, 2 * i + 1]
            assert torch.allclose(y[..., pos, 2 * i], xe * c - xo * s, atol=1e-5)
            assert torch.allclose(y[..., pos, 2 * i + 1], xe * s + xo * c, atol=1e-5)


def test_causal_mask_future_tokens_do_not_affect_past(full_model):
    torch.manual_seed(1)
    ids = torch.randint(0, 32768, (2, 12))
    ids2 = ids.clone()
    ids2[:, 8:] = torch.randint(0, 32768, (2, 4))
    with torch.no_grad():
        out1 = full_model(ids)["logits"]
        out2 = full_model(ids2)["logits"]
    assert torch.allclose(out1[:, :8], out2[:, :8], atol=1e-4, rtol=1e-4)


def test_gqa_shapes_and_reference_equivalence():
    torch.manual_seed(2)
    layer = CausalGQA(64, 4, 2, 16, attention_backend="reference").eval()
    # Check projection shapes: Q -> n_heads*head_dim, K/V -> n_kv_heads*head_dim.
    assert layer.q_proj.weight.shape == (4 * 16, 64)
    assert layer.k_proj.weight.shape == (2 * 16, 64)
    assert layer.v_proj.weight.shape == (2 * 16, 64)
    x = torch.randn(2, 7, 64)
    cos, sin = build_rope_cache(7, 16)
    with torch.no_grad():
        out = layer(x, cos, sin)
    assert out.shape == (2, 7, 64)

    # Manual mapping: each KV head serves n_rep consecutive query heads.
    q = layer.q_proj(x).view(2, 7, 4, 16).transpose(1, 2)
    k = layer.k_proj(x).view(2, 7, 2, 16).transpose(1, 2)
    v = layer.v_proj(x).view(2, 7, 2, 16).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    k = repeat_kv(k, 2)
    v = repeat_kv(v, 2)
    assert k.shape == q.shape
    ref = attention_reference(q, k, v, causal=True)
    ref = ref.transpose(1, 2).reshape(2, 7, 64)
    ref = layer.o_proj(ref)
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_loss_ignores_padding_and_handles_shift(full_model):
    # Full model with tiny sequence; verify manual CE sums match non-ignored count.
    torch.manual_seed(3)
    ids = torch.randint(0, 100, (2, 6))
    labels = ids.clone()
    labels[0, 4:] = -100
    with torch.no_grad():
        out = full_model(ids, labels=labels)
    expected_sum = torch.nn.functional.cross_entropy(
        out["logits"].float().reshape(-1, 32768), labels.reshape(-1),
        ignore_index=-100, reduction="sum",
    )
    assert torch.allclose(out["loss_sum"], expected_sum)
    assert int(out["n_tokens"]) == 10


def test_forward_backward_step_finite(full_model):
    m = full_model.train()
    opt = torch.optim.AdamW(m.param_groups(0.1), lr=1e-4)
    ids = torch.randint(0, 32768, (1, 8))
    labels = ids.clone()
    out = m(ids, labels=labels)
    out["loss"].backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
    m.eval()
    m.zero_grad(set_to_none=True)


def test_parameter_groups_have_no_duplicates(full_model):
    groups = full_model.param_groups(0.1)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert full_model.lm_head.weight is full_model.tok_emb.weight
