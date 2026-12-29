import torch
import torch.nn.functional as F

from model import GPT


def tiny_model():
    return GPT(vocab_size=32, max_seq=16, n_layer=2, n_head=4, n_kv_head=2, dim=16, mlp_mult=2, dropout=0.0)


def test_loss_mask():
    torch.manual_seed(0)
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    y1 = torch.randint(0, 32, (2, 8))
    y2 = y1.clone()
    y2[:, :4] = (y2[:, :4] + 1) % 32
    mask = torch.ones(2, 8)
    mask[:, :4] = 0
    _, loss_1, _ = m(x, y1, loss_mask=mask)
    _, loss_2, _ = m(x, y2, loss_mask=mask)
    assert torch.allclose(loss_1, loss_2)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(42)
    m = tiny_model()
    m.eval()
    x = torch.randint(0, 32, (2, 10))
    with torch.no_grad():
        full_logits, _, _ = m(x)
        # Prefill first 4 tokens, then decode remaining 6 one token at a time.
        prefill_logits, _, caches = m(x[:, :4])
        step_logits = [prefill_logits]
        for t in range(4, x.size(1)):
            lg, _, caches = m(x[:, t:t + 1], kv_caches=caches)
            step_logits.append(lg)
        cached_logits = torch.cat(step_logits, dim=1)
    assert torch.allclose(full_logits, cached_logits, atol=1e-5, rtol=1e-4)


def test_generate_respects_max_seq():
    m = tiny_model()  # max_seq=16
    m.eval()
    idx = torch.randint(0, 32, (1, 14))
    out = m.generate(idx, max_new_tokens=10, top_k=5)
    assert out.shape[1] == 16
    # Prompt already longer than max_seq is truncated safely.
    long_idx = torch.randint(0, 32, (1, 20))
    out2 = m.generate(long_idx, max_new_tokens=5, top_k=5)
    assert out2.shape[1] == 16


def test_no_valid_targets():
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    y = torch.randint(0, 32, (2, 8))
    mask = torch.zeros(2, 8)
    _, loss, _ = m(x, y, loss_mask=mask)
    assert torch.isfinite(loss)


def test_loss_only_path_matches_logits_path():
    torch.manual_seed(3)
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    y = torch.randint(0, 32, (2, 8))
    mask = torch.zeros(2, 8)
    mask[:, 5:] = 1
    for use_mask in (False, True):
        logits, loss_ref, _ = m(x, y, loss_mask=mask if use_mask else None)
        _, loss_fast, _ = m(x, y, loss_mask=mask if use_mask else None, return_logits=False)
        assert loss_fast is not None
        assert torch.allclose(loss_fast, loss_ref.detach(), atol=1e-5, rtol=1e-4)
        loss_ref.backward()
        ref_grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        m.zero_grad(set_to_none=True)
        _, loss_fast, _ = m(x, y, loss_mask=mask if use_mask else None, return_logits=False)
        loss_fast.backward()
        for n, p in m.named_parameters():
            assert p.grad is not None
            assert torch.allclose(p.grad, ref_grads[n], atol=1e-5, rtol=1e-4), n
        m.zero_grad(set_to_none=True)


def test_loss_mask_isolated_in_loss_only_path():
    torch.manual_seed(5)
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    y1 = torch.randint(0, 32, (2, 8))
    y2 = y1.clone()
    y2[:, :4] = (y2[:, :4] + 1) % 32
    mask = torch.ones(2, 8)
    mask[:, :4] = 0
    _, loss_1, _ = m(x, y1, loss_mask=mask, return_logits=False)
    _, loss_2, _ = m(x, y2, loss_mask=mask, return_logits=False)
    assert torch.allclose(loss_1, loss_2)


def test_zero_mask_loss_only_backprops_to_all_params():
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    y = torch.randint(0, 32, (2, 8))
    mask = torch.zeros(2, 8)
    _, loss, _ = m(x, y, loss_mask=mask, return_logits=False)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    assert all(torch.count_nonzero(p.grad) == 0 for p in m.parameters())


def test_generation_stop():
    m = tiny_model()
    m.eval()
    idx = torch.tensor([[1, 2, 3]])
    stop = {4}
    out = m.generate(idx, max_new_tokens=5, stop_token_ids=stop, top_k=3)
    assert out.shape[1] >= idx.shape[1]


def test_causal_shape():
    m = tiny_model()
    x = torch.randint(0, 32, (2, 8))
    logits, _, _ = m(x)
    assert logits.shape == (2, 8, 32)


def test_swiglu_hidden_qk_norm_and_weight_decay():
    m = GPT(
        vocab_size=64, max_seq=16, n_layer=2, n_head=4, n_kv_head=2,
        dim=16, mlp_hidden=48, dropout=0.0, qk_norm=True,
    )
    assert m.blocks[0].mlp.w1.out_features == 48
    assert m.blocks[0].attn.q_norm is not None
    assert m.blocks[0].attn.k_norm is not None
    opt = m.configure_optimizers(weight_decay=0.1, learning_rate=1e-3, device_type="cpu")
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.dim() < 2 for p in opt.param_groups[1]["params"])


def test_doc_ids_prevent_cross_document_attention():
    torch.manual_seed(7)
    m = tiny_model()
    m.eval()
    x1 = torch.randint(0, 32, (1, 8))
    x2 = x1.clone()
    x2[0, :4] = (x2[0, :4] + 3) % 32
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        l1, _, _ = m(x1, doc_ids=doc_ids)
        l2, _, _ = m(x2, doc_ids=doc_ids)
    # Changing document 0 must NOT affect logits in document 1.
    assert torch.allclose(l1[:, 4:, :], l2[:, 4:, :], atol=1e-5, rtol=1e-4)


def test_generate_stream_and_sampling_options():
    torch.manual_seed(11)
    m = tiny_model()
    m.eval()
    idx = torch.tensor([[1, 2, 3]])
    streamed = list(m.generate_stream(idx, max_new_tokens=4, top_k=5, min_p=0.1, repetition_penalty=1.2))
    assert len(streamed) == 4
    assert all(t.shape == (1, 1) for t in streamed)


def test_chunked_ce_multichunk_matches_reference():
    from model import _ChunkedLinearCrossEntropy

    torch.manual_seed(13)
    e = torch.randn(10, 8, requires_grad=True)
    w = torch.randn(32, 8, requires_grad=True)
    t = torch.randint(0, 32, (10,))
    loss = _ChunkedLinearCrossEntropy.apply(e, w, t, 3, torch.float32)
    loss.backward()
    e_ref = e.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    ref = F.cross_entropy(F.linear(e_ref, w_ref), t)
    ref.backward()
    assert torch.allclose(loss, ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(e.grad, e_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-5, rtol=1e-4)


def test_fused_ce_probe_falls_back_on_cpu():
    import model as model_mod

    assert model_mod.probe_fused_ce("cpu", torch.float32) is False
    assert model_mod.ce_backend_name() == "chunked_fallback"
    assert model_mod.ce_probe_notes()


def test_ce_backend_dispatch_and_runtime_fallback():
    import model as model_mod

    old_backend = model_mod.CE_BACKEND.name
    old_notes = list(model_mod.CE_BACKEND.notes)
    old_cce = model_mod._cce_linear_cross_entropy
    old_liger = model_mod._liger_flce_function
    try:
        torch.manual_seed(17)
        e = torch.randn(10, 8, requires_grad=True)
        w = torch.randn(32, 8, requires_grad=True)
        t = torch.randint(0, 32, (10,))

        # Selected CCE path is used when it succeeds.
        calls = []

        def fake_cce(e_in, w_in, t_in, reduction="mean"):
            calls.append("cce")
            return F.cross_entropy(F.linear(e_in, w_in), t_in, reduction=reduction)

        model_mod._cce_linear_cross_entropy = fake_cce
        model_mod.CE_BACKEND.select("cut_cross_entropy")
        loss = model_mod._linear_cross_entropy_impl(e, w, t)
        assert calls == ["cce"]
        loss.backward()
        assert e.grad is not None and w.grad is not None

        # A runtime failure permanently falls back to the chunked backend.
        def failing_cce(*args, **kwargs):
            calls.append("cce_fail")
            raise RuntimeError("kernel unavailable")

        model_mod._cce_linear_cross_entropy = failing_cce
        model_mod.CE_BACKEND.select("cut_cross_entropy")
        e2 = e.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        loss2 = model_mod._linear_cross_entropy_impl(e2, w2, t)
        loss2.backward()
        assert calls[-1] == "cce_fail"
        assert model_mod.ce_backend_name() == "chunked_fallback"
        assert torch.isfinite(loss2)
        assert torch.isfinite(e2.grad).all() and torch.isfinite(w2.grad).all()

        # Liger wrapper passes the positional signature expected by Liger 0.8.7
        # and requests reduction="sum" with the chunk memory budget.
        class FakeLiger:
            seen = None

            @staticmethod
            def apply(*args):
                FakeLiger.seen = args
                e_in, w_in, t_in = args[0], args[1], args[2]
                total = F.cross_entropy(F.linear(e_in, w_in), t_in, reduction="sum")
                return total, None, None, None

        model_mod._liger_flce_function = FakeLiger
        model_mod.CE_BACKEND.select("liger_flce")
        e3 = e.detach().clone().requires_grad_(True)
        w3 = w.detach().clone().requires_grad_(True)
        loss3 = model_mod._linear_cross_entropy_impl(e3, w3, t)
        loss3.backward()
        args = FakeLiger.seen
        assert len(args) == 18
        assert args[8] == "sum"
        assert args[11] is torch.float32
        assert args[16] is None
        assert args[17] == model_mod.LIGER_CHUNK_MEM_CONST
        e_ref = e.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        ref = F.cross_entropy(F.linear(e_ref, w_ref), t)
        ref.backward()
        assert torch.allclose(loss3, ref, atol=1e-5, rtol=1e-4)
        assert torch.allclose(e3.grad, e_ref.grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(w3.grad, w_ref.grad, atol=1e-5, rtol=1e-4)
    finally:
        model_mod.CE_BACKEND.select(old_backend)
        model_mod.CE_BACKEND.notes[:] = old_notes
        model_mod._cce_linear_cross_entropy = old_cce
        model_mod._liger_flce_function = old_liger

