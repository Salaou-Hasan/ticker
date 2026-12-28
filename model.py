import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy
except Exception:
    _cce_linear_cross_entropy = None

try:
    from liger_kernel.ops.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyFunction as _liger_flce_function,
    )
except Exception:
    _liger_flce_function = None

_CE_BACKEND = "chunked_fallback"
_CE_PROBE_NOTES = []
# Larger chunks = fewer Python/launch round-trips and better GEMM utilization.
# 4096 * 50304 logits is ~0.4GB fp16 / ~0.8GB fp32 probs on T4 16GB (safe).
CE_CHUNK_SIZE = 4096
# Liger's transient logits budget is derived from V/H times this multiplier.
# 16 yields ~4096-row chunks for the Ticker head (same footprint as CE_CHUNK_SIZE).
LIGER_CHUNK_MEM_CONST = 16


def _autocast_float_dtype():
    if not torch.is_autocast_enabled("cuda"):
        return None
    dtype = torch.get_autocast_dtype("cuda")
    return dtype if dtype in (torch.float16, torch.bfloat16) else None


def rms_norm(x, weight, eps=1e-6):
    # F.rms_norm accumulates internally in fp32 for half inputs on CUDA, so we
    # avoid full-size fp32 copies while staying numerically stable on T4.
    w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Exact linear+CE with chunked logits, gradients cached from forward.

    Avoids materializing the full [tokens, vocab] logits and fp32 CE
    intermediates at once. Because the loss feeds a scalar downstream gradient,
    input/weight gradients are computed while each chunk's probabilities are in
    cache and only the final per-chunk gradients are saved; backward needs no
    logits recomputation. Used when a fused CE kernel is unavailable.
    """

    @staticmethod
    def forward(ctx, x, weight, targets, chunk_size, compute_dtype):
        N, D = x.shape
        V = weight.shape[0]
        w = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight
        total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        total = max(1, N)
        need_grad = any(ctx.needs_input_grad[:2])
        grad_x = torch.empty_like(x) if need_grad else None
        grad_w = torch.zeros((V, D), device=x.device, dtype=torch.float32) if need_grad else None
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            m = end - start
            e = x[start:end]
            if e.dtype != compute_dtype:
                e = e.to(compute_dtype)
            t = targets[start:end]
            logits = F.linear(e, w)
            log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
            total_loss.add_(F.nll_loss(log_probs, t, reduction="sum"))
            del logits
            if not need_grad:
                del log_probs
                continue
            probs = log_probs.exp_()
            probs[torch.arange(m, device=x.device), t] -= 1.0
            g = probs.to(compute_dtype)
            del probs, log_probs
            gx = torch.matmul(g, w)
            grad_x[start:end] = gx.to(x.dtype) if gx.dtype != x.dtype else gx
            del gx
            grad_w.add_(torch.matmul(g.transpose(0, 1), e).float())
            del g
        loss = total_loss / total
        ctx.need_grad = need_grad
        if need_grad:
            ctx.save_for_backward(grad_x, grad_w.to(weight.dtype))
        ctx.total = total
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.need_grad:
            return None, None, None, None, None
        grad_x, grad_w = ctx.saved_tensors
        scale = grad_out.float() / ctx.total
        grad_x.mul_(scale)
        grad_w.mul_(scale)
        return grad_x, grad_w, None, None, None


def _liger_linear_cross_entropy(e, w, t):
    """Fused linear+CE via Liger's online-softmax kernel.

    Liger computes input/weight gradients in its forward pass, so the logits GEMM
    runs only once per microbatch and no fp32 [tokens, vocab] tensors are made.
    We ask for reduction="sum" and normalize the loss afterwards: with
    reduction="mean" Liger divides the fp16 logit gradients by the token count
    inside the kernel before storing them, which underflows to zero for less
    likely classes in fp16 on T4. Keeping the stored gradients unnormalized and
    letting backward scale them (as GradScaler/grad_accum do) preserves them.
    """
    out = _liger_flce_function.apply(
        e,
        w,
        t,
        None,  # bias
        None,  # ce_weight
        -100,  # ignore_index
        0.0,  # lse_square_scale
        0.0,  # label_smoothing
        "sum",
        None,  # softcap
        False,  # return_z_loss
        torch.float32,  # accum_dtype (fp32 weight-grad accumulation on T4)
        False,  # use_token_scaling
        False,  # return_token_accuracy
        False,  # return_predicted_tokens
        None,  # ce_impl
        None,  # ce_mode
        LIGER_CHUNK_MEM_CONST,
    )
    loss = out[0] if isinstance(out, tuple) else out
    return loss / max(1, t.numel())


def _linear_cross_entropy_impl(hidden, weight, targets, loss_mask=None):
    global _CE_BACKEND
    # Masking happens inside this compiler-disabled function so the compiled
    # transformer body always sees fixed-shape, full-batch activations.
    e = hidden.reshape(-1, hidden.size(-1))
    t = targets.reshape(-1)
    if loss_mask is not None:
        mask = loss_mask.reshape(-1).bool()
        e = e[mask]
        t = t[mask]
    e = e.contiguous()
    t = t.contiguous()
    if e.numel() == 0:
        return e.float().sum() * 0.0 + weight.float().sum() * 0.0
    compute_dtype = _autocast_float_dtype()
    if compute_dtype is None:
        compute_dtype = e.dtype if e.dtype in (torch.float16, torch.bfloat16) else torch.float32
    if e.dtype != compute_dtype:
        e = e.to(compute_dtype)
    w = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight
    if not torch.is_grad_enabled():
        e = e.detach()
        w = w.detach()
    if _CE_BACKEND == "cut_cross_entropy" and _cce_linear_cross_entropy is not None:
        try:
            return _cce_linear_cross_entropy(e, w, t, reduction="mean")
        except Exception:
            _CE_BACKEND = "chunked_fallback"
    elif _CE_BACKEND == "liger_flce" and _liger_flce_function is not None:
        try:
            return _liger_linear_cross_entropy(e, w, t)
        except Exception:
            _CE_BACKEND = "chunked_fallback"
    return _ChunkedLinearCrossEntropy.apply(e, w, t, CE_CHUNK_SIZE, compute_dtype)


# Keep the CE implementation opaque to torch.compile so Triton kernels/custom
# autograd do not cause tracing failures; the transformer body stays compiled.
linear_cross_entropy_loss = torch.compiler.disable(_linear_cross_entropy_impl)


def _check_ce_backend(fn, device, dtype, vocab_size=128):
    torch.manual_seed(0)
    e = torch.randn(64, 64, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(vocab_size, 64, device=device, dtype=dtype, requires_grad=True)
    t = torch.randint(0, vocab_size, (64,), device=device)
    loss = fn(e, w, t)
    # Scale the loss like grad_accum/GradScaler do so the backend's
    # downstream-gradient scaling path is exercised during the probe too.
    loss_scale = 0.25
    (loss * loss_scale).backward()
    e_ref = e.detach().float().requires_grad_(True)
    w_ref = w.detach().float().requires_grad_(True)
    ref = F.cross_entropy(F.linear(e_ref, w_ref), t)
    ref.backward()
    with torch.no_grad():
        grad_e_rel = float(
            (e.grad.float() - e_ref.grad * loss_scale).norm() / (e_ref.grad.norm() * loss_scale + 1e-8)
        )
        grad_w_rel = float(
            (w.grad.float() - w_ref.grad * loss_scale).norm() / (w_ref.grad.norm() * loss_scale + 1e-8)
        )
        loss_diff = abs(float(loss.item()) - float(ref.item()))
    return (
        torch.isfinite(loss).item()
        and torch.isfinite(e.grad).all().item()
        and torch.isfinite(w.grad).all().item()
        and loss_diff < 5e-2
        and grad_e_rel < 1e-1
        and grad_w_rel < 1e-1
    )


def probe_fused_ce(device, dtype=torch.float16):
    """Pick the fastest verified fused linear-CE backend for this GPU."""
    global _CE_BACKEND
    _CE_BACKEND = "chunked_fallback"
    _CE_PROBE_NOTES.clear()
    if torch.device(device).type != "cuda":
        _CE_PROBE_NOTES.append("cuda unavailable; using chunked fallback")
        return False
    candidates = []
    if _cce_linear_cross_entropy is not None:
        candidates.append(
            (
                "cut_cross_entropy",
                lambda e, w, t: _cce_linear_cross_entropy(e, w, t, reduction="mean"),
                128,
            )
        )
    else:
        _CE_PROBE_NOTES.append("cut_cross_entropy not installed")
    if _liger_flce_function is not None:
        # V=20000 exercises the same 32768-wide Triton block used by the real
        # 50304-token vocabulary so T4 resource limits fail here, not mid-step.
        candidates.append(("liger_flce", _liger_linear_cross_entropy, 20000))
    else:
        _CE_PROBE_NOTES.append("liger-kernel not installed")
    for name, fn, vocab_size in candidates:
        try:
            if _check_ce_backend(fn, device, dtype, vocab_size=vocab_size):
                _CE_BACKEND = name
                return True
            _CE_PROBE_NOTES.append(f"{name}: validation failed")
        except Exception as exc:
            _CE_PROBE_NOTES.append(f"{name}: {type(exc).__name__}: {str(exc)[:400]}")
    return False


def ce_backend_name():
    return _CE_BACKEND


def ce_probe_notes():
    return list(_CE_PROBE_NOTES)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)


def precompute_rope(dim, max_seq, base=10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq, device=device).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(x, cos, sin, pos_offset=0, position_ids=None):
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    t = x.shape[2]
    x1, x2 = x[..., :half], x[..., half:]
    if position_ids is not None:
        # position_ids: (B, T)
        c = cos[position_ids].unsqueeze(1).to(x.dtype)  # (B, 1, T, D/2)
        s = sin[position_ids].unsqueeze(1).to(x.dtype)
    else:
        c = cos[pos_offset:pos_offset + t, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
        s = sin[pos_offset:pos_offset + t, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _doc_position_ids(doc_ids):
    """Return 0-based position ids that reset whenever doc_ids changes."""
    B, T = doc_ids.shape
    device = doc_ids.device
    positions = torch.zeros((B, T), dtype=torch.long, device=device)
    if T > 1:
        same = doc_ids[:, 1:] == doc_ids[:, :-1]
        # Track index of the most recent document start using cummax.
        idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        starts = torch.zeros((B, T), dtype=torch.long, device=device)
        starts[:, 1:] = torch.where(~same, idx[:, 1:], torch.zeros_like(idx[:, 1:]))
        last_start = torch.cummax(starts, dim=1).values
        positions = idx - last_start
    return positions


def _doc_causal_mask(doc_ids):
    """Boolean attention mask (B, 1, T, T): True where token i may attend to token j."""
    B, T = doc_ids.shape
    causal = torch.ones((T, T), dtype=torch.bool, device=doc_ids.device).tril()
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2._residual_proj = True

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GQA(nn.Module):
    def __init__(self, dim, n_head, n_kv_head, max_seq, dropout, qk_norm=True, rope_base=10000.0):
        super().__init__()
        assert dim % n_head == 0
        assert n_head % n_kv_head == 0
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = dim // n_head
        self.groups = n_head // n_kv_head
        self.q = nn.Linear(dim, n_head * self.head_dim, bias=False)
        self.k = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.v = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.o = nn.Linear(n_head * self.head_dim, dim, bias=False)
        self.o._residual_proj = True
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.drop = nn.Dropout(dropout)
        self.dropout = float(dropout)
        cos, sin = precompute_rope(self.head_dim, max_seq, base=rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, kv_cache=None, doc_ids=None, position_ids=None, attn_mask=None, return_cache=True):
        B, T, C = x.shape
        pos_offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        if position_ids is None and pos_offset + T > self.cos.shape[0]:
            raise ValueError(f"Sequence position {pos_offset + T} exceeds max_seq {self.cos.shape[0]}")

        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, self.cos, self.sin, pos_offset=pos_offset, position_ids=position_ids)
        k = apply_rope(k, self.cos, self.sin, pos_offset=pos_offset, position_ids=position_ids)

        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_cache = (k, v) if return_cache else None

        # expand kv heads
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)

        # flash attention via SDPA
        attn_drop = self.dropout if self.training else 0.0
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=attn_drop, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=(kv_cache is None))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.drop(self.o(y))
        return y, new_cache


class Block(nn.Module):
    def __init__(self, dim, n_head, n_kv_head, max_seq, mlp_hidden, dropout, qk_norm=True, rope_base=10000.0):
        super().__init__()
        self.ln1 = RMSNorm(dim)
        self.attn = GQA(dim, n_head, n_kv_head, max_seq, dropout, qk_norm=qk_norm, rope_base=rope_base)
        self.ln2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, kv_cache=None, position_ids=None, attn_mask=None, return_cache=True):
        a, new_cache = self.attn(
            self.ln1(x), kv_cache=kv_cache, position_ids=position_ids, attn_mask=attn_mask,
            return_cache=return_cache,
        )
        x = x + a
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, new_cache


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_seq,
        n_layer,
        n_head,
        n_kv_head,
        dim,
        mlp_mult=4,
        dropout=0.0,
        mlp_hidden=None,
        qk_norm=True,
        rope_base=10000.0,
        grad_checkpoint=False,
    ):
        super().__init__()
        self.max_seq = max_seq
        self.n_layer = n_layer
        self.grad_checkpoint = grad_checkpoint
        # Set by the CUDA fp16 trainer; keeps residual activations in fp16
        # without tracing autocast-state queries inside torch.compile.
        self.residual_dtype = None
        hidden = int(mlp_hidden) if mlp_hidden is not None else int(dim * mlp_mult)
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(dim, n_head, n_kv_head, max_seq, hidden, dropout, qk_norm=qk_norm, rope_base=rope_base)
                for _ in range(n_layer)
            ]
        )
        self.ln_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layer).
        res_std = 0.02 / math.sqrt(2 * max(1, n_layer))
        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "_residual_proj", False):
                nn.init.normal_(m.weight, mean=0.0, std=res_std)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def configure_optimizers(self, weight_decay, learning_rate, betas=(0.9, 0.95), device_type="cpu", optimizer="adamw", muon_lr=0.02, muon_momentum=0.95):
        """Split params for AdamW or hybrid Muon+AdamW.

        Hybrid Muon: Muon for 2D hidden matrix weights (attn/MLP), AdamW for
        embeddings, lm_head, biases, and norms.
        """
        seen = set()
        muon_params = []
        adamw_decay = []
        adamw_nodecay = []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_2d = p.dim() >= 2
            is_embed_or_head = ("tok_emb" in name or "lm_head" in name)
            if optimizer == "muon" and is_2d and not is_embed_or_head:
                muon_params.append(p)
            elif is_2d:
                adamw_decay.append(p)
            else:
                adamw_nodecay.append(p)

        use_fused = device_type == "cuda"
        if optimizer == "muon":
            from muon import Muon
            muon = Muon(muon_params, lr=muon_lr, momentum=muon_momentum, nesterov=True, weight_decay=weight_decay)
            for g in muon.param_groups:
                g["muon"] = True
                g["initial_lr"] = muon_lr
            groups = []
            if adamw_decay:
                groups.append({"params": adamw_decay, "weight_decay": weight_decay, "muon": False, "initial_lr": learning_rate})
            if adamw_nodecay:
                groups.append({"params": adamw_nodecay, "weight_decay": 0.0, "muon": False, "initial_lr": learning_rate})
            try:
                adamw = torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=use_fused)
            except Exception:
                adamw = torch.optim.AdamW(groups, lr=learning_rate, betas=betas)
            return HybridOptimizer(muon=muon, adamw=adamw)

        groups = [
            {"params": adamw_decay, "weight_decay": weight_decay},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ]
        try:
            return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=use_fused)
        except Exception:
            return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)


    def forward(self, idx, targets=None, kv_caches=None, loss_mask=None, doc_ids=None, return_logits=True):
        B, T = idx.shape
        if T > self.max_seq:
            raise ValueError(f"Sequence length {T} exceeds max_seq {self.max_seq}")
        position_ids = None
        attn_mask = None
        if doc_ids is not None and kv_caches is None:
            position_ids = _doc_position_ids(doc_ids)
            attn_mask = _doc_causal_mask(doc_ids)

        x = self.tok_emb(idx)
        # Keep the residual stream in fp16 instead of letting fp32 embedding
        # output force dtype casts at every linear/norm layer.
        if self.residual_dtype is not None and x.dtype != self.residual_dtype:
            x = x.to(self.residual_dtype)
        x = self.drop(x)
        return_caches = (kv_caches is not None) or ((not self.training) and targets is None)
        new_caches = [] if return_caches else None
        use_ckpt = self.grad_checkpoint and self.training and kv_caches is None
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if use_ckpt:
                def _run(inp, b=block):
                    out, _ = b(inp, None, position_ids, attn_mask)
                    return out
                x = checkpoint(_run, x, use_reentrant=False)
                if return_caches:
                    new_caches.append(None)
            else:
                x, nc = block(
                    x, kv_cache=cache, position_ids=position_ids, attn_mask=attn_mask,
                    return_cache=return_caches,
                )
                if return_caches:
                    new_caches.append(nc)
        x = self.ln_f(x)
        loss = None
        logits = None
        if targets is not None and not return_logits:
            loss = linear_cross_entropy_loss(x, self.lm_head.weight, targets, loss_mask)
        else:
            logits = self.lm_head(x)
            if targets is not None:
                logits_flat = logits.view(-1, logits.size(-1))
                targets_flat = targets.view(-1)
                if loss_mask is not None:
                    mask_flat = loss_mask.view(-1).bool()
                    if mask_flat.any():
                        loss = F.cross_entropy(logits_flat[mask_flat], targets_flat[mask_flat])
                    else:
                        loss = logits_flat.sum() * 0.0
                else:
                    loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss, new_caches

    @staticmethod
    def _sample_next_token(logits, seen_tokens=None, temperature=0.8, top_k=50, top_p=1.0, min_p=0.0, repetition_penalty=1.0):
        next_logits = logits.float().clone()
        if repetition_penalty and repetition_penalty != 1.0 and seen_tokens is not None:
            # Sign-aware repetition penalty (HuggingFace convention).
            for b in range(next_logits.size(0)):
                tok_ids = seen_tokens[b].unique()
                vals = next_logits[b, tok_ids]
                next_logits[b, tok_ids] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        next_logits = next_logits / max(temperature, 1e-5)
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits = torch.where(
                next_logits < v[:, [-1]],
                torch.tensor(float("-inf"), device=next_logits.device, dtype=next_logits.dtype),
                next_logits,
            )
        if min_p is not None and min_p > 0.0:
            probs = F.softmax(next_logits, dim=-1)
            max_prob = probs.max(dim=-1, keepdim=True).values
            mask = probs < (min_p * max_prob)
            # Always keep the single most likely token.
            top1 = probs.argmax(dim=-1, keepdim=True)
            mask.scatter_(1, top1, False)
            next_logits = next_logits.masked_fill(mask, float("-inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs_sorted, dim=-1)
            mask = cum - probs_sorted > top_p
            mask[..., 0] = False
            sorted_logits[mask] = float("-inf")
            next_logits = torch.scatter(next_logits, 1, sorted_idx, sorted_logits)
        probs = F.softmax(next_logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate_stream(
        self,
        idx,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        stop_token_ids=None,
        eos_token_id=None,
        vocab_mask_max=None,
    ):
        """Yield generated token tensors (B, 1) one step at a time using KV cache."""
        if stop_token_ids is None:
            stop_set = set()
        else:
            stop_set = set(stop_token_ids)
        if eos_token_id is not None:
            stop_set.add(eos_token_id)

        if idx.size(1) > self.max_seq:
            idx = idx[:, -self.max_seq:]
        steps = min(max_new_tokens, self.max_seq - idx.size(1))
        if steps <= 0:
            return
        if stop_set and idx.size(0) != 1:
            raise ValueError("stop_token_ids is only supported for batch_size == 1")

        seen = idx if (repetition_penalty and repetition_penalty != 1.0) else None
        logits, _, caches = self(idx, kv_caches=None)
        last_logits = logits[:, -1, :]
        for step_i in range(steps):
            if vocab_mask_max is not None and last_logits.size(-1) > vocab_mask_max:
                last_logits = last_logits.clone()
                last_logits[..., vocab_mask_max:] = float("-inf")
            next_tok = self._sample_next_token(
                last_logits,
                seen_tokens=seen,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
            )
            if stop_set and int(next_tok.item()) in stop_set:
                break
            yield next_tok
            if seen is not None:
                seen = torch.cat([seen, next_tok], dim=1)
            if step_i + 1 < steps:
                logits, _, caches = self(next_tok, kv_caches=caches)
                last_logits = logits[:, -1, :]

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        stop_token_ids=None,
        eos_token_id=None,
        vocab_mask_max=None,
    ):
        if idx.size(1) > self.max_seq:
            idx = idx[:, -self.max_seq:]
        out_tokens = list(
            self.generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_token_ids,
                eos_token_id=eos_token_id,
                vocab_mask_max=vocab_mask_max,
            )
        )
        if not out_tokens:
            return idx
        return torch.cat([idx] + out_tokens, dim=1)


class HybridOptimizer(torch.optim.Optimizer):
    """Small wrapper so trainer/scaler can treat Muon+AdamW as one optimizer."""

    def __init__(self, muon, adamw):
        self.muon = muon
        self.adamw = adamw
        self.defaults = {}
        self.param_groups = list(adamw.param_groups) + list(muon.param_groups)
        self.state = {}
        self._is_hybrid_muon = True

    def zero_grad(self, set_to_none=True):
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.adamw.step()
        self.muon.step()
        return loss

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state):
        if isinstance(state, dict) and "adamw" in state and "muon" in state:
            self.adamw.load_state_dict(state["adamw"])
            self.muon.load_state_dict(state["muon"])
        else:
            # Backward compat: old AdamW-only state dict.
            try:
                self.adamw.load_state_dict(state)
            except Exception:
                pass


