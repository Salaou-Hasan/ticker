"""Fast Muon optimizer (Momentum Orthogonalized by Newton-Schulz).

Hybrid usage: Muon on 2D hidden weight matrices, AdamW on embeddings/head/
norms/biases.

Throughput design (T4-friendly):
- Newton-Schulz runs batched via ``torch.bmm`` across all same-shape matrices
  (e.g. all 12 layers at once) instead of 60 serial eager calls.
- Uses fp16 tensor cores on pre-Ampere GPUs (T4 SM 7.5) and bf16 on Ampere+;
  bf16 on T4 is emulated by PyTorch and was the main cause of Muon slowdown.
- Normalization is done in fp32 before casting so small gradients cannot
  underflow fp16.
- Momentum/Nesterov updates use ``torch._foreach_*`` fused kernels.
"""

import torch


def _ns_compute_dtype(device):
    if device.type != "cuda":
        return torch.float32
    try:
        major = torch.cuda.get_device_capability(device)[0]
    except Exception:
        major = 0
    return torch.bfloat16 if major >= 8 else torch.float16


def _zeropower_via_newtonschulz5(G, steps=5, eps=1e-7, compute_dtype=None):
    """Single-matrix reference Newton-Schulz orthogonalization."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    if compute_dtype is None:
        compute_dtype = _ns_compute_dtype(G.device)
    X = G.to(torch.float32)
    X = X / (X.norm() + eps)
    X = X.to(compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _batched_newtonschulz5(g2s, transposed_flags, steps=5, eps=1e-7, compute_dtype=torch.float16):
    """Orthogonalize a list of matrices of identical shape in one batched pass.

    ``g2s[i]`` has shape (out, in); if ``transposed_flags[i]`` it is transposed
    internally so the NS work matrix is (small, large). Returns a list matching
    the original orientations in ``compute_dtype``.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    normed = []
    for g2, tr in zip(g2s, transposed_flags):
        gf = g2.to(torch.float32)
        norm = torch.linalg.vector_norm(gf) + eps
        x = gf / norm
        if tr:
            x = x.T
        normed.append(x.to(compute_dtype))
    X = torch.stack(normed, dim=0)  # (B, small, large)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        AA = torch.bmm(A, A)
        B = AA.mul_(c).add_(A, alpha=b)
        BX = torch.bmm(B, X)
        X = BX.add_(X, alpha=a)
    out = []
    for i, tr in enumerate(transposed_flags):
        u = X[i]
        if tr:
            u = u.T
        out.append(u)
    return out


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            # Collect active 2D params and build shape buckets.
            active = []
            fallback = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if p.ndim != 2 or g.ndim != 2:
                    fallback.append((p, g))
                    continue
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                rows, cols = p.shape
                active.append((p, g, buf, rows > cols))

            if active:
                grads = [a[1] for a in active]
                bufs = [a[2] for a in active]
                if momentum != 0:
                    torch._foreach_mul_(bufs, momentum)
                    torch._foreach_add_(bufs, grads)
                    if nesterov:
                        g2s = torch._foreach_add(grads, bufs, alpha=momentum)
                    else:
                        g2s = list(bufs)
                else:
                    g2s = list(grads)
                g2_map = {id(a[0]): g2 for a, g2 in zip(active, g2s)}

                buckets = {}
                for p, g, buf, tr in active:
                    rows, cols = p.shape
                    key = (p.device, min(rows, cols), max(rows, cols))
                    buckets.setdefault(key, []).append((p, tr))

                for (dev, small, large), entries in buckets.items():
                    transposed_flags = [e[1] for e in entries]
                    bucket_g2 = [g2_map[id(e[0])] for e in entries]
                    compute_dtype = _ns_compute_dtype(dev)
                    updates = _batched_newtonschulz5(
                        bucket_g2, transposed_flags, steps=ns_steps, compute_dtype=compute_dtype
                    )
                    for (p, tr), upd in zip(entries, updates):
                        rows, cols = p.shape
                        scale = max(1.0, rows / cols) ** 0.5
                        if wd != 0:
                            p.mul_(1 - lr * wd)
                        p.add_(upd.to(torch.float32), alpha=-lr * scale)

            for p, g in fallback:
                p.add_(g, alpha=-lr)
        return loss
