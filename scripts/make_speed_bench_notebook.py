"""Generate the isolated Kaggle T4 speed benchmark notebook.

Embeds the exact local config.py / muon.py / model.py / speed_bench.py so the
kernel is self-contained and does not depend on a GitHub push.
"""
import itertools
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_OUT = os.path.join("kaggle", "speed_bench", "kaggle_speed_bench.ipynb")
EMBED_MODULE_SOURCES = {
    "config.py": "core/config.py",
    "muon.py": "core/muon.py",
    "model.py": "core/model.py",
    "speed_bench.py": "benchmarks/speed_bench.py",
}
EMBED_MODULES = tuple(EMBED_MODULE_SOURCES)

cells = []
_ids = itertools.count()


def _id():
    return f"cell{next(_ids):04d}"


def md(text):
    cells.append({
        "cell_type": "markdown",
        "id": _id(),
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")],
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "id": _id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.split("\n")],
    })


def _read(module_name):
    rel_path = EMBED_MODULE_SOURCES.get(module_name, module_name)
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        return f.read()


md(r"""# Ticker T4 Speed Benchmark (isolated, synthetic tokens)

Measures the exact Ticker-114M training step (GPT + Muon + DDP fp16 + Liger CE)
on 2xTesla T4 using synthetic token batches, so it needs no token cache and
never reads or writes checkpoints.

**Phase 1 (`VERIFY_RESULT`)** compares candidate speed levers against baseline
loss/gradients/one optimizer step (fused QKV + gate/up GEMMs, cached fp16 CE
weight cast, Liger chunk size 128 fp32/fp16 accumulation).

**Phase 2 (`SPEED_BENCH_RESULT`)** A/B times each lever and stacked configs:
compile modes (`reduce-overhead` CUDA graphs, `max-autotune-no-cudagraphs`),
larger token batches (16x5 and 20x4 = 163,840 tokens/step), Liger chunk size,
fused projections, and profiler kernel tables for baseline and the stacked run.

Run only when no training kernel needs the T4 quota; this notebook is isolated.
Edit `BENCH_CONFIGS` below to trim or extend the matrix.""")

code("""# Install the same fused CE package used by training (T4-compatible 0.8.7).
!pip install -q liger-kernel==0.8.7 || true
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(i, p.name, round(p.total_memory / 1e9, 2), "GB", "sm", p.major, p.minor)
""")

for module in EMBED_MODULES:
    code(f"%%writefile /kaggle/working/{module}\n" + _read(module))

code(r"""# ===================== PHASE 1: NUMERIC VERIFICATION =====================
import json, os, subprocess, sys, time

WORK_DIR = "/kaggle/working"
os.chdir(WORK_DIR)
sys.path.insert(0, WORK_DIR)

VERIFY_CASES = [
    ("fused_proj", ["--fused-qkv", "--fused-gate-up"]),
    ("cache_ce_cast", ["--cache-ce-cast"]),
    ("liger_chunk128_fp32", ["--liger-chunk-mem-const", "128"]),
    ("liger_chunk128_fp16", ["--liger-chunk-mem-const", "128", "--liger-accum-dtype", "fp16"]),
]
verify_results = []
for name, extra in VERIFY_CASES:
    cmd = [sys.executable, "speed_bench.py", "--verify",
           "--verify-batch", "4", "--verify-seq", "1024", "--verify-ga", "2"] + extra
    print(f"=== VERIFY {name} ===", flush=True)
    try:
        proc = subprocess.run(cmd, cwd=WORK_DIR, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=900)
        out = proc.stdout or ""
        print(out[-5000:], flush=True)
        for line in out.splitlines():
            if line.startswith("VERIFY_RESULT "):
                r = json.loads(line[len("VERIFY_RESULT "):])
                r["case"] = name
                verify_results.append(r)
                print(
                    f"[verify] {name}: loss_diff={r['loss_abs_diff']:.3g} "
                    f"grad_rel={r['grad_rel_l2']:.3g} max_abs={r['grad_max_abs_diff']:.3g} "
                    f"worst={r['grad_worst_param']}({r['grad_worst_param_rel']:.2e}) "
                    f"param_rel={r['param_rel_l2_after_step']:.3g}",
                    flush=True,
                )
    except Exception as exc:
        print(f"[verify] {name} failed: {exc}", flush=True)
print("VERIFY_SUMMARY " + json.dumps(verify_results, separators=(",", ":")), flush=True)
""")

code(r"""# ===================== SDPA BACKEND PROBE (T4 attention lever) =====================
import torch, torch.nn.functional as F
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception as exc:
    print("[attn] sdpa_kernel unavailable:", exc)

if torch.cuda.is_available():
    B, H, T, D = 16, 12, 1024, 64
    q0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    k0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    v0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)

    def _time_attn(backend, iters=5):
        def run():
            qq = q0.detach().requires_grad_(True)
            kk = k0.detach().requires_grad_(True)
            vv = v0.detach().requires_grad_(True)
            if backend is None:
                y = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
            else:
                with sdpa_kernel(backend):
                    y = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
            y.float().sum().backward()
        for _ in range(2):
            run()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            run()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    cases = [("default", None)]
    for nm in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"):
        try:
            cases.append((nm, getattr(SDPBackend, nm)))
        except Exception:
            pass
    for nm, be in cases:
        try:
            ms = _time_attn(be)
            print(f"[attn] {nm}: {ms:.2f} ms per fwd+bwd (B={B},H={H},T={T},D={D},causal,fp16)", flush=True)
        except Exception as exc:
            print(f"[attn] {nm}: unavailable ({type(exc).__name__}: {str(exc)[:160]})", flush=True)
""")

code(r"""# ===================== PHASE 2: SPEED MATRIX (2xT4 via torchrun) =====================
BASE = ["--batch-size", "16", "--grad-accum", "4", "--seq", "1024",
        "--warmup-steps", "2", "--measure-steps", "8"]
FUSED = ["--fused-qkv", "--fused-gate-up"]
LIGER128 = ["--liger-chunk-mem-const", "128"]
STACK = FUSED + ["--cache-ce-cast"] + LIGER128

BENCH_CONFIGS = [
    ("baseline", BASE + ["--profile"]),
    ("fused_proj", BASE + FUSED),
    ("cache_ce_cast", BASE + ["--cache-ce-cast"]),
    ("liger_chunk128_fp32", BASE + LIGER128),
    ("liger_chunk128_fp16", BASE + LIGER128 + ["--liger-accum-dtype", "fp16"]),
    ("compile_reduce_overhead", BASE + ["--compile-mode", "reduce-overhead"]),
    ("compile_max_autotune_forced", BASE + ["--compile-mode", "max-autotune-no-cudagraphs",
                                           "--force-big-gpu"]),
    ("bs16_ga5", ["--batch-size", "16", "--grad-accum", "5", "--seq", "1024",
                  "--warmup-steps", "2", "--measure-steps", "8"]),
    ("bs20_ga4", ["--batch-size", "20", "--grad-accum", "4", "--seq", "1024",
                  "--warmup-steps", "2", "--measure-steps", "8"]),
    ("stack_bs20_default", ["--batch-size", "20", "--grad-accum", "4", "--seq", "1024",
                            "--warmup-steps", "2", "--measure-steps", "8",
                            "--profile"] + STACK),
    ("stack_bs16_ga5_default", ["--batch-size", "16", "--grad-accum", "5", "--seq", "1024",
                                "--warmup-steps", "2", "--measure-steps", "8"] + STACK),
    ("stack_bs20_reduce_overhead", ["--batch-size", "20", "--grad-accum", "4", "--seq", "1024",
                                    "--warmup-steps", "2", "--measure-steps", "8",
                                    "--compile-mode", "reduce-overhead"] + STACK),
]
results = []
for name, extra in BENCH_CONFIGS:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc_per_node=2", "speed_bench.py", "--label", name] + extra
    print(f"=== SPEED {name} ===", flush=True)
    print("cmd:", " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=WORK_DIR, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=1800)
        out = proc.stdout or ""
        print(out[-12000:], flush=True)
        parsed = None
        for line in out.splitlines():
            if line.startswith("SPEED_BENCH_RESULT "):
                try:
                    parsed = json.loads(line[len("SPEED_BENCH_RESULT "):])
                except Exception:
                    parsed = None
        if parsed is None:
            parsed = {"label": name, "failed": True, "returncode": proc.returncode}
        parsed["wall_s"] = time.time() - t0
    except Exception as exc:
        parsed = {"label": name, "failed": True, "error": str(exc), "wall_s": time.time() - t0}
        print(f"[speed] {name} failed: {exc}", flush=True)
    results.append(parsed)
    if not parsed.get("failed"):
        print(
            f"[speed] {name}: median {parsed['median_step_time']:.3f}s | "
            f"{parsed['median_tokens_per_sec']:.0f} tok/s | "
            f"{parsed['tokens_per_step']} tok/step | peak {parsed['peak_alloc_gb']:.2f} GB",
            flush=True,
        )

with open(os.path.join(WORK_DIR, "speed_bench_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("\n=== SPEED SUMMARY ===", flush=True)
print(f"{'label':28s} {'median_s':>9s} {'tok/s':>8s} {'tok/step':>9s} {'peakGB':>7s} {'status'}", flush=True)
for r in results:
    if r.get("failed"):
        print(f"{r.get('label',''):28s} {'-':>9s} {'-':>8s} {'-':>9s} {'-':>7s} {r.get('error') or 'FAILED'}", flush=True)
    else:
        print(
            f"{r['label']:28s} {r['median_step_time']:9.3f} {r['median_tokens_per_sec']:8.0f} "
            f"{r['tokens_per_step']:9d} {r['peak_alloc_gb']:7.2f} ok",
            flush=True,
        )
print("SPEED_SUMMARY_JSON " + json.dumps(results, separators=(",", ":")), flush=True)
""")


def build_notebook():
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def main():
    out_path = os.path.join(ROOT, NOTEBOOK_OUT)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(build_notebook(), f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
