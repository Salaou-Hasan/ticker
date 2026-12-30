# T4 speed optimization research (V20/V22 training, 2xTesla T4)

## Baseline and target

From `benchmarks/v21/kaggle_v26.log` (2,400 measured steps, torch 2.11.0+cu130, 2xT4,
batch/GPU 16, grad_accum 4, seq 1024 = 131,072 tokens/step):

| metric | value |
|---|---:|
| median step time | 3.379 s |
| mean step time | 3.448 s |
| median throughput | 38,787 tok/s |
| p05 / p25 / p75 / p95 step | 3.280 / 3.327 / 3.509 / 3.564 s |
| best observed step | 2.851 s (45,978 tok/s) |
| GPU memory (per T4) | 7.607 -> 8.429 GB |
| compile step (step 1) | 79.1 s |

Ticker is 114.15M params (12 layers, d=768, H=12, KV=4, head_dim=64,
SwiGLU hidden=2048, padded vocab 50304, tied embedding/head, BLOCK_SIZE=1024).
Approximate fwd+bwd work is ~0.80 TFLOP/token:
- CE linear+CE: ~29% of FLOPs (~232 MFLOP/token)
- transformer projections/MLP matmuls: ~57% (~453 MFLOP/token)
- attention core QK/AV: ~14% (~113 MFLOP/token)

Baseline is ~30.9 TFLOPS combined (~15.5 TFLOPS/GPU = ~24% of T4 65 TFLOPS fp16 peak).
Target **163,840 tokens/step at <3.5 s** needs **>=46,811 tok/s**, i.e. **+20.7%**
throughput over the current median (or matching the observed best step while doing
25% more tokens). There is no single config tweak that gives +20%; the realistic
path is a stack of T4-specific kernel/overhead wins validated in isolation.

## Negative result: FP16 accumulate is not a T4 2x lever

`torch.backends.cuda.matmul.allow_fp16_accumulation = True` exists in torch 2.11,
but the half-rate FP32-accumulate cap applies to GeForce consumer cards. Tesla T4
(professional TU104, 40 SMs, 65 TFLOPS FP16) runs full-rate with FP32 accumulate
(40 SM * 8 TC * 64 FMA/cycle * 2 * 1.59 GHz ~= 65 TFLOPS). The benchmark still
includes an `--allow-fp16-accum` sanity check, but this should not be counted as
a speedup lever. Sources: NVIDIA Turing Tuning Guide, gpu-unlock README.

## Ranked levers

### 1. Compile/CUDA-graph/autotune tuning on T4 (expected 5-15% cumulative)

- Current trainer uses `torch.compile(raw)` default mode: **no CUDA graphs**, no
  GEMM template autotune. `mode="reduce-overhead"` enables CUDA graphs for the
  compiled transformer body, which should cut launch gaps for the many small
  RMSNorm/RoPE/residual/dropout pointwise kernels. Risk: DDP `no_sync` + cudagraph
  buffer reuse and memory overhead must be tested; `compile_options` is now wired
  in the trainer so a graph-capture failure can be isolated.
- `torch._inductor.utils.is_big_gpu()` in torch 2.11 hardcodes `min_sms=68` for
  CUDA (T4 has 40 SMs), so `max-autotune` logs ``Not enough SMs to use
  max_autotune_gemm mode`` and skips Triton GEMM template autotuning. The benchmark
  has `--force-big-gpu`, which monkeypatches `is_big_gpu` before compile so
  `max-autotune-no-cudagraphs` actually evaluates Triton templates against cuBLAS
  on T4. This can win or lose depending on shape; measure both.
- `torch.compile` is applied to `raw` before DDP wrapping, matching current code;
  keep the transformer body compiled and only keep fused CE opaque.

### 2. Liger FLCE chunk size / accumulation tuning (expected 1-5%)

Liger 0.8.7 FLCE internals for V=50304, H=768, BT=16384 (micro-batch tokens):
- Current `LIGER_CHUNK_MEM_CONST=16` -> `inc_factor=ceil(V/(16*H))=5` ->
  `chunk_size=4096`, 4 chunks. Each chunk materializes logits (`4096x50304` fp16
  ~= 412 MB) and runs chunk reductions.
- `chunk_mem_const=64` -> 8192 rows (2 chunks); `128` -> 16384 rows (1 chunk,
  ~1.65 GB transient logits). Fewer chunk reductions and larger GEMMs should help;
  memory fits on 16 GB (baseline 8.43 GB + up to ~1.2-2 GB extra), verify with the
  benchmark's peak memory readout.
- On sm75 (T4), Liger takes the legacy backward path
  `grad_weight += torch.mm(grad_logits_chunk.t(), _input_chunk).float()` because
  the in-place `addmm(..., out_dtype=float32)` fast path is guarded to sm80+ (PR
  #1316). `accum_dtype=torch.float32` is the safe default; `accum_dtype=None`
  (fp16 accumulation) reduces buffer size and may be faster, but must pass the
  numerical verify gate before training use.
- Liger 0.8.7 still has `total_n_non_ignore = target_mask.sum().item()` (a CUDA
  sync per forward, upstream TODO). Every token is valid in pretrain (`loss_mask`
  is None / all-ones), so patching/vendoring Liger to avoid that sync is a future
  micro-optimization; measure with the profiler first.

### 3. Turing-specific attention kernels (expected 4-10% if attention is ~15-20% of wall)

Baseline uses SDPA memory-efficient attention on sm75 with `repeat_interleave` K/V
expansion and transposes `(B,T,H,D) -> (B,H,T,D)` per layer. Candidates found:

1. **ssiu/flash-attention-turing** (CUDA FA2 for sm75, active through 2026-09-14,
   147 stars, no LICENSE file): head dims 64/96/128, causal, GQA, varlen, packed
   QKV, fp16; expects `(B,T,H,D)` layout; T=1024 is a multiple of 128. README T4
   numbers claim up to **2.19x fwd (non-causal) / 1.95x causal** and **1.35x/1.51x
   bwd** vs PyTorch SDPA. Install from source (`MAX_JOBS=2 pip install .`, builds
   sm_75 CUDA sources), validate numerics, and wrap so the custom op doesn't break
   torch.compile.
   https://github.com/ssiu/flash-attention-turing
2. **TimmyHeart/FlashAttention-Turing-V2** (V2.3.2 fork of the above, sm75,
   head dims 32/64/96/128, MHA/GQA/MQA, custom scale, CUDA-graph fwd+bwd tested
   on sm75 with torch 2.11.0+cu130 / CUDA 13.0, 72/72 correctness, host dispatch
   ~13.7 us vs SDPA 25.7 us). Release wheels target torch 2.14/cu130, so Kaggle
   torch 2.11 needs a source build (`FLASH_TURING_NATIVE_D32=1 SEPV=1 FASTSM=1
   SMALLM=2 CAUSAL_REVERSE=1 D96_M64_N128=1 TORCH_CUDA_ARCH_LIST=7.5`). Low-star
   fork without license: audit before production.
   https://github.com/TimmyHeart/FlashAttention-Turing-V2
3. **Chennesxu/triton-turing** (MIT, active 2026-12-23, 56 stars): Triton 3.7 fork
   restoring SM75 software pipelining without `cp.async` plus Turing autotune;
   claims FA2 fwd **1.7-2.1x** vs PyTorch SDPA xformers and **+22-28% vs CUDA/CUTLASS
   FA Turing at hd64** (+4-10% hd128); backward +49-51% at hd64, -1-2% at hd128.
   FP16 GEMM only 87-89% of cuBLAS, so keep cuBLAS for linears. Main risk: replacing
   the Triton 3.6 bundled with torch 2.11 can affect Liger/Inductor; isolate in a
   separate environment and copy only the attention kernel if needed.
   https://github.com/Chennesxu/triton-turing
4. Cheapest first check: the benchmark notebook includes an SDPA backend probe
   (`FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`) on the exact
   `B=16,H=12,T=1024,D=64` causal fp16 shape. If cuDNN attention is available and
   faster on T4 in torch 2.11, that needs no source build.

Expected total gain depends on attention's profiled wall share; use the profiler
table from the benchmark's baseline/stack runs before investing in source builds.

### 4. Explicit fused QKV and gate+up projections (expected 2-5%)

Current model launches separate `q/k/v` linears (`768 -> 768/256/256`) and
separate SwiGLU `w1/w3` linears (`768 -> 2048` each). Fusing to one QKV GEMM
(`768 -> 1280`) and one gate+up GEMM (`768 -> 4096`) reads the input once instead
of 3x/2x, halves launches, and doubles GEMM N for better T4 tile efficiency.
Implemented in `model.py` via `torch.cat` of the existing weight tensors (flags
`TICKER_FUSED_QKV`, `TICKER_FUSED_GATE_UP` / config keys `fused_qkv`,
`fused_gate_up`): autograd and Muon still see the original separate parameters
and checkpoints stay unchanged; math is identical (weighted sum order only).
Expected smaller than attention/CE because M=16384 is already large, but it is
low-risk and stacks.

### 5. Larger token batch / step (needed to reach 163,840 tokens/step)

Two ways to reach 163,840 tokens/step on 2xT4 (both in benchmark matrix):
- `batch_size=20, grad_accum=4` (4 microbatches, M=20480 tokens/GPU): +25% tokens
  per step with one fewer microbatch than 16x5; larger GEMMs and 20% lower
  optimizer/clip/step overhead per token. Estimated peak memory ~10-11 GB vs
  8.43 GB baseline; should fit on 16 GB. Wave alignment: T4 has 40 SMs; M=20480
  is 160 tiles of 128, dividing evenly across 40 SMs (whereas M=16384 is 128
  tiles). The actual T4 memory and speed are measured by `bs20_ga4`.
- `batch_size=16, grad_accum=5` (5 microbatches, same per-microbatch memory as
  baseline): guaranteed memory-safe way to hit 163,840 tokens/step, but per-step
  step time scales with 5 microbatches; it mainly helps if per-step fixed cost is
  significant. Compare against `bs20_ga4` in the benchmark.
Also included as a memory-headroom probe is `bs16_ga5` and (optionally) larger
microbatches. Adopting a larger tokens/step changes `max_steps` for a fixed token
budget and thus LR schedule/effective batch semantics; keep that decision separate
from pure speed validation.

### 6. Cached lm_head fp16 cast (small, free)

`LinearCEBackend.loss()` did `weight.to(compute_dtype)` on every microbatch,
creating a fresh fp16 copy of the 50304x768 fp32 lm_head (~77 MB allocation +
231 MB copy) and a cast-back in backward each microbatch. `CACHE_CE_CAST` now
caches one fp16 cast per optimizer step using `_CachedCastWeight` (custom autograd
routes gradients back to the fp32 master weight so DDP/Muon hooks still fire);
`reset_ce_weight_cache()` is called at each step in the trainer. Expected only
~0.1-1% (memory bandwidth estimate ~6 ms/step) but exact math and verified in
unit tests.

### 7. Other candidates / future branches

- **Cut Cross Entropy (Apple, 25.1.1)**: Triton CCE requires sm80+; V21 T4 probe
  failed with shared memory 98304 > 65536. README/docs offer
  `impl="torch_compile"` for pre-Ampere; or fork/retile CCE's Triton kernel to
  fit 64 KB SMEM. If CCE runs on T4 it could be the biggest CE win (fused CE
  avoids materializing chunk logits and legacy fp32 weight-grad temp); benchmark
  after Liger chunk tuning.
  https://github.com/apple/ml-cross-entropy
- **Liger `.item()` sync**: remove/replace the `target_mask.sum().item()` when
  reduction is sum/all-valid, either upstream patch or vendored FLCE wrapper.
- **DDP bucket sizing / overlap**: benchmark `--bucket-cap-mb` (50 MB default) to
  see whether gradient bucket boundaries interact with the large lm_head/small
  layer params; expected low single digits at most.
- **Muon NS**: already batched fp16 bmm + foreach updates; not a primary wall-time
  target, confirmed by profiler if it appears in top kernels.
- **Compile after DDP / fullgraph**: current `torch.compile(raw)` intentional
  graph break at fused CE; check profiler/`torch._dynamo.explain` if extra graph
  breaks appear. Do not spend time on `allow_fp16_accumulation` (see above).

## Implemented in repo (defaults preserve existing training)

- `model.py`: env/config opt-in flags (`TICKER_FUSED_QKV`, `TICKER_FUSED_GATE_UP`,
  `TICKER_CACHE_CE_CAST`, `TICKER_LIGER_CHUNK_MEM_CONST`, `TICKER_LIGER_ACCUM_DTYPE`),
  `configure_speed(cfg)`, cached CE weight cast, fused projections.
- `kaggle_trainer.py`: calls `model.configure_speed(CFG)`, resets the CE cast
  cache per optimizer step, supports `compile_mode` + `compile_options`.
- `benchmarks/speed_bench.py`: standalone synthetic-token benchmark replicating the exact
  training step (Muon + DDP + autocast fp16 + GradScaler + no_sync), flags for
  all levers, peak memory, per-step quantiles, top-kernel profiler table,
  `--verify` numeric equivalence gate (loss/grad/one optimizer step).
- `kaggle_speed_bench/kaggle_speed_bench.ipynb` + `kernel-metadata.json`
  (`hasansalaou/ticker-speed-bench`): self-contained kernel embedding the four
  needed modules; Phase 1 verifies numerics + probes SDPA backends; Phase 2 runs
  the 12-config speed matrix via torchrun (baseline, fused projections, cached CE
  cast, Liger chunk 128 fp32/fp16, reduce-overhead CUDA graphs, forced
  max-autotune, bs16x5, bs20x4, stacked bs20/bs16, stacked+reduce-overhead).
- `scripts/make_speed_bench_notebook.py` regenerates that notebook.
- `tests/test_speed_opts.py` + notebook sync tests: **75 passed** locally.
- All flags default off, so the running V20 continuation kernel (cloning GitHub
  master 74f7392) is unaffected by these local uncommitted changes.

## Next actions

1. **Do not launch the speed kernel while V20 is running** (one 2xT4 worker).
   V20 continuation pretrain is RUNNING (started ~13:44, cache build ~30 min,
   then 14,115 steps; 12 h Kaggle limit means checkpoint/resume from the latest
   checkpoint likely needed near the end).
2. When the T4 quota is free, push + launch `hasansalaou/ticker-speed-bench`:
   ```powershell
   kaggle kernels push -p kaggle_speed_bench
   ```
   Read `VERIFY_RESULT` (reject any lever with `grad_rel_l2` above fp16 noise)
   and `SPEED_BENCH_RESULT` / `SPEED_SUMMARY_JSON`; use the profiler table to see
   actual CE/attention/GEMM/optimizer shares.
3. Pick the winning stack, rerun `benchmarks/speed_bench.py` with combined flags until
   `median_step_time < 3.5 s` at `tokens_per_step = 163840` (or decide the best
   safe batch/accum trade-off). Then wire chosen config keys into the training
   stage config / notebook (currently defaults untouched).
4. Only after V20 produces `Ticker_V20_pretrain_best.pt`: run V22 SFT
   (`hasansalaou/ticker-v22-sft`, `sft_mix_v6`) with the validated speed stack,
   benchmark vs V21, then proceed to RL if the weak-domain gate still misses.
5. Optional attention branch: build `ssiu/flash-attention-turing` (or
   `FlashAttention-Turing-V2`) in a separate isolated kernel, validate gradcheck
   and benchmark against SDPA on the exact T4 shape; avoid replacing bundled
   Triton 3.6 with the Triton-Turing fork until isolated.

## Sources

- Baseline: `benchmarks/v21/kaggle_v26.log`
- Liger Kernel FLCE source v0.8.7:
  https://github.com/linkedin/Liger-Kernel/blob/v0.8.7/src/liger_kernel/ops/fused_linear_cross_entropy.py
- Liger PR #1316 (sm80 guard for addmm out_dtype):
  https://github.com/linkedin/Liger-Kernel/pull/1316
- FlashAttention Turing: https://github.com/ssiu/flash-attention-turing
- FlashAttention-Turing-V2: https://github.com/TimmyHeart/FlashAttention-Turing-V2
- Triton-Turing: https://github.com/Chennesxu/triton-turing
- Cut Cross Entropy: https://github.com/apple/ml-cross-entropy
- PyTorch v2.11 Inductor `is_big_gpu`:
  https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/utils.py
- PyTorch CUDA notes (FP16 accumulation flag):
  https://docs.pytorch.org/docs/main/notes/cuda.html
- NVIDIA Turing Tuning Guide:
  https://docs.nvidia.com/cuda/archive/12.8.1/turing-tuning-guide/index.html
- GPU-unlock (GeForce FP32-accumulate cap vs professional full rate):
  https://github.com/Zagitta/gpu-unlock
