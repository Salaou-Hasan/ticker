# Ticker-v0 Architecture

Fresh random initialization; no legacy weights, tokenizer, or caches are used.

## Language model

- Type: dense causal decoder-only Transformer with tied input/output embeddings.
- Parameters: **151,026,432** (verified by `parameter_breakdown` in
  `src/ticker/model/transformer.py`).
- Dimensions: `vocab_size=32768`, `d_model=768`, `n_layers=20`,
  `n_heads=12`, `n_kv_heads=4`, `head_dim=64`, `ffn_hidden=2048`,
  `max_seq_len=4096`.
- Components: pre-RMSNorm blocks, RoPE (base 10000), grouped-query attention
  with three query heads per KV head, bias-free SwiGLU FFN, tied embedding /
  LM head, no dropout, no MoE, no QK-norm, no biases.
- Residual output projections are scaled by `1/sqrt(2*n_layers)` at init.
- Loss: FP32 cross-entropy over all non-ignored next-token targets
  (`ignore_index=-100`); padding and prompt tokens never contribute.

Parameter breakdown:

| Component | Parameters |
|---|---:|
| Attention (20 layers) | 47,185,920 |
| SwiGLU FFN (20 layers) | 94,371,840 |
| RMSNorm | 30,720 |
| Tied embeddings | 25,165,824 |
| **Total** | **151,026,432** |

## Hardware and precision

Target hardware is Kaggle **Tesla T4 x2** (Turing, compute capability 7.5,
16 GB each). Training uses FP16 autocast with `GradScaler`, AdamW, DDP, and
PyTorch SDPA's memory-efficient kernel. FlashAttention-2 is not supported on
Turing and is explicitly disabled by the pretraining setup; preflight profiling
records the actual SDPA backend flags and memory use.

## Generation

`src/ticker/inference/generate.py` implements greedy and temperature/top-k/top-p
sampling with explicit EOS/end-turn stopping, deterministic seeding, and an
explicit context-limit policy. Raw overlong prompts raise unless the caller opts
into truncation; conversational chat uses `fit_chat_messages`, which drops
oldest non-system turns at message boundaries and returns an explicit
context-limit response if the minimal prompt cannot fit.
