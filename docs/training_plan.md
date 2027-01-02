# Ticker-v0 Training Plan and Reproducibility

## Stages

1. **Environment / hardware**: `scripts/audit_environment.py`; target Kaggle
   Tesla T4 x2 (Turing sm75, 16 GB each, no BF16, no FlashAttention-2).
2. **Data research and licenses**: pinned sources in `configs/data.yaml`;
   licenses and revisions recorded in `docs/data_card.md`.
3. **Corpus construction**: `scripts/build_corpus.py` streams sources, filters,
   globally deduplicates, splits, tokenizes, and writes exact-quota uint16
   streams plus `corpus_manifest.json`, `license_manifest.json`, and
   `audit/data_quality_report.json`.
4. **Tokenizer**: `scripts/run_tokenizer_stage.py` builds a domain-balanced
   English sample and trains a 32,768-token byte-level BPE tokenizer with eight
   special tokens; freezes `tokenizer.json`, config, and SHA-256.
5. **Model**: 151,026,432-parameter architecture in `src/ticker/model/` with
   unit tests for shapes, parameter count, tied embeddings, causal masking, RoPE,
   GQA equivalence, FP32 loss, and finite forward/backward.
6. **T4 preflight**: `scripts/t4_smoke.py` profiles SDPA backends at seq=4096,
   measures full-model FP16 memory/throughput, runs an overfit test, validates
   two-rank DDP gradients against a single-process reference, and runs a
   two-rank exact-token pretraining smoke with checkpoint resume.
7. **Official pretraining**: `python -m ticker.train.pretrain` with
   `configs/pretrain.yaml`:
   - 2 GPUs, micro-batch 1 per GPU, gradient accumulation 8 ->
     65,536 tokens per optimizer step.
   - FP16 autocast + `GradScaler`, AdamW (lr 3e-4, betas 0.9/0.95, eps 1e-8,
     weight decay 0.1, grad clip 1.0), cosine decay to 10% with 2% token warmup.
   - One-pass shuffled deterministic block order; each stream produces exactly
     its category quota of non-padding targets. Final step masks labels beyond
     the remaining token budget; overflow-skipped steps do not count applied
     tokens and retry the same batch order.
   - Full resumable checkpoints (model, optimizer, scaler, RNG states for all
     ranks, sampler state, token counts, config and corpus/tokenizer hashes)
     saved atomically and verified on load. Milestone weight checkpoints every
     200M tokens; latest/final full checkpoint.
   - Held-out validation loss per category at 50M-token intervals.
   - Kaggle session limits: `--max-wall-minutes` stops gracefully at a step
     boundary, saves `latest.pt`, and a resumed kernel reloads it.
8. **Base evaluation**: `scripts/evaluate_base.py` reports held-out
   loss/perplexity per domain, tiny transparent diagnostics, deterministic
   generation probes, and optional `lm-evaluation-harness` tasks with
   contamination caveats.
9. **SFT**: `scripts/build_sft_data.py` builds English, provenance-tracked,
   template-masked conversations; `src/ticker/train/sft.py` trains from the
   immutable base checkpoint with assistant-only next-token loss on response
   tokens and `<|end_turn|>`.
10. **RL readiness, packaging**: preference-pair schema, token-level logprob
    interface, and DPO plan in `docs/rl_readiness.md`; `scripts/package_release.py`
    and `scripts/verify_release.py` assemble and verify a release directory.

## Kaggle launch commands

Unified batch pipeline (recommended): one kernel runs tokenizer (if missing),
corpus build, T4 smoke/DDP/resume preflight, and pretraining with the remaining
session wall budget. Re-launch with the previous output attached as a Kaggle
dataset to skip completed stages and resume from `latest.pt`:

```bash
python scripts/launch_kaggle.py --name ticker-v0-pretrain \
  --title "Ticker V0 pretrain" --cmd python scripts/run_pipeline.py
```

Individual stages remain available:

```bash
python scripts/launch_kaggle.py --name ticker-v0-tokenizer \
  --title "Ticker v0 tokenizer" --cmd python scripts/run_tokenizer_stage.py

python scripts/launch_kaggle.py --name ticker-v0-corpus \
  --title "Ticker v0 corpus" --cmd python scripts/kaggle_run_corpus.py

python scripts/launch_kaggle.py --name ticker-v0-t4-smoke \
  --title "Ticker v0 T4 smoke" --cmd python scripts/t4_smoke.py --mode all

python scripts/launch_kaggle.py --name ticker-v0-pretrain \
  --title "Ticker v0 pretrain" --cmd python scripts/kaggle_run_pretrain.py
```

## Guardrails

- Never commit checkpoints, large token streams, or secrets.
- Official training refuses to start unless the corpus manifest is complete,
  all category quotas are met, and total train targets equal 1.2B exactly.
- Tokenizer, corpus, and checkpoint hashes are checked on resume and inference.
- No RL run is claimed; RL interfaces are prepared only.
