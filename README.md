# Ticker â€” From-Scratch Conversational AI (Kaggle T4 x2 + Next.js Dashboard)

Two-stage GPT (~114M params with SwiGLU `2048`, QK-Norm, padded vocab `50304`, `BLOCK_SIZE=1024`; fused/chunked linear cross-entropy, fp16 residual stream, dropout=0)
trained from random weights on Kaggle free GPUs (`Tesla T4 x2`).
Live training metrics and eval samples are viewed in a Next.js dashboard.

## Architecture & Pipeline Upgrades
- `RMSNorm` with fp32 internal accumulation for fp16 inputs (stable under T4 `fp16` autocast)
- QK-Norm before RoPE, residual output projection scaling (`0.02 / sqrt(2 * n_layer)`)
- SwiGLU `hidden=2048` (`8/3 * 768`), GQA (`12Q / 4KV`), SDPA flash attention
- Padded vocabulary `50304` (multiple of 64 for Tensor Core alignment)
- Document-aware block-diagonal causal masking + RoPE position reset at `<|end_conversation|>`
- Parameter-group weight decay (`0.0` on 1D norms/biases, `0.1` on 2D+ weights)
- Optional gradient checkpointing (`GRAD_CHECKPOINT`)
- KV-cache decoding with `repetition_penalty`, `min_p`, `top_k`, `top_p`, and streaming (`generate_stream`)
- Two-stage training on sharded `uint16` memmap caches:
  1. **Stage 1 (`pretrain`)**: FineWeb-Edu sample prose (WikiText-103 fallback), `all_tokens` loss
  2. **Stage 2 (`sft`)**: OpenAssistant + Alpaca + UltraChat 200k multi-turn dialogues, `assistant_only` loss masking
- Epoch-based shuffled chunk sampling, async CPUâ†’GPU prefetching, deterministic/domain validation (`val_loss_chat`, `val_loss_prose`), live eval sample generation, and git/fingerprint stamping

## Files
- `model.py` - GPT architecture, optimizer param grouping, doc-aware masking, streaming generation
- `config.py` - central hyperparameters for Stage 1 (pretrain) & Stage 2 (SFT) on T4 x2
- `tokenizer.py` - `ConversationalTokenizer` (`gpt2` + 4 special tokens, version `1.1.0`)
- `conversations.py` - formatting, validation, and `all_tokens`/`assistant_only` loss masking
- `data_cache.py` - sharded `uint16` memmap cache, `EpochBatchSampler`, deterministic val batches
- `scripts/preprocess.py` - CLI to build train/val `uint16` caches from JSONL (`--mode conversations|text`)
- `evaluation.py` - fixed conversational eval prompts, deterministic val loss, `git_sha()`
- `kaggle_trainer.py` - DDP `torchrun` two-stage trainer for Kaggle GPU T4 x2
- `scripts/make_kaggle_notebook.py` - generates `kaggle_train.ipynb` and `kaggle_kernel/kaggle_train.ipynb`
- `live_sync.py` - streams Kaggle logs (both stages + eval samples) into `metrics.json` and archives completed stages
- `history_store.py` - persists completed runs to `dashboard/public/history.json`
- `serve_api.py` - local HTTP API for `/metrics` and localhost-only multi-turn SSE `/generate`
- `serve_local.py` - local CLI chat with multi-turn history (`/reset`) and token streaming
- `dashboard/` - Next.js live dashboard (dark theme, domain val loss, eval samples) and independent `/history` archive view
- `tests/` - pytest unit and integration tests

## Train on Kaggle (GPU T4 x2)

1. Upload `kaggle_train.ipynb` to Kaggle (or push `kaggle_kernel/` via the Kaggle CLI).
2. Settings â†’ Accelerator â†’ GPU T4 x2. Enable Internet. Optionally add a Kaggle Secret named `HF_TOKEN`.
3. Optional: attach a pre-tokenized Kaggle Dataset and set `PREBUILT_CACHE_DIR` to skip data prep on restarts.
4. Run all cells. Stage 1 saves `best_pretrain.pt` and resumes from `latest_pretrain.pt`; Stage 2 initializes from `best_pretrain.pt`, saves `best.pt`, and resumes from `latest.pt`.
5. Download `best.pt` and `metrics.json` from the Output tab.
6. Chat locally with streaming and multi-turn history:
   ```bash
   python serve_local.py Ticker_V21_best.pt
   ```
   Optional flags: `--temperature 0.2`, `--max-new-tokens 384`, `--cpu`, `--system "..."`, `--no-system`.
   Inside chat: `/reset`, `/system`, `/exit`.

### Resume after an interruption
Attach a private Kaggle Dataset containing `best_pretrain.pt` and list it in
`kernel-metadata.json` under `dataset_sources` (e.g.
`witherunin/ticker-pretrain-ckpt`). The notebook seeds it as both
`best_pretrain.pt` and `latest_pretrain.pt` in `/kaggle/working`, skips
stage 1a, and resumes stage 1b from `ckpt["step"] + 1`.

Local scripts read `HF_TOKEN` from `.env` (gitignored, never committed).

## Local & Live Dashboard

Run the dashboard locally:
```bash
python serve_api.py   # serves /metrics and /generate on :8000 (127.0.0.1)
cd dashboard && npm install && npm run dev
```
Open `http://localhost:3000`. The browser polls the same-origin `/api/metrics`
proxy, which forwards to `METRICS_API_URL` server-side (default
`http://127.0.0.1:8000/metrics`), so the upstream URL is never exposed in the UI
or browser bundle. The dashboard polls once per second using partial
`?since=<step>` updates and pauses while the browser tab is hidden.

The `/history` section has its own run selector, charts, metrics tables, and
eval samples. It reads the live archive through the same-origin `/api/history`
proxy (`serve_api.py` serves `/history` from `dashboard/public/history.json`),
so newly completed stages appear automatically without redeploying the
dashboard. `live_sync.py` archives each completed stage once and resumes from
`metrics.json` on restart, so replayed Kaggle log lines do not reset the live
chart back to step 1. Completed stages are added to `/history`, and the live
page stays open until you choose to open `/history` yourself.

While Kaggle trains:
```bash
python live_sync.py
python serve_api.py
```

### Public dashboard on a phone (Vercel + tunnel)

Deployed dashboard: https://ticker-dashboard-app.vercel.app

Keep this PC on and run:
```bash
python live_sync.py
CKPT=best.pt python serve_api.py
_tools/cloudflared.exe tunnel --url http://127.0.0.1:8000 --no-autoupdate
```
If the tunnel URL changes, update the server-side environment variable and redeploy:
```bash
cd dashboard
vercel env update METRICS_API_URL production --value https://<new-tunnel-host>/metrics --yes
vercel deploy --prod --yes
```
or run `METRICS_API_URL=https://<new-tunnel-host>/metrics ./deploy_dashboard.sh`.
The upstream URL is only used by the server-side `/api/metrics` proxy; it is not
baked into the client bundle and is never shown on the dashboard.
`/metrics` is public. `/generate` works only from localhost loopback and returns `403` through the tunnel.

## Server deploy (git-based)

On the server, `/home/ticker/ticker` is a clone of this repo. A user systemd timer
polls `origin/master` every 2 minutes and runs `scripts/deploy_server.sh`. On a new
commit it resets the worktree, keeps runtime data files (`dashboard/public/history.json`
and the `benchmarks/` result artifacts), restarts `ticker-api`, `ticker-live-sync` and
`ticker-watchdog`, and records the deployed commit in `~/.ticker-deployed`.

To enable the timer once on the server:
```bash
cp scripts/ticker-deploy.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ticker-deploy.timer
```

## Tests & Build
```bash
python -m pytest -v
cd dashboard && npm run typecheck && npm run build
```

## Limits
A ~114M model trained from scratch is still small. For a production-grade assistant, fine-tune a larger pretrained base model.

