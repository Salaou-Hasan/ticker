# Ticker — From-Scratch Conversational AI (Kaggle T4×2 + Next.js Dashboard)

Two-stage GPT (~114M params with SwiGLU `2048`, QK-Norm, padded vocab `50304`,
`BLOCK_SIZE=1024`; fused/chunked linear cross-entropy, fp16 residual stream,
dropout 0) trained from scratch on Kaggle free GPUs (`Tesla T4 x2`).

The repository is organized by concern. Kaggle notebooks are generated from the
canonical source modules and assembled into a flat `/kaggle/working` runtime, so
internal training imports remain flat (`import config`, `from model import GPT`)
even though the local source tree is folderized.

## Repository layout

```text
core/       Model, tokenizer, conversations, config, telemetry, checkpoints, evaluation
data/       Token caches, data plans, SFT/pretrain data prep, verified SFT generators
training/   Kaggle/torchrun trainer and Kaggle stage/checkpoint/cache orchestration
serving/    Local API, terminal chat, live Kaggle-log sync, watchdog
benchmarks/ Canonical benchmark, scoring/sandbox, benchmark data, speed benchmark
scripts/    Notebook generators, benchmark runners, data builders, launch helpers
kaggle/     Kaggle kernel bundles: v20_pretrain_cont/, v22_sft/, speed_bench/, init_dataset/
checkpoints/ Local checkpoint storage (large .pt files are git-ignored)
configs/    Generated/local configuration snapshots
dashboard/  Next.js 16 dashboard
docs/       Architecture, plans, failure analysis, speed research
tests/      Pytest suite
tools/bin/  Optional local binaries such as cloudflared
```

Key files:

- `core/config.py` — central hyperparameters and stage config builders.
- `core/model.py` — GPT architecture, optimizer grouping, generation, opt-in speed flags.
- `core/tokenizer.py` — GPT-2 BPE + four conversational special tokens.
- `core/conversations.py` — canonical prompt template and loss masks.
- `data/data_cache.py` — sharded `uint16` memmap caches and samplers.
- `data/data_prep.py` — FineWeb continuation and SFT cache construction.
- `data/targeted_sft.py` — deterministic verified SFT generators.
- `training/kaggle_trainer.py` — DDP training loop.
- `training/kaggle_launch.py` — Kaggle config tuning, checkpoint/cache discovery, launch/push helpers.
- `serving/serve_api.py` — metrics/history/benchmark API and loopback-only generation.
- `serving/serve_local.py` — terminal chat.
- `serving/live_sync.py` — Kaggle log bridge to `metrics.json` and dashboard history.
- `scripts/make_kaggle_notebook.py` — generates `kaggle/v22_sft/kaggle_train.ipynb`.
- `scripts/prepare_v22_launch.py` — stages the V20 checkpoint and prepares/uploads/pushes V22.
- `AGENTS.md` — durable architecture, workflow, cleanup, and refactor guide.

## Train on Kaggle

1. Generate the V22 notebook after changing embedded source:

   ```powershell
   python scripts/make_kaggle_notebook.py
   ```

2. Push `kaggle/v22_sft/` with the Kaggle CLI, or upload the generated notebook manually.
3. Settings → Accelerator → GPU T4×2. Enable Internet.
4. Attach a dataset containing the required init checkpoint. V22 SFT starts from
   `Ticker_V20_pretrain_best.pt`.
5. Run all cells. Checkpoints are versioned as `Ticker_V22_latest/best/final.pt`;
   V20/V21 files are not overwritten.

For the V20 continuation kernel, use `kaggle/v20_pretrain_cont/`.

### V22 launch helper

After downloading `Ticker_V20_pretrain_best.pt`:

```powershell
python scripts/prepare_v22_launch.py --ckpt path\to\Ticker_V20_pretrain_best.pt
python scripts/prepare_v22_launch.py --ckpt path\to\Ticker_V20_pretrain_best.pt --upload --push
```

The helper stages the checkpoint under `tools/v22_ckpt/`, updates
`kaggle/v22_sft/kernel-metadata.json`, and can upload/push the kernel.

## Local chat and API

Checkpoints are searched in the current directory, `checkpoints/`, `models/`,
and their `checkpoints/models/` equivalents.

```powershell
python serving/serve_local.py checkpoints/Ticker_V21_best.pt
```

Run the metrics API:

```powershell
python serving/serve_api.py
```

Run the Kaggle live-log bridge:

```powershell
$env:KAGGLE_KERNEL = "hasansalaou/ticker-v22-sft"
python serving/live_sync.py
```

## Dashboard

```powershell
cd dashboard
npm install
npm run dev
```

Open `http://localhost:3000`. The browser uses same-origin `/api/*` routes;
the upstream Python URL is server-side only.

For a public tunnel from this PC:

```powershell
tools\bin\cloudflared.exe tunnel --url http://127.0.0.1:8000 --no-autoupdate
```

## Tests and benchmark

```powershell
python -X utf8 -m pytest -q
python -X utf8 scripts/verify_targeted_sft.py --limit 200
python -X utf8 scripts/dry_run_sft_cache.py
```

Run the 100-question benchmark:

```powershell
python scripts/run_benchmark.py --ckpt checkpoints/Ticker_V22_best.pt
```

## Server deployment

The server clone lives at `/home/ticker/ticker`. Systemd user units run:

- `serving/serve_api.py` as `ticker-api.service`
- `serving/live_sync.py` as `ticker-live-sync.service`
- `serving/watchdog.py` as `ticker-watchdog.service`

After this folder reorganization is deployed, update the server unit
`ExecStart` paths to the new `serving/` location and run
`systemctl --user daemon-reload`. `scripts/deploy_server.sh` preserves runtime
benchmark/history files and restarts the services after a new commit.

## Limits

A ~114M model trained from scratch is still small. For production-grade
quality, use a larger pretrained base or substantially more pretraining and
verifiable RL after SFT.
