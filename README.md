# Ticker

Fresh-start repository for Ticker. The implementation is being rebuilt from
scratch; the retained baseline is the existing dashboard and Python server code,
along with local secrets in `.env` (never committed).

## Current repository layout

```text
dashboard/  Next.js 16 / React 19 dashboard and same-origin API proxy routes
serving/    Python stdlib HTTP API, Kaggle live-log sync, terminal chat, watchdog
.env        Local secrets (git-ignored)
```

All previous training, model, data, benchmark, notebook, script, test, and docs
code was removed for the fresh start. The new from-scratch pipeline lives under
`src/ticker/`, `scripts/`, `configs/`, and `tests/`.

## From-scratch model pipeline

- `src/ticker/model/` — 151,026,432-parameter tied-embedding decoder
  (20 layers, d_model=768, 12 query / 4 KV heads, head_dim=64, SwiGLU FFN=2048,
  RoPE, RMSNorm, context 4096) with PyTorch SDPA attention.
- `src/ticker/tokenizer/` — byte-level BPE (32,768 vocab) with the eight chat
  special tokens and assistant-only SFT masking template.
- `src/ticker/data/` — source registry/streaming adapters, cleaning and
  English filters, SQLite exact + MinHash dedup, uint16 packed token streams,
  and SFT conversation preparation.
- `src/ticker/train/` — DDP/FP16 GradScaler pretraining loop with exact token
  accounting and resumable checkpoints, plus SFT training.
- `src/ticker/inference/` — deterministic/stochastic generation and chat CLI.
- `configs/` — `model.yaml`, `data.yaml` (exact 1.2B mixture), `pretrain.yaml`,
  `sft.yaml`.
- `scripts/` — Kaggle bundle/launch helpers plus tokenizer, corpus, and SFT
  data builders. Generated `data/`, `runs/`, `tokenizer_sample/`, and `audit/`
  artifacts stay git-ignored.

Additional modules: `src/ticker/evaluation/` (held-out perplexity, smoke
diagnostics, generation probes, optional lm-evaluation-harness adapter),
`src/ticker/rl/` (preference schema and token log-probability interface — no RL
run claimed), `scripts/evaluate_base.py`, `scripts/t4_smoke.py`,
`scripts/package_release.py`, and `scripts/verify_release.py`. See `docs/` for
architecture, data card, training plan, RL readiness, and model card.

Run local tests with:

```bash
python -m pytest -q
```

Kaggle stages are built from tracked source into a self-contained notebook.
The unified batch pipeline runs tokenizer training (if missing), exact corpus
build, T4 preflight smoke/DDP/resume checks, and pretraining in one session:

```bash
python scripts/launch_kaggle.py --name ticker-v0-pretrain \
  --title "Ticker V0 pretrain" --cmd python scripts/run_pipeline.py
```

Kaggle sessions are capped at ~12 hours, while the 1.2B-token run on T4 x2
takes multiple sessions. The pipeline discovers complete tokenizer/corpus
artifacts and the newest resumable `latest.pt` checkpoint under
`/kaggle/input`, restores partial corpus state, and passes the remaining
wall-clock budget to the training loop, which stops cleanly at a step boundary
and saves checkpoints. Attach the previous run's output as a Kaggle dataset to
continue automatically in the next session.

Individual stages remain launchable:

```bash
python scripts/launch_kaggle.py --name ticker-v0-tokenizer \
  --title "Ticker v0 tokenizer" --cmd python scripts/run_tokenizer_stage.py
```

## Dashboard

Next.js App Router dashboard for training metrics, benchmark results, run
history, and live status.

Production dashboard: <https://ticker-dashboard-app.vercel.app>. The Python
metrics endpoint is served through
<https://ticker.tail0f60e7.ts.net>; see `AGENTS.md` for the server/systemd
deployment procedure.

```bash
cd dashboard
npm install
npm run dev        # http://localhost:3000
npm run typecheck
npm run lint
npm run build
```

The browser calls same-origin routes under `dashboard/src/app/api/`:

- `/api/metrics` — live training metrics from the Python API.
- `/api/history` — archived runs and run details.
- `/api/benchmarks` — benchmark summary/results/questions.
- `/api/benchmarks/compare` — version comparison payload.

The Next.js server proxies the upstream Python service so the upstream URL and
auth token are not exposed to the browser. Live metrics use
`METRICS_API_URL` (default `http://127.0.0.1:8000/metrics`) and optional
`METRICS_API_TOKEN` / `API_AUTH_TOKEN`. History and benchmark routes fall back
to static JSON files in `dashboard/public/` when upstream is unavailable.

Kaggle training emits one-line `LIVE_RUN`, `LIVE_STATUS`, `LIVE_META`,
`LIVE_METRIC`, and `LIVE_DONE` JSON records. Run
`python serving/live_sync.py` locally to tail
`hasansalaou/ticker-v0-pretrain` (override with `KAGGLE_KERNEL`) and maintain
`metrics.json` for the dashboard. The sync loads `KAGGLE_API_TOKEN` from the
root `.env` when needed.

See `dashboard/README.md` for dashboard details and `dashboard/AGENTS.md` for
the Next.js 16 framework notes.

## Serving

Python stdlib server code retained under `serving/`:

- `serving/serve_api.py` — HTTP API for `/metrics`, `/history`, `/benchmarks`,
  `/benchmarks/compare`, `/health`, and loopback-only `/generate`.
- `serving/live_sync.py` — bridges live Kaggle logs into `metrics.json` and the
  dashboard history archive.
- `serving/serve_local.py` — terminal chat client.
- `serving/watchdog.py` — health/restart watchdog for the API and live sync.

Default API port is `8000`, bound to `127.0.0.1`. The retained imports are
backed by the root `core/` compatibility package, which adapts the serving
contracts to the fresh `src/ticker` tokenizer, inference, and telemetry code.
Metrics-only serving does not require a checkpoint or torch; `/generate`
loads the model lazily only when a checkpoint exists.

## Environment

- Root `.env` (local only): `KAGGLE_API_TOKEN`, `HF_TOKEN`.
- `dashboard/.env.local` (local only): `METRICS_API_URL`.
- `dashboard/production` holds Vercel CLI state and is git-ignored.

Never commit `.env` files, `dashboard/production`, or other secrets.

## Git workflow

Work on `master`, keep changes small and coherent, and commit/push after each
completed step.

```bash
git status
git add <files>
git commit -m "..."
git push origin master
```
