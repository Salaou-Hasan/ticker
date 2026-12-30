# AGENTS.md — Ticker Engineering Guide

This file is the durable operating guide for humans and coding agents working in
this repository. Keep it current: whenever architecture, commands, data formats,
deployment, checkpoint policy, or active workflow changes, update the relevant
section and the **Living change log** at the bottom in the same change.

## 1. Project overview

Ticker is a from-scratch ~114M-parameter conversational GPT trained on Kaggle
T4×2 GPUs. The stack is intentionally dependency-light for training:

- PyTorch model/training code; no NumPy in the training/cache path.
- GPT architecture: 12 layers, 12 heads, 4 KV heads, dim 768, SwiGLU hidden 2048.
- Fixed `BLOCK_SIZE = 1024`; do not change context length without a new architecture/cache version.
- Padded vocabulary size 50304; tokenizer version `1.1.0`.
- Custom conversational template with four special tokens and **no native system role**.
- Kaggle notebooks are generated from canonical Python modules; do not maintain a second hand-edited notebook.
- Next.js dashboard in `dashboard/`; Python metrics API and live Kaggle log bridge in the repo root.

Current model lineage:

- V19: prior pretrain/SFT lineage; important checkpoints must remain available.
- V20: continuation pretrain from `Ticker_V19_best_pretrain.pt` on fresh FineWeb-Edu prose; output prefix `Ticker_V20_pretrain_*`.
- V21: prior targeted SFT (`sft_mix_v5`) from `Ticker_V20_pretrain_best.pt`; benchmark mean 54.17%.
- V22: next SFT (`sft_mix_v7`) from `Ticker_V20_pretrain_best.pt`; configured but not launched until V20 pretrain produces its best checkpoint.

## 2. Non-negotiable invariants

1. **Checkpoint safety**
   - Never overwrite or delete `Ticker_V20_best.pt`, `Ticker_V21_best.pt`, `Ticker_V20_pretrain_best.pt`, `best_pretrain.pt`, `best.pt`, or other unique `.pt` files without explicit user approval.
   - Hash-verify duplicate checkpoint copies before deleting them.
   - V22 writes only `Ticker_V22_latest.pt`, `Ticker_V22_best.pt`, and `Ticker_V22_final.pt`.

2. **Architecture/cache compatibility**
   - Keep `BLOCK_SIZE = 1024` unless the user explicitly approves a context-length change.
   - Preserve checkpoint state-dict keys and default training math.
   - Speed optimizations must be opt-in via environment/config flags and default to the proven path.

3. **Prompt format**
   - The canonical system prompt is `conversations.SYSTEM_PROMPT`.
   - It is prepended to the first user turn via `apply_system_prompt`; there is no system role.
   - Training data, `core/chat_inference.py`, `serving/serve_api.py`, `serving/serve_local.py`, and `scripts/run_benchmark.py` must use the same helper.

4. **Benchmark hygiene**
   - SFT data must be decontaminated against `benchmarks/benchmark.jsonl` using exact and 5-gram checks.
   - Never train on benchmark questions/answers.
   - Split SFT validation by prompt key and, for targeted generators, by whole generator family.

5. **Verification**
   - Targeted SFT examples must pass their category verifier before cache inclusion.
   - Code examples execute in the restricted sandbox; math/logic answers are solver-checked; summaries pass length/copy/key-fact checks.

6. **Git/deploy safety**
   - Do not commit, push, deploy, or start/stop Kaggle kernels unless the user explicitly asks.
   - The running V20 continuation kernel clones GitHub `master`; do not assume local uncommitted changes are present there.
   - The server live-sync service must point at the currently active Kaggle kernel only when that run is intended to drive the dashboard.

## 3. Repository map

The local tree is folderized, but Python imports remain flat (`import config`,
`from model import GPT`). Root `conftest.py` and `script_utils.ensure_repo_on_path()`
add the source folders to `sys.path`; the Kaggle notebook generator maps these
files back to flat `/kaggle/working/*.py` modules.

### `core/` — model, prompts, telemetry, checkpointing

- `core/config.py` — single source of truth for model shape, token budgets, recipe shares, paths, optimizer/LR schedules, and stage config builders.
- `core/model.py` — GPT, GQA, SwiGLU, RoPE, QK-Norm, CE backends, KV-cache generation, and opt-in speed flags.
- `core/muon.py` — Muon optimizer implementation.
- `core/tokenizer.py` — GPT-2 BPE wrapper plus conversational special tokens.
- `core/conversations.py` — canonical prompt template, system-prompt placement, encoding, and loss masks.
- `core/checkpoint_store.py` — checkpoint save/load helpers.
- `core/evaluation.py`, `core/eval_runner.py` — validation loss and sample generation.
- `core/chat_inference.py` — checkpoint loading and `ChatSession` prompt/streaming logic.
- `core/telemetry.py` — shared run payload and atomic JSON writes.
- `core/history_store.py` — completed-run archive.
- `core/script_utils.py` — torch-free shared script helpers: repo paths, JSONL/JSON IO, hashing, stable seeds, percentiles, and batching. Not embedded in Kaggle notebooks.

### `data/` — caches and SFT generation

- `data/data_cache.py` — sharded `uint16` memmap cache, samplers, and cache metadata/fingerprints.
- `data/data_plan.py` — training batch planning and microbatch loss accumulation.
- `data/data_prep.py` — FineWeb continuation cache and SFT cache construction, decontamination, splitting, source accounting, and family holdout.
- `data/targeted_sft.py` — deterministic verified SFT generators, constraint checker, solvers, contamination checks, and family metadata.

### `training/` — Kaggle/torchrun training

- `training/kaggle_trainer.py` — DDP training loop, evaluation, checkpointing, telemetry, compile, and resume behavior.
- `training/kaggle_launch.py` — Kaggle stage config tuning, checkpoint/cache discovery, dataset metadata, kernel push, and `torchrun` launch.

### `serving/` — API, chat, live sync, watchdog

- `serving/serve_api.py` — local metrics/history/benchmark API and loopback-only generation endpoint.
- `serving/serve_local.py` — terminal chat.
- `serving/live_sync.py` — Kaggle log stream bridge to local `metrics.json` and `dashboard/public/history.json`.
- `serving/watchdog.py` — server health/restart watchdog.

### Benchmarks and scripts

- `benchmarks/benchmark.jsonl` — canonical 100-question benchmark; do not modify casually.
- `benchmarks/scoring.py`, `benchmarks/code_sandbox.py` — scoring and safe code execution.
- `benchmarks/dataset_checks.py` — torch-free validation for the canonical benchmark dataset and result rows.
- `benchmarks/speed_bench.py` — isolated T4 speed benchmark implementation.
- `benchmarks/evaluation_summary.json`, `benchmarks/results.jsonl` — latest canonical benchmark artifacts.
- `benchmarks/v21/` — V21 benchmark and prompt-placement A/B artifacts.
- `scripts/run_benchmark.py` — local benchmark runner.
- `scripts/run_post_sft_eval.py` — post-SFT diagnostics/ablations.
- `scripts/verify_targeted_sft.py` — independent targeted-data verifier.
- `scripts/build_targeted_sft.py` — writes generated JSONL category files.
- `scripts/dry_run_sft_cache.py` — full local SFT cache dry run with compact stats.
- `scripts/make_kaggle_notebook.py` — generates `kaggle/v22_sft/kaggle_train.ipynb`.
- `scripts/make_speed_bench_notebook.py` — generates `kaggle/speed_bench/kaggle_speed_bench.ipynb`.
- `scripts/prepare_v22_launch.py` — stages V20 checkpoint and configures/uploads/pushes V22 kernel.

### Kaggle bundles

- `kaggle/v20_pretrain_cont/` — active V20 continuation pretrain notebook/metadata.
- `kaggle/v22_sft/` — generated V22 SFT notebook/metadata; this directory is gitignored for generated notebook state but is the canonical push directory.
- `kaggle/speed_bench/` — generated speed benchmark notebook; tests assert it matches its generator.
- `kaggle/init_dataset/` — tiny tracked dataset metadata; large checkpoint files are intentionally not tracked.

### Local artifacts

- `checkpoints/` — local `.pt` files; large weights are git-ignored.
- `configs/generated/` — local generated stage JSON snapshots.
- `tools/bin/` — optional local binaries such as `cloudflared.exe`; ignored.

### Dashboard

- `dashboard/` — Next.js 16 / React 19 / TypeScript dashboard.
- `dashboard/src/app/api/` — server-side proxy routes.
- `dashboard/src/lib/` — shared types, charts, formatting, and API helpers.
- `dashboard/AGENTS.md` — generated Next.js-specific agent rules. Before dashboard code changes, run `npm install` and read the relevant installed Next.js docs under `dashboard/node_modules/next/dist/docs/`.

## 4. Common commands

### Python tests

```powershell
python -X utf8 -m pytest -q
```

Run targeted SFT verification:

```powershell
python -X utf8 scripts/verify_targeted_sft.py --limit 200
```

Run a full SFT cache dry run without training:

```powershell
python -X utf8 scripts/dry_run_sft_cache.py
```

Regenerate notebooks after changing embedded modules or generators:

```powershell
python -X utf8 scripts/make_kaggle_notebook.py
python -X utf8 scripts/make_speed_bench_notebook.py
python -X utf8 -m pytest tests/test_notebook_sync.py -q
```

### Dashboard

```powershell
cd dashboard
npm install
npm run typecheck
npm run build
npm run dev
```

### Kaggle status

```powershell
kaggle kernels status hasansalaou/ticker-v20-continuation-pretrain
kaggle kernels status hasansalaou/ticker-v22-sft
```

### Server live-sync kernel switch

```bash
ssh ticker
sed -i 's#KAGGLE_KERNEL=.*#KAGGLE_KERNEL=hasansalaou/ticker-v22-sft#' \
  ~/.config/systemd/user/ticker-live-sync.service
systemctl --user daemon-reload
systemctl --user restart ticker-live-sync.service
```

## 5. Data and training workflow

### Pretrain continuation

- Base: `Ticker_V19_best_pretrain.pt`.
- Target: 1,850,000,000 FineWeb-Edu prose tokens; 14,115 steps at 131,072 tokens/step.
- Cache: `pretrain_cont_train` / `pretrain_cont_val`.
- Checkpoints every 500 steps; evaluation every 250 steps.
- Kaggle 12h limit may truncate; resume from `Ticker_V20_pretrain_latest.pt`.

### V22 SFT

- Base: `Ticker_V20_pretrain_best.pt`.
- Recipe: `sft_mix_v7`.
- Budget: 3,600 steps × 131,072 = 471,859,200 tokens.
- Loss: assistant-only; prose replay every 10 microbatches.
- Outputs: `Ticker_V22_latest.pt`, `Ticker_V22_best.pt`, `Ticker_V22_final.pt`.
- Full design and dry-run stats: `docs/v22_sft_plan.md`.

### Evaluation

- Use the same 100-item benchmark, canonical prompt, temperature 0.1, and max 512 new tokens for version comparisons.
- Compare per-domain accuracy/mean score, truncation, latency, generated-token count, constraint pass rate, code tests, copy fraction, hallucination flags, and over-refusal.
- The 100-item benchmark is directional; use held-out generator families and expanded probes for generalization claims.

## 6. Code organization and refactoring rules

Prefer incremental, behavior-preserving refactors:

1. **Do not change execution order, RNG seed order, tensor shapes, default dtypes, checkpoint keys, or cache fingerprints unless explicitly intended and tested.**
2. Extract repeated logic into a named helper when it appears three or more times or has a clear domain boundary.
3. Keep I/O, verification, generation, and training concerns separate.
4. Put reusable constants in `config.py` or a focused module; avoid new hard-coded paths inside functions when an existing config/env pattern exists.
5. Preserve CLI compatibility and existing environment variables.
6. Add or update tests before/with refactors. The test suite must stay green.
7. Generated notebooks are build artifacts: change `scripts/make_*_notebook.py` and embedded source modules, then regenerate; do not hand-edit `.ipynb` JSON.
8. Avoid adding NumPy to training/data-cache code.
9. Keep functions small enough to test without Kaggle or a GPU; isolate torch/GPU work behind lazy imports where existing code does so.
10. Do not delete ignored runtime artifacts unless they are regenerable or duplicate hash-verified files.

### Refactor backlog

Completed in the 2026-12-30 cleanup/refactor pass:

- Added `script_utils.py` and adopted its JSONL/seed/hash/percentile helpers in `run_benchmark.py`, `run_post_sft_eval.py`, and `preprocess.py`.
- Added `benchmarks/dataset_checks.py` and wired `scripts/build_benchmark_dataset.py` to it; tests pin the canonical 100-question dataset and result rows.
- Removed the duplicate checkpoint resolver from `serve_api.py`; it now uses `chat_inference.resolve_checkpoint`.
- Extracted `conversations.render_turn` and reused it in conversation encoding and evaluation prompt building.
- De-duplicated `live_sync` state snapshots and repeated config validation-cache path dictionaries.
- Moved Kaggle kernel push argv into `kaggle_launch.push_kernel` and reused it from the V22 launch script.
- Fixed a latent `run_benchmark.generate_one` undefined `prompt_text` bug and added a fake-session regression test.

Still open; do these one coherent family at a time:

- `targeted_sft.py`: group generators/verifiers by domain only if a package split becomes necessary; first extract the repeated iterator scaffold without changing RNG call order.
- `data_prep.py`: extract source loaders and cache-source accounting after V22 launch; add fake-dataset tests first.
- `run_benchmark.py` / `run_post_sft_eval.py`: extract summary/report/CSV/SSH-upload code into `benchmarks/report.py` and `benchmarks/remote.py` after characterization tests.
- Notebook generators: extract the duplicated cell-DSL/builder into `scripts/notebook_builder.py`; notebook equality tests make this low-risk but it was not bundled with the cleanup.
- Dashboard: centralize the four proxy routes, client fetch fallback, status/format helpers, service-worker hook, and shared header; run `npm install && npm run typecheck && npm run build` before and after. Avoid changing the Next.js app without reading its bundled docs.

## 7. Cleanup policy

Safe to delete/regenerate:

- `__pycache__/`, `.pytest_cache/`, dashboard `.next/`, dashboard `node_modules/`, TypeScript build info.
- `_tools/` temporary analysis scripts and dry-run caches; retained local binaries live under ignored `tools/bin/` (for example `tools/bin/cloudflared.exe`).
- Root generated logs, screenshots, and local `metrics.json` snapshots.
- `eval_artifacts/` outputs after confirming any needed reports are copied to `benchmarks/` or `docs/`; checkpoint copies must be hash-verified against canonical root checkpoints first.
- Duplicate Kaggle staging checkpoint files when the canonical checkpoint remains in the repo root or another documented location.

Do not delete without explicit approval:

- Any unique `.pt` checkpoint.
- `benchmarks/benchmark.jsonl`, scoring/sandbox code, `benchmarks/v21/`, or canonical summary/results.
- `docs/`, tests, source modules, notebook generators, and Kaggle kernel metadata.
- `.env`, `dashboard/.env.local`, Vercel state, or deployment secrets.
- `kaggle_pretrain_cont/` while V20 is running.

## 8. Living change log

- 2026-12-30: Added `sft_mix_v7` generalization-first SFT recipe: compositional cross-skill examples, whole-family validation holdout, summary key-fact verification, richer RC/instruction templates, repeat cap 6, V22 launch/dry-run scripts, and `docs/v22_sft_plan.md`. Full local cache dry run: 232,997,571 tokens; 226,514,560 train / 6,483,011 val; 79 tests passing.
- 2026-12-30: Deep-cleaned regenerable artifacts: removed duplicate checkpoint copies from `eval_artifacts/` and `kaggle_init_dataset/` after SHA-256 verification, removed `eval_artifacts/`, stale `kaggle_push/`, Python caches, dashboard dependencies/build output, temporary logs/screenshots, and `_tools/` scratch files while retaining `_tools/cloudflared.exe`, unique `models/best_pretrain.pt`, all root checkpoints, source, docs, tests, and benchmark data.
- 2026-12-30: Created this root `AGENTS.md` as the maintained architecture, workflow, cleanup, and refactor guide.
- 2026-12-30: Performed the first behavior-preserving reuse pass: added `script_utils.py` and `benchmarks/dataset_checks.py`, removed duplicate checkpoint/path/turn/snapshot/push logic, fixed the benchmark runner's undefined `prompt_text`, added regression tests, removed unreferenced dashboard SVG assets and the byte-identical `benchmarks_v21.json` duplicate, and rewrote `dashboard/README.md`. Final Python suite: 92 passed; generated notebooks were regenerated and remain test-pinned.
- 2026-12-30: Reorganized the repository into `core/`, `data/`, `training/`, `serving/`, `kaggle/`, `checkpoints/`, `configs/generated/`, and `tools/bin/`. Internal flat imports were preserved through root `conftest.py` and `script_utils.ensure_repo_on_path()`; the Kaggle notebook generator now maps organized source paths back to flat `/kaggle/working` modules. Updated notebook output paths, launch helpers, service template, README, dashboard README, and AGENTS map. Final Python suite after regeneration: 92 passed.
