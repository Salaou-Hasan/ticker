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
- V22: completed SFT (`sft_mix_v7`) from `Ticker_V20_pretrain_best.pt`; benchmark mean 42.78% (31/21/48 correct/partial/incorrect), regression gate missed due to the coding-verifier builtins bug, family-holdout removal of skill-critical families, and targeted mix shift. Keep `Ticker_V22_best.pt`/`final.pt`; do not initialize V23 from current V22.
- V22b: corrected SFT rerun (`sft_mix_v8`) from the same `Ticker_V20_pretrain_best.pt`; new `Ticker_V22b_*` prefix, skill-protected summary-only family holdout, restored verified-skill budgets, and the verifier fix. Completed 3,600 steps and benchmarked at mean **0.5335** / accuracy **39%** (`39/22/39`), recovering nearly all of V22→V21 (V21 `0.5417` / 40%). Coding recovered to 6/10 correct, mean `0.700`; math/logic remain weak. Artifacts and benchmark are under `checkpoints/kaggle_v22b_output/` and `benchmarks/v22b/`. V22b is the only acceptable V23 SFT base candidate; do not use V22.
- V23: planned conditional verifiable-reward GRPO RL stage; V22b benchmark is complete and V23 remains paused pending an explicit choice between a small SFT edge-case repair and GRPO launch (see `docs/v23_rl_plan.md`).

## 2. Non-negotiable invariants

1. **Checkpoint safety**
   - Never overwrite or delete `Ticker_V20_best.pt`, `Ticker_V21_best.pt`, `Ticker_V20_pretrain_best.pt`, `best_pretrain.pt`, `best.pt`, or other unique `.pt` files without explicit user approval.
   - Hash-verify duplicate checkpoint copies before deleting them.
   - V22 writes only `Ticker_V22_latest.pt`, `Ticker_V22_best.pt`, and `Ticker_V22_final.pt`.
   - V22b writes only `Ticker_V22b_latest.pt`, `Ticker_V22b_best.pt`, and `Ticker_V22b_final.pt`; never overwrite V22/V21/V20 artifacts.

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
   - Split SFT validation by prompt key and, only where generator families are redundant variants, by whole generator family; distinct-skill and rare/catalog families stay in training.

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
- `data/targeted_verify.py` — shared SFT/RL verifiers and partial coding-test scoring; the CLI wrapper lives in `scripts/verify_targeted_sft.py`.
- `data/rl_prompts.py` — decontaminated, family-split verifier prompt bank for V23 GRPO.

### `training/` — Kaggle/torchrun training

- `training/kaggle_trainer.py` — DDP training loop, evaluation, checkpointing, telemetry, compile, and resume behavior.
- `training/kaggle_launch.py` — Kaggle stage config tuning, checkpoint/cache discovery, dataset metadata, kernel push, and `torchrun` launch.
- `training/rl_rewards.py` — V23 repetition metrics, graded reward shaping, and group-relative advantages.
- `training/grpo_losses.py` — masked PPO clipping, KL approximation, and log-probability helpers for the future GRPO trainer.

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
- `benchmarks/v22/` — completed V22 benchmark artifacts and failure rows.
- `scripts/run_benchmark.py` — local benchmark runner.
- `scripts/run_post_sft_eval.py` — post-SFT diagnostics/ablations.
- `scripts/verify_targeted_sft.py` — independent targeted-data verifier.
- `scripts/build_targeted_sft.py` — writes generated JSONL category files.
- `scripts/dry_run_sft_cache.py` — full local SFT cache dry run with compact stats.
- `scripts/dry_run_rl_rewards.py` — CPU-only V23 prompt-bank/verifier/reward dry run.
- `scripts/make_kaggle_notebook.py` — generates the active SFT notebook at `kaggle/v22b_sft/kaggle_train.ipynb`.
- `scripts/make_speed_bench_notebook.py` — generates `kaggle/speed_bench/kaggle_speed_bench.ipynb`.
- `scripts/prepare_v22_launch.py` — stages V20 checkpoint and configures/uploads/pushes the historical V22 kernel.
- `scripts/prepare_v22b_launch.py` — stages V20 checkpoint and configures/uploads/pushes the corrected V22b kernel.

### Kaggle bundles

- `kaggle/v20_pretrain_cont/` — active V20 continuation pretrain notebook/metadata.
- `kaggle/v22_sft/` — completed historical V22 SFT notebook/metadata; retained for reproducibility.
- `kaggle/v22b_sft/` — generated corrected V22b SFT notebook/metadata; canonical push directory for the fixed rerun.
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
kaggle kernels status hasansalaou/ticker-v22b-sft
```

### Server live-sync kernel switch

Only switch the live dashboard after the corresponding Kaggle kernel has been
explicitly launched. Current active kernel (V23 GRPO pilot):

```bash
ssh ticker
sed -i 's#KAGGLE_KERNEL=.*#KAGGLE_KERNEL=hasansalaou/ticker-v23-grpo-rl#' \
  ~/.config/systemd/user/ticker-live-sync.service
systemctl --user daemon-reload
systemctl --user restart ticker-live-sync.service
```

The production Vercel project points at the server's durable Tailscale Funnel
endpoint `https://ticker.tail0f60e7.ts.net/metrics` (funnel proxies
`http://127.0.0.1:8000`), not a temporary `trycloudflare.com` tunnel. If
`ssh ticker` fails with hostname resolution errors and `tailscale status` says
`NoState`, start `C:\Program Files\Tailscale\tailscale-ipn.exe` on the Windows
host; the system tray process is what brings the backend up.

## 5. Data and training workflow

### Pretrain continuation

- Base: `Ticker_V19_best_pretrain.pt`.
- Target: 1,850,000,000 FineWeb-Edu prose tokens; 14,115 steps at 131,072 tokens/step.
- Cache: `pretrain_cont_train` / `pretrain_cont_val`.
- Checkpoints every 500 steps; evaluation every 250 steps.
- Kaggle 12h limit may truncate; resume from `Ticker_V20_pretrain_latest.pt`.

### V22 SFT (completed; do not use for V23 init)

- Base: `Ticker_V20_pretrain_best.pt`.
- Recipe: `sft_mix_v7`.
- Budget: 3,600 steps × 131,072 = 471,859,200 tokens.
- Loss: assistant-only; prose replay every 10 microbatches.
- Outputs: `Ticker_V22_latest.pt`, `Ticker_V22_best.pt`, `Ticker_V22_final.pt`.
- Result: finished; best step 3,000 (`val 0.68375`); canonical benchmark mean **0.4278** vs V21 **0.5417**, coding **0/10**.
- Diagnosis and required remediation: `docs/v22_sft_plan.md` ("V22 outcome and diagnosis"). Do not launch V23 RL from current V22.
- Local verifier fix applied (`data/targeted_sft.py` uses the `builtins` module; regression tests in `tests/test_sft_v5.py`; notebook regenerated).

### V22b corrected SFT rerun (completed; benchmark pending)

- Base: `Ticker_V20_pretrain_best.pt`; the existing Kaggle dataset `hasansalaou/ticker-v20-pretrain` already contains the matching 611,185,269-byte checkpoint.
- Recipe: `sft_mix_v8`; repeat cap restored to 8; targeted share remains 77% plus 23% broad chat.
- Holdout policy: `v5-skill-protected-summary-only` — coding/instruction/math/logic/RC/memory/uncertainty/compositional/GK/science families stay in train; only redundant summary passage variants contribute whole-family validation.
- Budget/output schedule: 3,600 steps × 131,072 = 471,859,200 tokens; outputs are `Ticker_V22b_latest.pt`, `Ticker_V22b_best.pt`, `Ticker_V22b_final.pt`.
- Kaggle version 1 completed; final cache: 236,565,861 train / 3,082,078 val tokens; coding had 27,434 unique examples / 37 families / 24.65M tokens with no coding family held out.
- Final/best chat validation loss was `0.7385193109512329` at step 3,600; prose validation loss was `3.3876543045043945`. Validation loss is not directly comparable to V22 because the holdout policy changed.
- Downloaded artifacts: `checkpoints/kaggle_v22b_output/Ticker_V22b_best.pt` (611,184,141 bytes), `Ticker_V22b_final.pt` (611,898,458 bytes), `Ticker_V22b_latest.pt` (1,223,190,687 bytes, full resume state), plus `metrics.json`, configs, cache metadata, and `ticker-v22b-sft.log`.
- Live sync points at `hasansalaou/ticker-v22b-sft`; `ticker-live-sync.service` is active.
- Benchmark result: **0.5335 mean / 39% accuracy** (`39/22/39`), vs V21 `0.5417` / 40% and V22 `0.4278` / 31%; coding **6/10 correct, mean 0.700** vs V21 `0.725`. Artifacts: `benchmarks/v22b/`.
- Remaining gate gaps: math `2/10` mean `0.20`, logic `3/10` mean `0.30`, coding edge cases (string normalization, tuple/record handling, tie-breaking), and a 2/4 focused function probe. Decide SFT edge-case repair vs V23 GRPO before changing RL code.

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

- 2027-01-01: Moved RL dashboard details off the SFT live view into an independent `/rl` route with its own header, polling hook, and error state; removed the top-nav `metrics`/`steps` shortcuts while keeping their sections and routes. Restored durable production metrics: started the Windows Tailscale tray process (`tailscale-ipn.exe`) to recover `ssh ticker`, switched the server `ticker-live-sync.service` to `KAGGLE_KERNEL=hasansalaou/ticker-v23-grpo-rl`, and pointed Vercel `METRICS_API_URL` at the server's Tailscale Funnel endpoint `https://ticker.tail0f60e7.ts.net/metrics` (removed the temporary `METRICS_API_TOKEN` and killed local `_tools/rl_bridge` live-sync/API/cloudflared processes). Production `/api/metrics` now serves V23 RL history directly from the server; added `latest.total_steps` fallback to the RL header.
- 2027-01-01: Launched the first V23 GRPO pilot kernel (`hasansalaou/ticker-v23-grpo-rl`) and added a dedicated dashboard RL section. The first kernel version reached step 50 with held-out verifier pass rate `0.60` / mean reward `0.548`, then crashed in checkpoint saving because `save_checkpoint` concatenated a `Path` with `.tmp`; fixed path handling/parent creation, added a per-group KL guard (`0.5`) and pilot LR override (`1e-5`) after observed KL spikes, added scored `rl_samples` payloads, regenerated/pushed RL notebook version 2, and confirmed it was `RUNNING`. Dashboard changes add `dashboard/src/components/RLDashboard.tsx` with reward/verifier/pass/penalty/KL/truncation/group KPIs, time-series charts, scored rollout sample cards, and an RL step table; `npm run typecheck` and `npm run build` pass. Python suite remains **109 passed**. The remote live-sync kernel switch could not be completed because `ssh ticker` temporarily failed hostname resolution after the server restart; the switch command is documented above.
- 2027-01-01: Started V23 GRPO preparation after the V22b benchmark decision. Added opt-in `RL_*` config defaults (V23 label, V22b init/reference, G=4, 4 prompts/step, LR `2e-5→2e-6`, KL `0.04`, clip `0.2`, reward penalty cap `0.40`), `data/targeted_verify.py` shared verifiers with partial coding-test scoring, `data/rl_prompts.py` decontaminated family-split prompt bank, `training/rl_rewards.py` graded repetition/reward/advantage helpers, `training/grpo_losses.py` masked PPO/KL helpers, `scripts/dry_run_rl_rewards.py`, and `tests/test_rl_core.py`. Refactored `scripts/verify_targeted_sft.py` into a thin CLI over `targeted_verify`; CPU reward dry run: 200 prompts, 177 train/23 eval, 100% reference verification, mean shaped reference reward `0.995`. Regenerated V22b/speed notebooks after config additions; full suite **109 passed**. No GRPO trainer/Kaggle RL launch yet.
- 2027-01-01: Downloaded completed V22b artifacts and ran the canonical 100-item benchmark into `benchmarks/v22b/`: **39/22/39 correct/partial/incorrect, accuracy 39%, mean 0.5335**, vs V21 `0.5417` / 40% and V22 `0.4278` / 31%. Coding recovered to **6/10 correct, mean 0.700** (V21 `0.725`, V22 `0.200`); instruction improved to mean `0.600`, science `0.560`, RC `0.500`, summary `0.750`; GK `0.550`, uncertainty `0.500`, conversation `0.675`; math remained `0.200` and logic `0.300`. Remaining coding failures are genuine edge-case errors (string/punctuation normalization, tuple records, tie-breaking), not the V22 verifier bug. Updated `docs/v22_sft_plan.md` and `docs/v23_rl_plan.md`; V23 implementation preparation was selected after the benchmark, with no Kaggle RL launch. Benchmark artifacts are tracked under `benchmarks/v22b/`; downloaded checkpoints remain local only.
- 2026-12-31: Prepared and, after explicit approval, launched the corrected V22b SFT rerun (`sft_mix_v8`, outputs `Ticker_V22b_*`): restored coding/science/GK/instruction/uncertainty/memory shares and the repeat cap to 8, reduced RC/summary/compositional crowd-out, added `scripts/prepare_v22b_launch.py` and `kaggle/v22b_sft/`, staged the V20 init checkpoint, and confirmed the remote `hasansalaou/ticker-v20-pretrain` dataset already has the matching checkpoint. Replaced V22's accumulating family holdout with `v5-skill-protected-summary-only`: distinct skill/fact categories use prompt-key validation, curated coding catalog families are explicitly protected, and only redundant summary passage variants may be whole-family held out. Regenerated the V22b and speed-bench notebooks; **102 tests passed**; targeted verification was **2,200/2,200**; a full `sft_mix_v8` cache dry run built **237,975,767 tokens** (233,993,846 train / 3,981,921 val) with coding restored to 27,434 unique examples / 37 families / 24.59M tokens. The final summary-only holdout changes split assignment only and is unit-tested. After explicit user approval, the kernel was pushed as `hasansalaou/ticker-v22b-sft` version 1 and reported `RUNNING` at 2026-12-31 20:11 UTC. The V22b work was committed and pushed to `master` as `d5d8cdd`; after a separate explicit request, server live sync was switched to the V22b kernel and restarted successfully.
- 2026-12-31: Benchmarked V22 SFT (`0.4278` mean vs V21 `0.5417`; coding `0/10`) and diagnosed the regression: the V22 `_run_code_tests` safe-builtins check used `hasattr(__builtins__, k)` (false when `__builtins__` is a dict in an imported module), silently rejecting 11/20 catalog coding functions and builtin-dependent generic families; family holdout also removed benchmark-aligned skill families and coding/science/GK token shares fell. Fixed the verifier to use the `builtins` module, added regression tests (20/20 catalog acceptance, unsafe import/open rejection), regenerated the V22 notebook, documented the diagnosis/remediation in `docs/v22_sft_plan.md`, paused `docs/v23_rl_plan.md`, and verified the full Python suite: **100 passed**. Fixed SFT cache rebuild/rerun is not launched; do not initialize V23 from current V22.
- 2026-12-31: Added pre-planning design doc `docs/v23_rl_plan.md` for a conditional verifiable-reward GRPO RL stage, including explicit graded repetition/truncation penalties and a V22 benchmark gate. RL is not launched and no training code changed.
- 2026-12-30: Added `sft_mix_v7` generalization-first SFT recipe: compositional cross-skill examples, whole-family validation holdout, summary key-fact verification, richer RC/instruction templates, repeat cap 6, V22 launch/dry-run scripts, and `docs/v22_sft_plan.md`. Full local cache dry run: 232,997,571 tokens; 226,514,560 train / 6,483,011 val; 79 tests passing.
- 2026-12-30: Deep-cleaned regenerable artifacts: removed duplicate checkpoint copies from `eval_artifacts/` and `kaggle_init_dataset/` after SHA-256 verification, removed `eval_artifacts/`, stale `kaggle_push/`, Python caches, dashboard dependencies/build output, temporary logs/screenshots, and `_tools/` scratch files while retaining `_tools/cloudflared.exe`, unique `models/best_pretrain.pt`, all root checkpoints, source, docs, tests, and benchmark data.
- 2026-12-30: Created this root `AGENTS.md` as the maintained architecture, workflow, cleanup, and refactor guide.
- 2026-12-30: Performed the first behavior-preserving reuse pass: added `script_utils.py` and `benchmarks/dataset_checks.py`, removed duplicate checkpoint/path/turn/snapshot/push logic, fixed the benchmark runner's undefined `prompt_text`, added regression tests, removed unreferenced dashboard SVG assets and the byte-identical `benchmarks_v21.json` duplicate, and rewrote `dashboard/README.md`. Final Python suite: 92 passed; generated notebooks were regenerated and remain test-pinned.
- 2026-12-30: Reorganized the repository into `core/`, `data/`, `training/`, `serving/`, `kaggle/`, `checkpoints/`, `configs/generated/`, and `tools/bin/`. Internal flat imports were preserved through root `conftest.py` and `script_utils.ensure_repo_on_path()`; the Kaggle notebook generator now maps organized source paths back to flat `/kaggle/working` modules. Updated notebook output paths, launch helpers, service template, README, dashboard README, and AGENTS map. Final Python suite after regeneration: 92 passed.
