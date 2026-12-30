# Ticker V22 SFT Plan — Generalization-First `sft_mix_v7`

**Status:** implementation/config ready locally; do not launch until V20 continuation pretrain produces `Ticker_V20_pretrain_best.pt`.

**Base checkpoint:** `Ticker_V20_pretrain_best.pt`

**Kernel:** `hasansalaou/ticker-v22-sft` (`kaggle/v22_sft/kaggle_train.ipynb`)

**Training budget:** 3,600 steps × 131,072 tokens/step = **471,859,200 tokens** (1.5× V21), fixed `BLOCK_SIZE=1024`, T4 ×2, Muon, lr `1e-4 → 1e-5`, warmup 150, assistant-only loss, prose replay every 10 microbatches.

## Why v7 exists

V21 showed that dense, verifier-checked supervision can move a domain sharply:

- coding mean score: **20.0% → 72.5%**
- science: **17.0% → 50.0%**
- uncertainty: **25.0% → 55.0%**
- instruction following: **19.2% → 45.8%**
- general knowledge: **40.0% → 65.0%**

But the same run exposed the limits of category quotas and shallow template data:

- summarization stayed at **10% full accuracy / 73.3% mean**;
- reading comprehension fell from **60% to 30% accuracy**;
- math/logic remained at **30% accuracy**;
- instruction following remained only **20% full accuracy**.

The pattern is: **the model learns the skills and output contracts that are densely and objectively verified, but it does not automatically generalize from narrow templates.** V22 therefore changes the data design, not only the category percentages.

## `sft_mix_v7` changes

### 1. Whole-family validation split

Every generated example now carries a coarse `family` label in metadata. `data_prep.prepare_sft_cache` selects whole generator families for validation with `SFT_FAMILY_HOLDOUT_FRACTION=0.05` and a deterministic floor for categories with at least four families.

This prevents the old split from putting different variable instances of the same template in train and val. Validation now includes unseen template/family examples, giving a better signal for generalization.

Cache metadata records:

- `family_holdout[category].families`
- `family_holdout[category].family_count`
- `family_holdout[category].heldout_examples`
- per-source `family_count` and `heldout_families`

### 2. New compositional cross-skill category

A new `compositional` category (6% of targeted mix) combines skills instead of training them in isolation:

- math answer + exact-output/prefix constraints;
- logic answer + sentence/format constraints;
- code + fenced-block-only constraint;
- summary + sentence/word/key-fact constraints.

All compositional examples are verified by the underlying skill verifier plus the constraint checker.

### 3. Stronger summarization supervision

Summaries now carry explicit `key_facts`; the verifier requires those facts to appear in the summary. The generator has six passage families instead of three and retains sentence/word/compression/anti-copy checks.

This targets the V21 failure mode where summaries passed length/copy heuristics but did not demonstrate reliable abstractive compression.

### 4. Richer reading comprehension

RC adds:

- multi-hop event questions;
- two-entity distractor passages;
- paraphrased price questions;
- derived duration/inference questions;
- existing extraction and “not stated” controls.

The verifier supports required evidence strings and derived answers that are not written verbatim in the passage.

### 5. Better instruction composition

Instruction data adds multi-constraint examples:

- required start + required phrase + one sentence;
- exact sentence count + required phrase + forbidden word;
- lowercase + no punctuation + required phrase;
- exact sentence count + total word cap.

### 6. More unique examples, controlled catalog repetition

Unique generation caps are increased for the weak/high-value categories. The repeat cap is **6**, down from V21's **8**. An initial v7 dry run with cap 4 under-filled the targeted token budget because several verified generators have finite unique pools; the final cap-6 dry run produced a **74.3% targeted / 25.7% broad-chat** cache, close to V21's actual 73.6% / 26.4% split, while keeping the cache large enough that the 3,600-step run is about **1.9 epochs** over chat train tokens.

| Category | v6 share/cap | v7 share/cap |
|---|---:|---:|
| compositional | — | 6% / 40k |
| instruction following | 14% / 80k | 12% / 100k |
| reading comprehension | 10% / 24k | 10% / 40k |
| summarization | 8% / 24k | 8% / 40k |
| mathematics | 8% / 50k | 10% / 60k |
| logical reasoning | 8% / 40k | 9% / 50k |
| coding | 10% / 50k | 7% / 60k |
| science | 6% / 40k | 5% / 50k |
| uncertainty | 5% / 20k | 4% / 30k |
| general knowledge | 4% / 30k | 3% / 40k |
| multi-turn memory | 4% / 16k | 3% / 24k |

Targeted total remains **77%**, broad chat **23%**. The lower nominal shares for coding/science/GK/memory reflect that V21 already moved those domains; absolute V22 token budgets are still larger because the total SFT budget is 1.5×.

### 7. Dashboard preparation status

The V22 notebook emits:

- `LIVE_STATUS preparing` with `"stage": "sft"` before cache build;
- `LIVE_STATUS data_ready` after the SFT cache is ready;
- trainer `LIVE_RUN` / metrics once training starts.

## Pre-launch validation

Run locally while V20 pretrain continues:

```powershell
python -X utf8 scripts/verify_targeted_sft.py --limit 200
python -X utf8 -m pytest tests/test_sft_v5.py tests/test_v20_config.py -q
python -X utf8 scripts/make_kaggle_notebook.py
```

For a full cache dry run:

```powershell
python -X utf8 scripts/dry_run_sft_cache.py
```

Inspect the final `SFT source shares` and `family_holdout` metadata. If a category lands far below its intended token share because its unique generator pool is too small, expand that generator family before raising the repeat cap beyond 6.

### Latest local dry run (`seed=1337`, cap 6)

The real cache builder completed in ~298 s:

- **232,997,571 total tokens** = 226,514,560 train + 6,483,011 validation.
- **37** benchmark-overlap examples filtered, **31,235** duplicates removed, **20,604** over-long conversations dropped.
- Actual token shares:

| Source | Share |
|---|---:|
| UltraChat | 19.34% |
| Instruction following | 11.49% |
| Reading comprehension | 10.52% |
| Mathematics | 10.07% |
| Logical reasoning | 9.36% |
| Summarization | 8.28% |
| Coding | 6.75% |
| Compositional | 5.47% |
| Uncertainty | 3.91% |
| Science | 3.87% |
| Alpaca | 2.68% |
| General knowledge | 2.54% |
| OASST1 | 2.18% |
| Multi-turn memory | 2.02% |
| Dolly | 1.22% |
| Curated | 0.30% |

Whole families were held out in every targeted category; validation is ~2.8% of cache tokens and contains both family-OOD and ordinary prompt-key validation examples. Science, GK, and memory remain below nominal share because their deterministic unique pools are finite; the correct future fix is more fact banks/templates, not a higher repeat cap.

## Launch sequence after V20

1. Let V20 continuation pretrain finish or recover from the 12h cutoff.
   - If truncated, recover `Ticker_V20_pretrain_latest.pt`, resume V20, and wait for `Ticker_V20_pretrain_best.pt`.
2. Download `Ticker_V20_pretrain_best.pt` from the V20 Kaggle output.
3. Stage and configure the V22 kernel:

   ```powershell
   python -X utf8 scripts/prepare_v22_launch.py --ckpt path\to\Ticker_V20_pretrain_best.pt
   ```

4. Upload the checkpoint dataset and push the kernel when ready:

   ```powershell
   python -X utf8 scripts/prepare_v22_launch.py `
     --ckpt path\to\Ticker_V20_pretrain_best.pt `
     --upload --push
   ```

   The default dataset is `hasansalaou/ticker-v20-pretrain`; the script updates `kaggle/v22_sft/kernel-metadata.json` to attach it.
5. Point live sync at V22:

   ```bash
   ssh ticker
   sed -i 's#KAGGLE_KERNEL=.*#KAGGLE_KERNEL=hasansalaou/ticker-v22-sft#' \
     ~/.config/systemd/user/ticker-live-sync.service
   systemctl --user daemon-reload
   systemctl --user restart ticker-live-sync.service
   ```

6. Monitor dashboard/metrics. Checkpoints save every 500 steps; if the Kaggle session is interrupted, attach `Ticker_V22_latest.pt` and resume.

## Evaluation and gate

Run the same 100-item benchmark with the canonical system prompt, temperature 0.1, and max 512 new tokens. Compare against V21 per domain.

Primary gate:

- summarization, instruction following, reading comprehension, math, and logic should move toward **≥50% full-credit accuracy**;
- coding, conversation, science, uncertainty, and GK should not materially regress;
- inspect truncation rate, copy fraction, constraint pass rate, code tests, hallucination flags, and over-refusal controls.

Also inspect family-held-out validation and, if possible, a newly generated unseen-template probe set. The fixed 100-item benchmark alone is too small to prove broad generalization.

If V22 SFT still misses the gate on objectively verifiable domains, the next step is rejection sampling / GRPO with verifiable rewards for code, math, logic, and constraints. Do not start RL before the V22 SFT checkpoint is benchmarked.

## Safety / compatibility

- `BLOCK_SIZE` remains 1024.
- Checkpoint format and model architecture are unchanged.
- V20/V21 files and Kaggle kernels are not overwritten.
- Speed experiments remain default-off and are not part of the v7 data changes.
- Do not push unrelated local speed changes while the V20 continuation kernel is running from GitHub master.
