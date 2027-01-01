# Ticker V22 SFT Plan — Generalization-First `sft_mix_v7`

**Status:** V22 completed and benchmarked on 2026-12-31; gate missed (`0.4278` mean vs V21 `0.5417`). The corrected **V22b / `sft_mix_v8`** rerun completed and was benchmarked on 2027-01-01: mean **`0.5335`**, accuracy **39%** (`39/22/39` correct/partial/incorrect), recovering nearly all of the V22→V21 regression (V21 mean `0.5417`, accuracy 40%). Coding recovered to **6 correct / 2 partial / 2 incorrect, mean `0.700`** vs V21 `0.725`. Math/logic remain weak. See "V22b benchmark result" below.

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

## V22 outcome and diagnosis (2026-12-31)

V22 SFT finished (`Ticker_V22_best.pt` step 3,000, val `0.683750331401825`; `Ticker_V22_final.pt` step 3,600) and was benchmarked on the canonical 100-item benchmark:

- V22 best: **31 correct / 21 partial / 48 incorrect**, mean **0.4278** (accuracy 31%).
- V21 best baseline: **40 correct / 24 partial / 36 incorrect**, mean **0.5417** (accuracy 40%).
- Coding regressed from **6/10 correct, mean 0.725** (V21) to **0/10 correct, mean 0.200** (V22). Other regressions: GK 0.65→0.40, math 0.30→0.20, conv 0.70→0.675, science 0.50→0.47, RC accuracy 3/10→3/10 (mean 0.50→0.35), uncertainty 0.55→0.45, summary mean 0.733→0.758 (correct 1→3), instruction mean 0.458→0.475. The V22 gate is missed.

### Confirmed causes

1. **Verifier builtins bug introduced after V21.** `_run_code_tests` built `safe_builtins` with `getattr(__builtins__, k) ... if hasattr(__builtins__, k)`. In an imported module `__builtins__` is a `dict`, so `hasattr` was false for every builtin and the sandbox had no builtins. V21 used the full `__builtins__`. Consequently V22 silently rejected:
   - 11 of 20 catalog functions: `is_prime`, `factorial`, `fibonacci`, `sum_digits`, `count_vowels`, `word_count`, `second_largest`, `unique_in_order`, `flatten_list`, `merge_sorted`, `average`;
   - every generic coding family whose solution or tests called `range`, `len`, `sum`, `sorted`, `set`, `int`, etc.

   V22 cache generated only 23 coding families (14 generic + 9 catalog) and 29,773 coding examples. After the local fix, 20/20 catalog functions pass and the first 5,000 generated examples already span 37 families.

2. **Family holdout removed rare skill-critical families.** Deterministic family selection held out 7/23 coding families, including benchmark-aligned catalog families `is_even`, `reverse_string`, `balanced_parentheses`, `word_frequencies`, plus `code_multiply`, `code_pad`, `code_subtract`. It also held out `logic_syllogism`, `logic_sequence`, `logic_day` (3 of 5 logic families), `math_addition`, `rc_distractor`, `sum_kind_3`, `comp_code_constraint`, `if_exact_sentences_starts_with`, and several GK/science/uncertainty/memory families. The policy maximized OOD validation but removed whole capabilities from training.

3. **Targeted token mix shifted away from verified skills.** Compared with V21: coding tokens 23.08M→15.73M (-31.9%; share 13.57%→6.75%), science 12.89M→9.01M (-30.1%), GK 6.38M→5.92M (-7.2%), memory 6.21M→4.71M (-24.1%), instruction share 14.99%→11.49%, while RC tokens grew +572.6% (3.64M→24.51M), summarization +166.0% (7.26M→19.30M), ultrachat +49.9% (30.05M→45.05M), and the new compositional category took 5.47% (12.74M). Validation loss is not directly comparable to V21 because V22 validation includes family-held-out examples evaluated once.

### Checkpoint probe evidence

Same-seed probes on held-out/rejected catalog skills: V21 best generated exact correct implementations for `factorial`, `average`, `word_count`, and `unique_in_order`; both V22 best and V22 final failed all four. V22 final also retained representative non-coding failures (GK leap year, arithmetic, RC, conversational probe), so this is not a best-vs-final checkpoint-selection issue.

### Local fix applied

- `data/targeted_sft.py`: `_run_code_tests` now reads safe builtins from the `builtins` module instead of `__builtins__`, preserving the restricted sandbox.
- `tests/test_sft_v5.py`: added regression coverage for imported-module builtins, blocked unsafe imports/`open`, and 20/20 catalog acceptance.
- Regenerated `kaggle/v22_sft/kaggle_train.ipynb`; Python suite: **100 passed**.

### Required remediation before a V22 rerun

1. Rebuild the SFT cache with the fixed verifier so all catalog skills and builtin-dependent generic coding families are available.
2. Change family-holdout selection so rare skill-critical families (especially all catalog coding skills, plus small single-family logic/GK/science/math/RC skills) stay in training; keep whole-family validation where redundant families exist and retain prompt-key validation for the rest.
3. Restore coding, science, GK, instruction, uncertainty, and memory token budgets to at least V21 levels and avoid extreme RC/summarization/compositional growth displacing verified-skill coverage.
4. Re-run SFT under a new checkpoint prefix (do not overwrite existing `Ticker_V22_*` artifacts) and re-benchmark against V21 before any V23 RL run.

Do not initialize V23 RL from current `Ticker_V22_best.pt`.

## V22b corrected rerun (`sft_mix_v8`, prepared 2026-12-31)

**Status:** configuration, notebook, launch helper, tests, and local checkpoint staging are complete. After explicit user approval, `kaggle kernels push -p kaggle/v22b_sft` succeeded as **kernel version 1** and `kaggle kernels status` reported `RUNNING` at 2026-12-31 20:11 UTC. The server live-sync kernel was switched to `hasansalaou/ticker-v22b-sft` after a separate explicit request; the service is active.

**Kernel / outputs:** `hasansalaou/ticker-v22b-sft`; `Ticker_V22b_latest.pt`, `Ticker_V22b_best.pt`, `Ticker_V22b_final.pt`. Existing V22/V21/V20 files remain untouched.

### Recipe changes

| Category | V22/v7 share | V22b/v8 share | Unique cap |
|---|---:|---:|---:|
| compositional | 6% | 3% | 40,000 |
| instruction following | 12% | 14% | 100,000 |
| reading comprehension | 10% | 4% | 40,000 |
| summarization | 8% | 6% | 40,000 |
| mathematics | 10% | 9% | 60,000 |
| logical reasoning | 9% | 9% | 50,000 |
| coding programming | 7% | 12% | 60,000 |
| scientific reasoning | 5% | 7% | 50,000 |
| uncertainty/hallucination | 4% | 5% | 30,000 |
| general knowledge | 3% | 4% | 40,000 |
| multi-turn memory | 3% | 4% | 24,000 |

Targeted sources still sum to 77% and broad chat remains 23%. The repeat ceiling is restored from 6 to the V21 value of 8 so finite science/GK/memory pools can reach their intended budgets. RC and summarization remain larger than their V21 token totals in absolute terms because the total cache is larger, but their nominal shares no longer crowd out verified skill domains.

### Family-holdout correction

The final V22b policy is `v5-skill-protected-summary-only`:

- **No whole-family holdout** for coding, instruction following, mathematics, logical reasoning, reading comprehension, multi-turn memory, uncertainty/hallucination, compositional examples, general knowledge, or science. In these categories each family is a distinct skill, constraint, concept, question type, fact, or scientific concept; prompt-key validation still applies.
- Curated `code_catalog_*` families are additionally protected explicitly.
- **Summarization** may hold out one passage/source variant because the five `sum_kind_*` families exercise the same summary skill.
- The generic spread/high-cardinality fallbacks remain in code for future categories but are not used by the current SFT category set.

This intentionally trades most family-OOD validation for skill/knowledge coverage after V22's holdout damage. The canonical benchmark, prompt-key validation, targeted probes, and later expanded held-out probes remain the generalization checks.

### Local validation and staging

- The V22b notebook is generated by `scripts/make_kaggle_notebook.py` into `kaggle/v22b_sft/kaggle_train.ipynb`; notebook-sync tests pass.
- `scripts/prepare_v22b_launch.py` stages the V20 init checkpoint under `tools/v22b_ckpt/` (ignored). The existing Kaggle dataset `hasansalaou/ticker-v20-pretrain` already contains `Ticker_V20_pretrain_best.pt` at the expected 611,185,269-byte size, so a dataset upload is not required unless the checkpoint changes.
- Final local checks: **102 Python tests passed**; `scripts/verify_targeted_sft.py --limit 200` verified **2,200/2,200** targeted examples with zero contamination.

### Full cache dry run

A full real-cache dry run of the `sft_mix_v8` recipe completed successfully in ~913 s. It used the same generators, decontamination, cleaning, tokenization, repeat factors, and cache writers as Kaggle; its holdout selection used the earlier `v2` policy, while the final `v5` policy removes all skill/fact-category family holdout except summary passage variants. The recipe-level result was:

- **237,975,767 total tokens** = 233,993,846 train + 3,981,921 validation.
- **36** benchmark-overlap examples filtered, **31,235** duplicates removed, **20,604** over-long conversations dropped.
- Actual source shares: UltraChat 18.93%, instruction 14.55%, coding 10.33%, logic 10.27%, math 9.29%, summary 6.21%, uncertainty 5.34%, science 5.13%, compositional 3.76%, RC 3.60%, GK 3.41%, memory 2.93%, Alpaca 2.62%, OASST1 2.14%, Dolly 1.19%, curated 0.29%.
- Coding produced **27,434 unique examples across 37 families** with repeat ×8 and 24.59M tokens, versus V22's 29,773 examples / 23 families / 15.73M tokens.

The final summary-only family policy moves the small formerly held skill/fact families back into repeated training and leaves prompt-key validation in place; it changes split assignment only, not generation, verification, or the recipe shares above.

Local staging command already run:

```powershell
python -X utf8 scripts/prepare_v22b_launch.py `
  --ckpt checkpoints/kaggle_v20_v7/Ticker_V20_pretrain_best.pt
```

### Explicit launch sequence

Do not run these until the user explicitly approves the Kaggle launch:

```powershell
# Optional only if the remote checkpoint dataset needs updating:
python -X utf8 scripts/prepare_v22b_launch.py `
  --ckpt checkpoints/kaggle_v20_v7/Ticker_V20_pretrain_best.pt `
  --upload

# Push/start the V22b kernel:
kaggle kernels push -p kaggle/v22b_sft
```

Live sync was switched to `hasansalaou/ticker-v22b-sft` after explicit request; the switch command remains in `AGENTS.md` if it must be repeated.

### V22b evaluation gate

Use the same canonical 100-item benchmark, system prompt, temperature 0.1, and 512-token cap. Required evidence before V23:

1. Coding recovers to at least V21-level correctness (V21: 6/10 correct, mean 0.725), with the fixed catalog/generic verifier producing training examples.
2. Science, GK, instruction, uncertainty, and memory do not regress from V21 due to token-budget restoration.
3. RC/summary improvements from v7 are retained without the V22 crowd-out.
4. Overall mean exceeds V22's 0.4278 and is competitive with or above V21's 0.5417.
5. Focused probes for `factorial`, `average`, `word_count`, and `unique_in_order` pass, plus arithmetic/leap-year/RC/chat sanity probes.

The benchmark was run with the downloaded checkpoint:

```powershell
python -X utf8 scripts/run_benchmark.py `
  --checkpoint checkpoints/kaggle_v22b_output/Ticker_V22b_best.pt `
  --out-dir benchmarks/v22b --skip-fallback-copy
```

### V22b benchmark result (2027-01-01)

Artifacts are in `benchmarks/v22b/` (`results.jsonl`, `evaluation_summary.json`, `evaluation_report.md`, `domain_scores.csv`, run log). Checkpoint SHA-256: `7b412777fa4ff98c10bfd3be81a9278429980a7dbf6e7e0065f5dfbddc99b661`. All 100 questions ran with zero infrastructure failures.

| Version | Correct / Partial / Incorrect | Accuracy | Mean score |
|---|---:|---:|---:|
| V21 | 40 / 24 / 36 | 0.40 | **0.5417** |
| V22 | 31 / 21 / 48 | 0.31 | 0.4278 |
| V22b | **39 / 22 / 39** | **0.39** | **0.5335** |

Domain mean scores:

| Domain | V21 | V22 | V22b | V22b C/P/I |
|---|---:|---:|---:|---:|
| General knowledge | 0.650 | 0.400 | 0.550 | 5 / 1 / 4 |
| Mathematics | 0.300 | 0.200 | 0.200 | 2 / 0 / 8 |
| Logical reasoning | 0.300 | 0.300 | 0.300 | 3 / 0 / 7 |
| Reading comprehension | 0.500 | 0.350 | 0.500 | 3 / 4 / 3 |
| Instruction following | 0.458 | 0.475 | **0.600** | 4 / 4 / 2 |
| Conversation | 0.700 | 0.675 | 0.675 | 4 / 1 / 5 |
| Coding | **0.725** | 0.200 | **0.700** | **6 / 2 / 2** |
| Science | 0.500 | 0.470 | **0.560** | 5 / 2 / 3 |
| Summarization | 0.733 | 0.758 | 0.750 | 2 / 8 / 0 |
| Uncertainty | 0.550 | 0.450 | 0.500 | 5 / 0 / 5 |

Coding recovered from V22's `0/10` correct / mean `0.20` to **6/10 correct / mean `0.70`**, essentially matching V21's 6/10 / `0.725`. The remaining coding failures are ordinary model errors rather than the verifier/data-drop bug:

- `cube`: emitted the wrong function name (`cubed_n_1`) and returned `n * 2`.
- `is_palindrome`: failed the phrase case because it did not remove spaces/punctuation.
- `word_frequencies`: used `split()` and failed punctuation/hyphen cases.
- `best_student`: treated tuple records as dictionaries and missed tie-breaking.

A separate four-function probe was mixed: `factorial` and `average` were correct; `word_count` and `unique_in_order` were wrong. Thus the focused-probe gate was not fully met even though the canonical coding domain recovered.

### Gate assessment and next decision

V22b fixes the V22 regression: overall mean rose from `0.4278` to `0.5335`, coding recovered, instruction/science improved, and RC/summary retained their V21-or-better behavior. It is **competitive with but slightly below V21** (`-0.0082` mean, `-1` correct count), and it does not satisfy every original gate literally:

- Coding correct count matches V21 (6/10), but mean is `0.700` vs `0.725` and the focused probe was only 2/4.
- Overall mean is close to V21 but not above it.
- Mathematics remains weak (`2/10`, mean `0.20`) and logic is unchanged (`3/10`, mean `0.30`).

Therefore `Ticker_V22b_best.pt` is the correct replacement for V22 and the only sensible SFT base/reference candidate for V23. The remaining math/logic/coding-edge failures also preserve the original rationale for conditional verifiable-reward RL. Do **not** initialize from V22. Before launching V23, choose explicitly between:

1. a small targeted SFT repair for coding edge cases (string normalization, tuple/record handling, tie-breaking) plus math/logic practice, then re-benchmark; or
2. proceed to the V23 GRPO implementation/launch plan using `Ticker_V22b_best.pt` as the init/reference checkpoint.

No V23 training code or launch was started by the benchmark run.
