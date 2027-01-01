# Ticker V23 RL Stage Plan — Verifiable-Reward GRPO

**Status:** first V23 GRPO pilot launched after the V22b benchmark; the 100-step pilot is running on Kaggle kernel `hasansalaou/ticker-v23-grpo-rl`. V22 SFT scored mean `0.4278`; the corrected V22b / `sft_mix_v8` run scored mean `0.5335` / accuracy `0.39` (`39/22/39`), nearly recovering V21 (`0.5417` / `0.40`). Coding recovered to `6/10` correct, mean `0.700`, but math (`2/10`, mean `0.20`), logic (`3/10`, mean `0.30`), and coding edge cases remain weak. The RL init/reference is `checkpoints/kaggle_v22b_output/Ticker_V22b_best.pt`; do **not** initialize from `Ticker_V22_best.pt`.

**Landed preparation slice:** `data/rl_prompts.py` (decontaminated family-split prompt bank), `data/targeted_verify.py` (shared verifiers plus partial coding scores), `training/rl_rewards.py` (graded repetition penalty, reward shaping, group advantages), `training/grpo_losses.py` (masked PPO/KL helpers), `training/grpo_trainer.py` (single-GPU pilot rollout/update loop with resume/checkpointing and scored `rl_samples` telemetry), `scripts/dry_run_rl_rewards.py`, `scripts/make_rl_notebook.py`, `kaggle/v23_rl/kaggle_grpo.ipynb`, and `tests/test_rl_core.py`. The CPU reward dry run built 200 prompts with a 100% reference-verifier pass rate; the full Python suite passes.

**Pilot launch note:** kernel version 1 reached step 50 with held-out verifier pass rate `0.60` / mean reward `0.548`, then crashed while saving because `save_checkpoint` concatenated a `Path` with `.tmp`. The fix also creates parent directories, adds a per-group KL guard (`0.5`) after observed KL spikes, lowers the pilot LR override to `1e-5`, and emits scored rollout samples for the dashboard. Notebook version 2 was pushed and reported `RUNNING`; this remains a stability pilot, not the full 1,000–2,000-step run.

**Base / init checkpoint:** `checkpoints/kaggle_v22b_output/Ticker_V22b_best.pt` (SHA-256 `7b412777fa4ff98c10bfd3be81a9278429980a7dbf6e7e0065f5dfbddc99b661`; never use current V22)
**Reference policy:** frozen copy of `Ticker_V22b_best.pt` unless a further SFT repair is benchmarked first
**Tentative version label:** `Ticker_V23` (RL stage)
**Kernel:** `hasansalaou/ticker-v23-grpo-rl` (launched as the 100-step GRPO pilot)
**Outputs:** `Ticker_V23_latest.pt`, `Ticker_V23_best.pt`, `Ticker_V23_final.pt`

**Invariants:**

- Keep `BLOCK_SIZE = 1024`, tokenizer `1.1.0`, vocab `50304`, and model architecture unchanged.
- Preserve the canonical system prompt placement from `conversations.apply_system_prompt`.
- Never overwrite `Ticker_V22b_*`, `Ticker_V22_*`, `Ticker_V21_*`, `Ticker_V20_*`, or earlier checkpoints.
- No NumPy in the training/data path.
- All new RL config paths must be opt-in/default-off for existing stages.
- RL prompts and verifiers must stay decontaminated against `benchmarks/benchmark.jsonl` by exact and 5-gram checks.

## 1. Objective and trigger

V22 SFT was the first verifier-backed SFT run on the V20 pretrain base, but its data pipeline regressed. The corrected V22b run fixed the pipeline/coding regression and nearly matched V21 overall, yet math/logic and coding edge cases remain below the desired gate. RL is justified only after an explicit decision that another broad SFT data pass is less useful than verifiable-reward optimization; a narrow SFT edge-case repair may still be tried first.

Primary RL targets, in order of expected verifier reliability:

1. Coding (Python function tasks with sandbox unit tests).
2. Mathematics (exact numeric/symbolic solver checks).
3. Logical reasoning (solver-verified final answers).
4. Instruction following (programmatic constraint checks).
5. JSON/format tasks.
6. Reading comprehension and summarization with key-fact/length/copy checks.

Non-verifiable domains (general chat, open-ended science/GK, uncertainty, multi-turn memory) are **not** direct RL targets in the first pass. Preserve them with SFT/prose replay and KL regularization, and monitor them for regression.

## 2. Algorithm

### Primary: online GRPO with verifiable rewards

For each prompt:

1. Sample `G=4` completions (fallback `G=6`) at temperature `0.8–0.9`, `top_p=0.95`.
2. Score each completion with the domain verifier plus shaping penalties.
3. Compute group-relative advantages:
   - `A_i = (r_i - mean(r)) / (std(r) + eps)`
   - If the group has no reward variance, skip the update.
4. Update assistant tokens only with PPO-style clipped policy gradient plus KL penalty to the frozen fixed-SFT reference (expected: V22b best).

No value head and no learned reward model in the first pass. Start with deterministic, auditable verifiers only.

### Warmstart / fallback: rejection sampling

If GRPO reward is unstable, groups saturate at all-0/all-1, or KL drift is hard to control:

1. Generate `N=8–16` candidates per prompt.
2. Keep verifier-passing completions (and apply the same repetition/truncation shaping).
3. Run SFT-style assistant-only updates on accepted responses plus replay.
4. Return to GRPO with a short warmstart once reward variance and repetition behavior are stable.

## 3. Initial hyperparameters

| Setting | Initial value |
|---|---|
| Prompts per optimizer step | 4 |
| Group size `G` | 4 (fallback 6) |
| Max new tokens | 256 short-answer/math/logic; 384 coding |
| Learning rate | `2e-5` cosine to `2e-6` |
| Warmup | 50 steps |
| KL coefficient to fixed-SFT reference | `0.02–0.05` |
| PPO clip | `0.2` |
| Grad clip | `1.0` |
| Optimizer | AdamW (conservative RL default) |
| Rollout temperature | `0.8–0.9` |
| Rollout `top_p` | `0.95` |
| Eval interval | 100 steps |
| Save interval | 100–200 steps |
| Initial budget | 100-step pilot first; target roughly 1,000–2,000 updates, resumable across Kaggle 12h sessions |

A mild sampling `repetition_penalty` (for example `1.02–1.05`) may be used as an anti-collapse guard, but the learned repetition signal must come from the explicit reward penalty in Section 5.

## 4. Reward design

Primary reward is binary or graded verifier reward. Shaping terms are smaller than the verifier reward gap, so a correct-but-repetitive answer generally outranks a clean-but-wrong answer.

| Domain | Verifier reward |
|---|---|
| Coding | Restricted sandbox unit tests: `1.0` all pass, partial credit for partial test pass; function-name/signature check; syntax failure `0` |
| Mathematics | Exact numeric/symbolic solver match: `1.0`, else `0` |
| Logical reasoning | Solver-verified final answer: `1.0`, else `0` |
| Instruction following | Constraint checker: all pass `1.0`, otherwise fraction of constraints satisfied |
| JSON/format | Parse + schema validation |
| Reading comprehension | Key-fact coverage + groundedness check |
| Summarization | Key-fact coverage + sentence limit + copy-fraction threshold + compression check |
| Non-verifiable domains | No direct RL reward initially; SFT/prose replay and KL only |

**Replay:** keep a share of original SFT assistant-only examples and prose replay, using the same canonical prompt format.

## 5. Repetition penalty (required)

The repetition penalty is a first-class part of the reward, not only an optional sampling setting. It must penalize repetition even when it is not yet extreme.

For each generated completion, compute:

- **Content n-gram repetition:** `rep4 = 1 - unique_4grams / total_4grams` and `rep3 = 1 - unique_3grams / total_3grams` after ignoring punctuation/whitespace and low-information tokens.
- **Content-word repetition:** `word_rep = 1 - unique_content_words / total_content_words`, where content words exclude punctuation, whitespace, and stopwords. The existing dashboard raw `repetition_ratio` remains a diagnostic and must not be substituted directly for this reward term.
- **Short-answer content concentration:** for short replies (3–16 alphabetic content words), `content_conc = (max_content_word_count - 1) / max(1, total_content_words - 1)` with `short_weight = 1` in that range and `0` outside it. This catches one content word dominating a short reply where n-gram signals are unavailable. It excludes numerals/math symbols and code identifiers so valid repeated symbols like `5 + 5 = 10` or repeated syntax are not punished.
- **Long-loop flag:** long repeated substring or excessive repeated-sentence ratio.
- **Truncation flag:** response hitting `max_new_tokens` without `END_TURN`.

Use a **graded continuous penalty starting at a very low floor** so mild repetition is not free:

```text
rep_penalty =
      0.25 * max(0, rep4 - 0.02) / 0.48
    + 0.15 * max(0, rep3 - 0.03) / 0.30
    + 0.20 * max(0, word_rep - 0.05) / 0.35
    + 0.10 * short_weight * max(0, content_conc - 0.25) / 0.65
    + 0.20 * long_loop_flag
    + 0.15 * truncated
```

The `word_rep` floor is deliberately low (`0.05`, not `0.18`) so mild-but-visible repetition is still penalized; for example, a raw dashboard repetition ratio near `0.13` should not be free. Note that the dashboard `repetition_ratio` includes stopwords, so the reward's stopword-filtered `word_rep` will normally be lower than the displayed raw ratio; log both to keep calibration clear.

Then:

```text
R_total = clamp(R_verify - min(0.40, rep_penalty), -1.0, 1.0)
```

Calibration and domain notes:

- Calibrate thresholds on fixed-SFT rollouts (first V22 benchmark outputs, then V22b once available) before training: measure `rep4`, `rep3`, `word_rep`, `content_conc`, and loop rate on benchmark outputs and a sample of verifier tasks; set thresholds near the low end of normal repeats and audit for false penalties. Specifically verify that the `0.05` content-word floor and the short-answer concentration term catch mild visible repetition without penalizing normal prose.
- The penalty is capped around `0.40` so passing answers still generally beat failing answers, while passing groups prefer less repetitive answers.
- For code, calculate repetition on content identifiers/lines, not braces, indentation, or punctuation, so normal repeated syntax is not punished; disable or separately calibrate `content_conc` for code outputs.
- For math/logic, use content n-gram repetition rather than raw character repetition; short symbols and digits are not repetition bugs.
- Do not rely solely on generation-time `repetition_penalty`; the reward penalty is the main learned signal.
- Guard against a shortness hack: verifiers must require correctness, key facts, minimum useful content where appropriate, and constraint satisfaction. A one-word answer must not win by having zero repetition.

Suggested per-step telemetry fields:

```text
reward_verify, rep_penalty, reward_total, rep4, rep3, word_rep,
content_conc, raw_repetition_ratio, truncation_rate, format_error_rate,
loop_rate, kl, pass_rate, group_std, entropy
```

Log these in the trainer, `metrics.json`, and dashboard alongside existing SFT metrics.

## 6. Prompt data and contamination control

- Generate RL prompts fresh from verifier-backed generators in `data/targeted_sft.py` or a dedicated RL generator module.
- Reserve whole generator families for held-out evaluation, matching SFT's family holdout approach.
- Exclude benchmark prompts by exact and 5-gram overlap against `benchmarks/benchmark.jsonl`.
- Keep a separate held-out verifier set in addition to the canonical 100-item benchmark.
- Avoid repeating the same prompt; seed uniquely and log prompt IDs/hashes.
- Do not invent a weak reward model for non-verifiable domains in the first pass.

## 7. Evaluation, gate, and checkpoint selection

Do not select the best checkpoint on training reward alone.

Evaluate at each interval:

1. Held-out verifier pass rate (family-OOD) by domain.
2. Repetition metrics: `rep4`, word repetition, loop rate, truncation rate.
3. KL to the fixed-SFT reference (expected V22b best) and entropy.
4. Canonical 100-item benchmark and expanded probes.
5. Regression checks on chat, science, GK, uncertainty, and memory.
6. Existing diagnostics: constraint pass rate, code tests, copy fraction, hallucination flags, over-refusal.

**Best checkpoint:** composite gate instead of raw reward:

- held-out verifier score up,
- repetition and truncation down,
- no material benchmark regression,
- KL within configured ceiling.

Stop or roll back if training reward rises while held-out score stalls, repetition/KL degrades, or entropy collapses.

## 8. Predictions and failure modes

These are pre-planning predictions, not commitments:

| Area | Predicted RL behavior |
|---|---|
| Coding | Largest verifiable gain on generator tasks; risk of overfitting template function names or hardcoded test outputs |
| Math | Strong improvement on arithmetic/word problems; may become very terse because verifier rewards final answer |
| Logic | Good gains on solver templates; hard multi-step puzzles improve less due to 114M capacity |
| Instruction following | Better constraint pass rate; risk of minimal outputs that technically satisfy format constraints |
| Reading comprehension / summarization | Smaller gains; risk of copy/short-summary shortcuts; verifier must enforce key facts and length/copy limits |
| General chat / science / GK | Stable or slight regression; KL and replay needed |
| Uncertainty | Could worsen if RL rewards confident answers; no direct RL reward initially; monitor hallucination flags |
| Repetition | With the penalty, expected fewer loops, truncations, and phrase repeats; risk of over-penalizing legitimate code patterns, so calibrate per domain |
| Fixed 100-item benchmark | Expect RL gains to look better on verifier-distribution tasks than on the fixed benchmark; held-out probes are essential |

Failure modes to design and test against:

1. **Reward hacking** — hardcoded code outputs, guessed math answers, literal-but-empty constraint satisfaction.
2. **Length/shortness hacking** — one-word answers where explanation is expected.
3. **Entropy collapse** — all-zero or all-one reward groups give no gradient; skip zero-variance groups and keep mixed-difficulty prompts.
4. **KL drift** — chat/prose regressions; lower LR or increase KL if KL exceeds ceiling.
5. **Verifier false negatives** — over-penalizing correct answers; audit verifier failures with a human-reviewed sample.
6. **Repetition-penalty gaming** — degenerate ultra-short outputs; verifier correctness/content gates must dominate.

## 9. Execution sequence

1. Finish and benchmark V22 SFT; decide whether RL is needed using the V22 gate. **Done:** V22 missed the gate due to the verifier builtins bug, family-holdout removal of skill-critical families, and mix shift.
2. Train and benchmark V22b. **Done:** V22b scored `0.5335` mean / `0.39` accuracy, coding `6/10` / mean `0.700`; it recovered the V22 regression but math/logic/coding-edge gaps remain. The decision was to proceed with V23 GRPO preparation rather than another full SFT rerun.
3. Build the RL core. **Partially done:** config defaults, prompt bank/decontamination/family split, shared verifier/partial coding scoring, graded repetition reward, group advantages, PPO/KL tensor helpers, CPU dry run, and unit tests are complete. Remaining: online rollout generation, old/reference log-prob collection, GRPO update loop, AdamW schedule, checkpoint/resume, telemetry/dashboard fields, and the generated V23 notebook. Add tests as each trainer component lands.
4. Run a **100-step pilot** to measure rollout throughput, reward distribution, repetition metrics, and KL.
5. Adjust thresholds, KL, and prompt mix based on the pilot.
6. Push `Ticker_V23` RL kernel and monitor via live sync/dashboard; checkpoint every 100–200 steps and resume across 12h Kaggle limits.
7. Benchmark the best V23 checkpoint against V22b, V22, and V21 on the canonical benchmark, held-out verifier families, expanded probes, and regression suite.

## 10. Not part of this plan

- No architecture or context-length changes.
- No learned reward model in the first pass.
- No RL on non-verifiable open-ended domains initially.
- No RL launch before an explicit post-V22b decision and approval.
- No overwriting of V20/V21/V22/V22b checkpoints or Kaggle metadata.
