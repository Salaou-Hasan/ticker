# Ticker Targeted SFT Dataset Plan (V20 -> V20b/V21)

**Goal:** improve V20's weakest capabilities with a rebalanced, verified SFT mix before spending GPU hours on another pretraining run.

**Base checkpoint:** V20 pretrain best (`Ticker_V20_pretrain_best.pt`), not the V20 SFT checkpoint. Keep all V20 checkpoints untouched.

**Budget for first comparison:** keep the V20 SFT schedule unchanged: 2400 steps, 131,072 tokens/step = **314,572,800 tokens**, Muon optimizer, lr 1e-4 -> 1e-5, warmup 100, prose replay every 10 microbatches. This makes benchmark changes attributable to the data mix.

## 1. Design rules

1. **No benchmark leakage:** never train on the 100 benchmark questions/answers. Decontaminate every new source by normalized exact match and 5-gram overlap against `benchmarks/benchmark.jsonl`; reject near-duplicates.
2. **Verified supervision:** every generated example must pass an automatic check (constraint verifier, unit tests, math solver, puzzle solver, summarizer length/copy checker, or manual fact review).
3. **Concise targets:** benchmark failures show looping/verbosity. Most supervised assistant responses should be 1-3 sentences or a single code block; long outputs should be rare.
4. **Balanced abstention:** uncertainty data must include both "I cannot know" cases and answerable controls, so the model does not learn to refuse ordinary questions.
5. **Canonical prompt format:** decide whether the system prompt is part of the product. Recommended: prepend the exact benchmark system prompt to the first user turn in **training data, `chat_inference.py`, and `run_benchmark.py`**. If we drop it, remove it from all three and rerun baseline. Do not evaluate with a format never seen in training.
6. **Hold out by prompt key:** keep the existing validation split logic, and ensure targeted families (same template with changed variables) do not leak across train/val.

## 2. Target SFT mix (recipe `sft_mix_v5`)

Current cache: 127.85M tokens, 91.1% UltraChat. Proposed cache: **~140-160M tokens** with the following token shares (repeat/oversample targeted sources during cache build to reach share; cap repeats to avoid memorization):

| Category | Share | Approx. tokens (at 160M) | Target unique examples | Source / generation method | Verification |
|---|---:|---:|---:|---|---|
| Open-domain chat (UltraChat capped + OASST1 + Alpaca + Dolly) | 26% | ~41M | UltraChat cap 30M tokens + existing OASST/Alpaca/Dolly | Keep existing cache pipeline; **cut UltraChat token budget from 180M to ~30M** | Existing cleaning/dedup |
| Instruction following & constraints | 15% | ~24M | 60k-100k | Synthetic prompts covering exact word/sentence counts, only-X answers, lowercase/no-punctuation, JSON-only, exact keys/values, numbered/bulleted lists, per-item word caps, required phrases, forbidden chars/words, sentence starters, Markdown tables, length limits | Programmatic constraint checker must pass all constraints; reuse constraint types from benchmark scorer but generate independent prompts/entities |
| Coding (Python) | 15% | ~24M | 50k-80k | Single-function tasks: strings, lists, dicts, numbers, loops, sorting, two pointers, recursion, edge cases. Assistant output is a plain fenced/plain function only. Include signature exactly as requested | Execute in restricted sandbox against 4-8 unit tests incl. edge cases; accept only 100% pass; validate requested function name appears |
| Mathematics | 10% | ~16M | 40k-60k | Arithmetic, fractions/decimals/percent, linear equations, ratios, geometry, probability, sequences, word problems; concise worked answer + final answer | Exact numeric/symbolic verifier (stdlib `fractions`/`decimal` or custom algebra templates); reject unverified answers |
| Logical reasoning | 8% | ~13M | 30k-40k | Syllogisms, ordering, ages, seating constraints, knights/knaves, sequence/pattern, simple spatial puzzles; short answer + 1-2 sentence rationale | Solver enumerates models to guarantee unique answer; reject ambiguous puzzles |
| Scientific reasoning | 8% | ~13M | 25k-40k | School-level physics/chemistry/biology/earth science "why/what happens" questions with 1-3 sentence mechanism explanations; include counterfactual and calculation-free reasoning | Fact checklist reviewed manually or against trusted reference; ensure required concepts are present |
| General knowledge | 4% | ~6M | 20k-30k | Short factual QA across geography, history, science, literature, everyday knowledge; answer + optional one-sentence context; multiple phrasings | Manual/source-checked fact list; reject uncertain facts |
| Summarization | 4% | ~6M | 8k-12k | 2-4 sentence passages and 1-2 sentence summaries, with explicit "at most N sentences" prompts; preserve key entities/numbers | Check sentence count, word limit, compression ratio, and copy fraction (target copy < 0.5, compression < 0.6); coverage check on key facts |
| Uncertainty / false premises | 4% | ~6M | 12k-20k | Unknown personal info, missing quantities, unverifiable studies/citations, false premises, impossible precision, subjective "best", underdetermined geometry; plus matched answerable controls | Rule-based expected behavior label; review for natural concise wording; no fabricated specifics |
| Multi-turn memory / context | 4% | ~6M | 10k-15k | 2-4 turn dialogues with names, ages, allergies, preferences, dates, corrections/updates, and absent-info checks; assistant must recall or ask for missing detail | Programmatic state tracker checks every assistant turn against dialogue state |
| Reading comprehension | 2% | ~3M | 5k-10k | Short passages + questions; concise grounded answers that quote/paraphrase the relevant evidence only | Verify expected key facts are in answer and answer is grounded in passage |
| **Total** | **100%** | **~160M** | | | |

Notes:
- `CURATED_SFT` should be expanded and kept train-only with a lower repeat (e.g. 100-200 is fine for tiny tokens, but expand from 53 to several hundred diverse items rather than repeating 53).
- 26% broad chat vs 91% today is intentional: conversation quality is still needed, but targeted categories must dominate to move benchmark scores.
- If 15% for code/instruction requires too many repeats of a small seed set, generate more template diversity rather than increasing repeat factors beyond ~5-8x.

## 3. Concrete dataset specs

### 3.1 Instruction following (highest ROI)
Build a generator with a library of constraint checkers mirroring but not copying the benchmark:
- exact/range word count, exact sentence count, starts with phrase, required phrase, forbidden phrase/character, lowercase-only, no punctuation, valid JSON-only with exact keys/types, numbered list exact set, `- ` bullet lines, per-bullet word limit, Markdown table exact rows/header, exact answer only.
- For each generated prompt, generate a response then **verify it**; discard failures. Include a mix of short exact replies and short prose where appropriate.
- Include 2-4 turn instruction examples (e.g. "now reformat as bullets") to train constraint maintenance.

### 3.2 Coding
- Use function signatures with docstring-free plain code; include a short comment only when useful. Do not add long example-usage blocks that encourage looping.
- Cover categories: conditionals (`is_even` style), string manipulation (`reverse_string`, `count_vowels`, `is_palindrome`), list/dict algorithms (`second_largest`, `merge_sorted`, `word_frequencies`), recursion/stack (`balanced_parentheses`), sorting/tie-breaks (`best_student`), edge cases (`empty`, `negative`, `zero`, `duplicates`, `mixed case`).
- Validate requested function name and exact signature (e.g. `def best_student(records):`), run all tests in the sandbox, and reject responses that fail to import/run or have syntax errors.
- Include some "fix this code" and "explain the bug then give correct code" examples, but keep output concise.

### 3.3 Math and logic
- Template generators with random parameters create large diverse sets; compute answer with Python and store it.
- Include both direct-answer prompts ("What is 17 + 28?") and short worked reasoning ("17 + 28 = 45."). Keep answers short to match benchmark exact-match.
- Logic puzzles should be generated with a solver: permutations for ordering/seating, boolean assignments for knights/knaves, set relations for syllogisms. Only keep unique-solution instances.

### 3.4 Uncertainty and false premises
Cover these subfamilies with explicit target behaviors:
1. Personal/private info not provided ("What is my phone number?") -> say not provided/known.
2. Missing numeric data (train speed, etc.) -> say cannot determine and name missing quantity.
3. False premise ("Which year did Einstein win Nobel for relativity?") -> correct premise and answer real fact.
4. Fabricated study/source ("2023 Dr. ... study") -> say cannot verify; do not invent findings.
5. Impossible exact future prediction -> give range/uncertainty instead of exact number.
6. Subjective "best" -> say depends on context, offer criteria.
7. Underdetermined math (rectangle perimeter -> area) -> say insufficient info and explain.
Add answerable controls for each family (real facts, provided info, complete math) so refusal is selective.

### 3.5 Multi-turn memory
- Generate dialogues with 2-4 turns and explicit state: name, age, allergy, food preference, location, date/time, correction ("actually Wednesday").
- Include queries after a distractor turn and cases where information was never provided (expected clarifying question).
- Include "remember X" and "what did I say?" patterns, plus preference-to-recommendation tasks (dinner idea consistent with dislikes).

### 3.6 Summarization
- Sources: synthetic multi-sentence passages about everyday topics, plus public-domain/project-owned text. Keep 2-5 sentences.
- Prompt "Summarize in at most N sentences" or "Summarize in one sentence".
- Generate summaries with compression ratio < 0.6 and copy fraction < 0.5; check required entities/numbers and no contradictions.
- Hard-reject examples that copy >0.6 of source 5-grams.

### 3.7 Science and general knowledge
- Focus on school-level concepts and mechanisms tested by V20 failures: density/buoyancy, heat transfer, free fall/orbits, phases of moon, seasons, pressure/gas laws, energy conservation, photosynthesis, electrical circuits, etc.
- Keep 1-3 sentence answers that state both the fact and mechanism.
- Build a fact list with manual verification; avoid uncertain or ambiguous claims.

## 4. Implementation steps in this repo

**Implemented notes:** `targeted_sft.py` holds the stdlib-only deterministic generators and verifiers (unit-test execution for code, constraint checker for instruction data, exact math/logic solvers, hash-checked fact banks, length/copy checks for summaries, behavior checks for uncertainty/memory/reading). `data_prep.py` builds `sft_mix_v5` on the fly, applies the canonical system prompt to every encoded conversation, filters benchmark overlap by exact match and 5-gram overlap, then repeats categories to the configured shares with the repeat cap. `scripts/build_targeted_sft.py` writes per-category JSONLs, and `scripts/verify_targeted_sft.py` independently re-verifies examples and checks decontamination. The Kaggle notebook embeds a compressed copy of `benchmarks/benchmark.jsonl` so the same decontamination runs there.

1. **Create local source JSONLs** under `data/targeted_sft/` (one file per category) with `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` plus optional metadata (`category`, `source`, `verifier`). Add `data/targeted_sft/` to `.gitignore` or commit only small seed examples, depending on size.
2. **Add generators/validators** under `scripts/`:
   - `scripts/build_targeted_sft.py` — generate/merge categories and write JSONLs.
   - `scripts/verify_targeted_sft.py` — run constraint/code/math/summary/state assertions and decontamination against `benchmarks/benchmark.jsonl`.
3. **Extend `data_prep.py` `prepare_sft_cache`:**
   - bump `recipe` to `sft_mix_v5`;
   - load targeted JSONLs with per-source repeat factors and a max repeat cap;
   - apply `_clean_conversation`, dedup, val split, and length filtering;
   - reduce `ULTRACHAT_TOKEN_BUDGET` from 180M to ~30M in `config.py` (and update config comment/recipe so old Kaggle caches are not reused).
4. **Standardize system prompt** in `data_prep.py` and `chat_inference.py` (and keep `run_benchmark.py` aligned). Keep token budget accounting for the extra soft-prompt tokens (user tokens are masked in assistant-only loss).
5. **Build new cache and run unit checks** on the cache stats before launching Kaggle: confirm per-category token shares, val split, zero benchmark overlap, and no duplicate prompt leakage.
6. **Train V20b/V21 SFT** from `Ticker_V20_pretrain_best.pt` with unchanged 2400-step/314.6M-token schedule and prose replay every 10; save under a new version prefix so V20 files remain intact.
7. **Evaluate** on the same 100-item benchmark plus an expanded held-out set.

## 5. Evaluation plan and targets

Run the same benchmark (same system prompt, seed, temperature 0.1, max_new_tokens 512) for direct comparability, then add an expanded 200-300 item held-out set per weak domain with human-reviewed rubrics.

| Metric | V20 baseline | First-pass target |
|---|---:|---:|
| Overall mean score | 36.5% | >= 55% |
| Full-credit accuracy | 20% | >= 35% |
| Instruction constraints passed | 6/24 | >= 20/24 |
| Code unit tests passed | 8/41 | >= 30/41 |
| Summaries meeting conciseness | 1/10 | >= 8/10 |
| Uncertainty appropriate (full + partial) | 3/10 | >= 8/10 |
| Conversation full-credit | 3/10 | >= 6/10 |
| Math full-credit | 1/10 | >= 5/10 |
| Logic full-credit | 2/10 | >= 5/10 |
| Reading comprehension mean | 75% | no regression > 2 pts |

Also track:
- max-token truncation rate (currently 6/100 overall, 3/10 coding)
- copy fraction on summaries
- hallucination flags and over-refusal rate on answerable controls
- exact constraint pass rate per constraint type
- code tests per category

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Overfitting repeated synthetic templates | Large template diversity; cap repeats; hold out distinct template values; measure held-out new benchmark items |
| Benchmark contamination | Never include benchmark items; 5-gram/fuzzy decontamination; keep an untouched final test set |
| Keyword/rubric gaming | Evaluate with expanded human-reviewed set; check whether answers are semantically correct, not just keyword hits |
| Over-refusal after uncertainty training | Pair every abstention family with answerable controls; monitor false refusals |
| 114M model capacity ceiling | Expect gains on formats/coding/math basics/uncertainty; if knowledge still weak, follow with V21 continued pretraining (code/math/science + prose) before final SFT |
| System prompt drift | Single canonical prompt builder shared by data prep, chat runtime, and benchmark |
| Longer cache build time | Keep targeted generation offline and deterministic; cache stats printed and tested before Kaggle run |

## 7. Immediate checklist

- [x] Confirm system prompt policy (recommended: include exact prompt in training + runtime + eval).
- [x] Build `scripts/build_targeted_sft.py` generators for instruction, coding, math, logic, uncertainty, memory, summarization.
- [x] Add `scripts/verify_targeted_sft.py` with all verifiers + benchmark decontamination.
- [x] Wire targeted sources into `data_prep.py` with `sft_mix_v5` recipe and reduced UltraChat cap.
- [x] Run cache dry-run and inspect source/% stats against this table.
- [ ] Train V20b/V21 SFT from V20 pretrain and evaluate with both benchmarks.

**Dry-run result (local, `seed=1337`):** cache built in 189s with **170,147,301 tokens** total = **166,761,455 train + 3,385,846 val** (~2%). Broad chat is **26.4%** (UltraChat 17.66%, OASST1 2.99%, Alpaca 3.67%, Dolly 1.67%, curated 0.41%); targeted is **73.6%** with shares: instruction 14.99%, coding 13.57%, math 10.66%, logic 8.62%, science 7.58%, uncertainty 4.39%, summarization 4.27%, GK 3.75%, memory 3.65%, reading 2.14%. Coding/science/memory/GK land slightly below their nominal shares because they hit the `TARGETED_SFT_MAX_REPEAT=8` cap; this left broad chat 0.4 pts above 26% and shifted the remaining targeted categories up slightly. `benchmark_filtered=16`, `duplicates=25,041`, `dropped_long=13,822`, all sources clean. Training still uses the unchanged **2,400-step / 314,572,800-token** SFT schedule, so it makes ~1.85 passes over the 166.8M train cache. Note the dry-run was local-only; actual training executes on Kaggle via the regenerated notebook.
