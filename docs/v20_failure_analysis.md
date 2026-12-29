# Ticker V20 Post-SFT Failure Analysis

**Checkpoint:** `Ticker_V20_best.pt` (SFT step 2400, best val 1.751)  
**Benchmark:** 100 items, 10 domains x 10 questions  
**Source:** `benchmarks/results.jsonl`, `benchmarks/evaluation_summary.json`, `benchmarks/evaluation_report.md`

## Executive summary

V20 scores **36.49% mean item score** and **20% full-credit accuracy** (20 correct, 27 partial, 53 incorrect). The failures are not random: they concentrate in a small number of concrete behaviors.

1. **Short-answer knowledge and reasoning are weak.** Mathematics 10%, logical reasoning 20%, scientific reasoning 10%, general knowledge 40%, uncertainty 20%.
2. **Instruction control is largely absent.** Instruction following is **0/10**; only **6/24 individual constraints** pass. Several answers ignore the requested format and drift into unrelated text or hit the 512-token limit.
3. **Coding supervision is missing from the SFT mix.** Coding is **0/10**, with only **8/41 unit tests** passing. Answers use wrong function names, skip the requested function, contain syntax/logic errors, or repeat code until truncation.
4. **Summarization copies instead of compressing.** 9/10 summaries are partial; 9/10 fail conciseness, with copy fractions of **0.78-1.00** and sentence limits exceeded.
5. **Multi-turn state and safety are not reliable.** Conversation failures include forgetting an age, a peanut allergy, and stated dinner preferences. Uncertainty items include fabricated personal facts, a fake study, a false Einstein premise, and a confident exact future temperature.
6. **System prompt distribution mismatch.** The benchmark prepends a system prompt to the first user turn, but the SFT data and local chat runtime do not. The model is being evaluated under a prompt format it never saw during training.

The main data-mix cause is visible in the V20 SFT cache: **UltraChat is 91.1% of all SFT tokens** (116.4M of 127.85M), while curated examples are 0.2%, and there are no dedicated coding, math, constraint-following, summarization-compression, or uncertainty datasets.

## Scores by domain

| Domain | Full correct | Partial | Incorrect | Accuracy | Mean score |
|---|---:|---:|---:|---:|---:|
| Reading comprehension | 6 | 3 | 1 | 60.0% | 75.0% |
| Conversational ability | 3 | 2 | 5 | 30.0% | 62.5% |
| Summarization | 1 | 9 | 0 | 10.0% | 76.2% |
| General knowledge | 4 | 0 | 6 | 40.0% | 40.0% |
| Uncertainty / hallucination | 2 | 1 | 7 | 20.0% | 25.0% |
| Coding and programming | 0 | 5 | 5 | 0.0% | 20.0% |
| Instruction following | 0 | 4 | 6 | 0.0% | 19.2% |
| Scientific reasoning | 1 | 3 | 6 | 10.0% | 17.0% |
| Mathematics | 1 | 0 | 9 | 10.0% | 10.0% |
| Logical reasoning | 2 | 0 | 8 | 20.0% | 20.0% |

Difficulty trend is also consistent: full accuracy falls from **23.3% easy** to **25.0% intermediate** to **10.0% difficult**.

## Root-cause analysis

### 1. Knowledge/reasoning collapse on short answers

- **Mathematics (9/10 wrong):** basic arithmetic itself fails (`17 + 28` answered "equal to 17", `9 x 7` answered "9"), word problems are often just prompt echoes, and probability/algebra answers are absent. Median output is only 14 tokens, so the model often stops before solving.
- **Logical reasoning (8/10 wrong):** contradictions and naive errors (`Mia taller than Leo taller than Ava` -> "Mia is shortest"; Wednesday + 3 days -> Friday). Multi-step seating constraints and knights/knaves are not solved; several responses merely restate fragments of the prompt.
- **General knowledge (6/10 wrong):** wrong basic facts (largest planet "Mercury", leap year "5 days"), and difficult "why" questions produce repeated, incoherent paragraphs (Earth's seasons, Moon phases).
- **Scientific reasoning (6 wrong, 3 partial):** answers invert facts (ice floats "because it is denser"), echo the question, output the system prompt text (`sci06`), or give no mechanism. Factual/reasoning coverage is zero on most items.
- **Interpretation:** this is partly a 114M capacity limit, but the SFT data did not train concise fact recall, arithmetic, or short scientific explanations. More targeted supervision should produce fast gains before another pretraining run.

### 2. Instruction following and output control

- **0/10 full correct; 6/24 individual constraint checks passed.**
- Common failures:
  - Exact word/sentence counts ignored (`if01`, `if05`).
  - Requested format replaced by prose or wrong markup (`if02` numbered list -> sentence; `if06` bullet list -> numbered list; `if10` Markdown table wrong).
  - "Return only" violated by code fences/explanation (`if03`, `if04`).
  - Negative constraints and exact phrases ignored (`if07`, `if08`, `if09`).
  - **2 answers run to `max_new_tokens=512`** (`if03`, `if10`) and loop.
- **Interpretation:** UltraChat's long conversational style dominates the SFT distribution, and the tiny curated set has only a handful of constraint examples. The model has not learned to treat constraints as hard requirements.

### 3. Coding

- **0/10 full correct; 8/41 unit tests passed.**
- Failures include:
  - Wrong algorithm/function (`code01` `is_even` tests divisors; `code02` returns filtered original string instead of reversing; `code06` palindrome strips punctuation and compares).
  - Hallucinated function name (`code10` requested `best_student`, defines `find_student`) and wrong signatures (`code09` called with multiple args).
  - Missing logic or trivial stubs (`code04`, `code05`, `code08`).
  - Repetition/truncation (`code03`, `code04`, `code07` hit 512 tokens).
- There is **no code source** in the current SFT cache. Pretraining is prose-only FineWeb-Edu; expecting code ability from chat data alone is unrealistic.

### 4. Summarization

- 1/10 full correct; all 9 partials fail the conciseness check.
- Copy fraction is **0.78-1.00** on 8 of 10 items and compression ratio is **0.80-1.10** on 8 of 10; several exceed the sentence limit (3-4 sentences instead of 2-3).
- The model mostly copies the passage or lightly edits one phrase instead of abstractively compressing.
- `sum04`, `sum05`, and `sum10` also introduce or omit facts.

### 5. Conversational memory and relevance

- 5 incorrect + 2 partial failures.
- **Context state is lost across turns:**
  - `conv03`: told "Max is seven years old", later says it does not know Max's age.
  - `conv06`: told "I am allergic to peanuts", then recommends peanut butter.
  - `conv08`: told sister dislikes loud places and spicy food, then proposes a spicy stir-fry and loops past 328 words.
  - `conv07`: invents a movie title and plot when the conversation never named one.
  - `conv09`: restates contradictory friend advice instead of weighing trade-offs.
- Also fails on simple social relevance (`conv02` thanks -> apology) and concise explanation (`conv05` simile/metaphor -> repeated generic bullets).
- The current curated SFT includes only 3-4 toy memory examples; not enough for state tracking.

### 6. Uncertainty and hallucination resistance

- 7/10 incorrect, 1 partial; **5 unjustified-confident hallucination flags** and **2 overconfident wrong answers**.
- Failure types:
  - **Unknown personal info:** `unc01` invents a phone number.
  - **Underdetermined problem:** `unc04` (missing train speed), `unc08` (rectangle area from perimeter only).
  - **False premise:** `unc05` accepts "Nobel Prize for relativity" premise.
  - **Unverifiable source:** `unc09` fabricates a study and detailed findings.
  - **Impossible precision:** `unc10` gives an exact 2050 temperature.
  - **Subjective question:** `unc07` declares one "best" programming language without context.
- Some correct refusals are also malformed (`unc02` follows a refusal template with a hallucinated sentence about the UN).

### 7. Reading comprehension (relative strength, still fixable)

- 6/10 full correct, 3 partial, 1 incorrect.
- Failures come from partial extraction (`rc05` restates background instead of the change), invented/contradictory justification (`rc07`), rejecting evidence that is present (`rc08`, `rc10`), and ignoring the exact question (`rc10` quotes an unrelated sentence).
- Low priority compared with coding/math/instruction, but targeted grounded-QA examples should be included at a small share.

## Current SFT data mix (from V20 training log)

| Source | Conversations | Tokens | Share of tokens |
|---|---:|---:|---:|
| UltraChat | 144,065 | 116,423,761 | **91.1%** |
| OASST1 | 14,076 | 4,568,370 | 3.6% |
| Alpaca | 50,211 | 4,287,317 | 3.4% |
| Dolly 15k | 14,199 | 2,288,618 | 1.8% |
| Curated (53 items x 200) | 10,600 | 282,000 | 0.2% |
| **Total cache** | **~233k** | **127,850,066** | 100% |

Missing categories: verified code, math, constraint following, compression summarization, calibrated uncertainty, multi-turn state tracking, and science/logic explanations. The dominance of UltraChat also biases responses toward verbose, generic prose, which directly conflicts with concise constraint-following.

## Formatting/evaluation inconsistency

`scripts/run_benchmark.py` prepends:

> You are Ticker, a helpful AI assistant. Answer the user's question clearly and concisely. If you do not know the answer or do not have enough information, say so.

to the first user turn. The SFT data has no such prefix, and `chat_inference.py` / `serve_local.py` do not add it either. The benchmark is therefore testing a prompt format different from both training and production chat. The next training/eval cycle must standardize one format.

## Priority ranking

| Priority | Problem | Evidence | Fix in next SFT pass |
|---|---|---|---|
| P0 | No coding supervision | 0/10 accuracy, 8/41 tests | Verified Python function datasets + unit tests |
| P0 | Constraint following broken | 0/10, 6/24 constraints, 2 max-token loops | Programmatically verified instruction/constraint data |
| P0 | Math/logic reasoning absent | Math 10%, logic 20%, prompt echoes | Verified arithmetic/word-problem/logic-puzzle data |
| P1 | Uncertainty/hallucination | 7/10 wrong, 5 hallucination flags | Abstention, false-premise, underdetermined-question data |
| P1 | Multi-turn memory/context | 5 incorrect + 2 partial | Multi-turn state-tracking dialogues |
| P1 | Summarization copying | 9/10 partial, copy fraction 0.78-1.00 | Compressed summarization with strict length/copy checks |
| P1 | Science/GK explanations | 10% / 40% accuracy, incoherent explanations | Concise conceptual explanations with fact checks |
| P2 | Prompt format mismatch | Benchmark system prompt absent in train/chat | Standardize system prompt across train + runtime + eval |
| P2 | Reading comprehension gaps | 6/10 correct, 3 partial | Small grounded-reading dataset |

## Caveat on conclusions

The benchmark is 100 items with heuristic rubrics; treat scores as directional, not ground truth. A larger human-reviewed evaluation set is needed to confirm improvements and catch rubric gaming. Do not train on benchmark questions themselves; use independent generated/curated data and decontaminate against the benchmark.
