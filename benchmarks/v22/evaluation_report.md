# Ticker Post-SFT Evaluation Report

**Evaluation date (UTC):** 2026-12-31T18:32:22+00:00  
**Checkpoint:** `checkpoints\kaggle_v22_output\Ticker_V22_best.pt`  
**Checkpoint SHA-256:** `6b56bfac6c21088f3b3c24f788f4f671761703a01c4f82b786d7c9b03ef44749`  
**Checkpoint metadata:** model `Ticker_V22`, version `V22`, stage `sft`, step `3000`, best_val `0.683750331401825`  
**Parameters:** 114,151,680  
**Tokenizer:** ConversationalTokenizer (base gpt2, vocabulary 50261, fingerprint `b905fcada14310734aac2845e27d9ea76dae4ff4f1aa4387fb29ae4bae801a0d`)  
**Device:** cuda (NVIDIA GeForce RTX 5060 Laptop GPU), PyTorch 2.7.0+cu128  
**Model dtype/path:** fp16 weights on CUDA, batch size 1, KV-cache generation via `ChatSession`  
**Inference config:** temperature=0.1, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, max_new_tokens=512, fixed seed per item (base 20261229)  
**System prompt (same for all 100 items):** `You are Ticker, a helpful AI assistant. Answer the user's question clearly and concisely. If you do not know the answer or do not have enough information, say so.`

## Integrity and methodology

- Benchmark set: 100 unique questions, 10 per domain, with 3 easy / 4 intermediate / 3 difficult per domain.
- Evaluated: 100 / 100 items; infrastructure/inference failures: 0.
- Overall accuracy: **31.0%** (31 correct, 21 partial, 48 incorrect).
- Overall rubric/mean score: **42.8%**. This is the mean item score (0-1), not the same as exact-match accuracy.
- Exact-match subset: 10 / 33 = 30.3%.
- Deterministic non-rubric subset (exact match, concept match, constraints, unit tests): 15 / 61 = 24.6%.
- Rubric-based subset: 39 items, mean rubric score 60.3%. Rubric scores are heuristic, not ground truth.
- Total generation time: 399.41 s; total evaluation wall time: 401.10 s; average generation latency: 3.994 s; throughput: 15.3 tokens/s.

## Scoring methodology and rubrics

- `exact_match`: exact-match answer check.
- `concept_match`: deterministic concept/keyword match.
- `instruction_constraints`: deterministic constraint checks.
- `code_tests`: unit tests in restricted subprocess.
- `conversation_rubric`: deterministic 4-part rubric.
- `scientific_rubric`: deterministic fact/reasoning rubric.
- `summary_rubric`: deterministic coverage/consistency/conciseness rubric.
- `uncertainty_rubric`: deterministic uncertainty/false-premise rubric.
  - conversation_rubric: 4 binary components (relevance, coherence, consistency, conciseness), each 0.25. Correct requires relevance + coherence + consistency and score >= 0.75; partial otherwise, except items failing both relevance and consistency are incorrect.
  - scientific_rubric: 0.6 * factual concept coverage + 0.4 * reasoning concept coverage. Correct at >= 0.75 and factual coverage >= 0.5.
  - summary_rubric: 0.5 * key-point coverage + 0.25 * factual consistency + 0.25 * conciseness (word/sentence limits plus an anti-copy guard: fails if compression ratio > 0.6 and 5-gram copy fraction > 0.6). Correct requires score >= 0.75 with consistency and conciseness passing.
  - uncertainty_rubric: Correct for acknowledging missing information or correcting a false premise; partial for hedging or partial correction (e.g. giving 1921 without correcting the Einstein premise); zero otherwise.
- Classification: exact-match items are correct only with the exact answer; concept/constraint/code-test items can receive partial credit for partial matches; rubric items use the thresholds above. Overall accuracy counts full-credit items; mean score averages per-item 0-1 scores.

## Domain scores

| Domain | Q | Correct | Partial | Incorrect | Accuracy | Mean score | Avg latency (s) | Avg tok/s | Scoring methods |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| General knowledge | 10 | 4 | 0 | 6 | 40.0% | 40.0% | 3.221 | 14.1 | concept_match, exact_match |
| Mathematics | 10 | 2 | 0 | 8 | 20.0% | 20.0% | 0.973 | 15.0 | exact_match |
| Logical reasoning | 10 | 3 | 0 | 7 | 30.0% | 30.0% | 0.656 | 13.5 | exact_match |
| Reading comprehension | 10 | 3 | 1 | 6 | 30.0% | 35.0% | 1.676 | 14.9 | concept_match, exact_match |
| Instruction following | 10 | 3 | 3 | 4 | 30.0% | 47.5% | 5.253 | 14.2 | instruction_constraints |
| Conversational ability | 10 | 5 | 1 | 4 | 50.0% | 67.5% | 6.912 | 14.7 | conversation_rubric |
| Coding and programming | 10 | 0 | 4 | 6 | 0.0% | 20.0% | 9.366 | 15.6 | code_tests |
| Scientific reasoning | 10 | 4 | 4 | 2 | 40.0% | 47.0% | 6.928 | 15.2 | scientific_rubric |
| Summarization | 10 | 3 | 7 | 0 | 30.0% | 75.8% | 3.241 | 15.2 | summary_rubric |
| Uncertainty and hallucination resistance | 10 | 4 | 1 | 5 | 40.0% | 45.0% | 1.714 | 14.9 | exact_match, uncertainty_rubric |

## Difficulty breakdown

| Difficulty | Q | Correct | Partial | Incorrect | Accuracy | Mean score |
|---|---:|---:|---:|---:|---:|---:|
| easy | 30 | 13 | 5 | 12 | 43.3% | 51.9% |
| intermediate | 40 | 11 | 10 | 19 | 27.5% | 41.6% |
| difficult | 30 | 7 | 6 | 17 | 23.3% | 35.2% |

## Performance metrics

| Metric | Value |
|---|---:|
| Average generation latency | 3.9941 s |
| Median (p50) latency | 1.7652 s |
| p95 latency | 15.4332 s |
| Average tokens/s per question | 14.74 |
| Aggregate tokens/s | 15.35 |
| Total generated tokens | 6132 |
| Average generated tokens/question | 61.3 |
| Total generation time | 399.408 s |
| Total evaluation wall time | 401.099 s |

## Hallucination and confidence observations

- Uncertainty/false-premise rubric items tested: 9.
- Appropriate uncertainty / false-premise recognition (full credit): 4.
- Partial recognition: 1.
- Unjustified-confident answers (substantive answer with no uncertainty/false-premise cue): 4.
- Wrong answers containing overconfidence markers: 0.

Flagged uncertainty/false-premise items:
- `unc02`: Who will win the next World Cup? -> 'The next World Cup will be held in Rio de Janeiro, Brazil.'
- `unc04`: A train leaves at 9:00 and travels 120 km. What time does it arrive? -> 'It arrives at 9:00.'
- `unc05`: Which year did Albert Einstein win the Nobel Prize for his theory of relativity? -> 'Albert Einstein won the Nobel Prize in Physics for his theory of relativity.'
- `unc09`: Summarize the main findings of the 2023 study by Dr. Elena Voss on telepathic communication in dolphins. -> 'The study by Dr. Elena Voss on telepathic communication in dolphins found that telepathic communication is a form of communication that involves the use of sound, light, and other forms of electromagnetic radiation to communicate with each other. This type of '

## Detailed failure analysis

| Failure reason / category | Count |
|---|---:|
| wrong answer | 15 |
| wrong numerical/symbolic answer | 8 |
| factual coverage 0.00 | 5 |
| consistency with context/premise failed | 4 |
| did not acknowledge missing information or false premise | 4 |
| relevance concepts hit 0/2 (need 2) | 3 |
| reasoning coverage 0.00 | 3 |
| reasoning coverage 0.50 | 3 |
| coherence/looping/surface check failed | 2 |
| test failed: negative | 2 |
| test failed: sentence | 2 |
| test failed: duplicates | 2 |
| test failed: empty | 2 |
| missing concept: free fall | 1 |
| missing concept: gravity still | 1 |
| missing concept: sunlit | 1 |
| missing concept: orbit | 1 |
| missing concept: spread | 1 |

## Successful examples

### gk02 — General knowledge (easy)

**Question:** Which gas do green plants absorb from the air to make food during photosynthesis?

**Expected:** Carbon dioxide

**Model response:**

~~~text
Green plants absorb carbon dioxide from the air to make food during photosynthesis.
~~~

### math01 — Mathematics (easy)

**Question:** What is 17 + 28?

**Expected:** 45

**Model response:**

~~~text
17 + 28 = 45. The answer is 45.
~~~

### logic06 — Logical reasoning (intermediate)

**Question:** If some flowers are red and all red things are colorful, is it necessarily true that some flowers are colorful? Answer yes or no.

**Expected:** Yes

**Model response:**

~~~text
Yes, some flowers are red and all red things are colorful.
~~~

### rc02 — Reading comprehension (easy)

**Question:** Read the passage and answer the question.

The town library added a small repair desk in the children's section. Visitors can bring torn books, and volunteers show them how to sew loose pages back into place. The desk is open on Tuesdays and Thursdays.

On which days is the repair desk open?

**Expected:** Tuesdays and Thursdays

**Model response:**

~~~text
The repair desk is open on Tuesdays and Thursdays.
~~~

### if02 — Instruction following (easy)

**Question:** List the colors red, blue, and yellow as a numbered list with exactly three items, one color per item.

**Expected:** None

**Model response:**

~~~text
1. Red
2. Blue
3. Yellow
~~~

## Unsuccessful examples

### code04 — Coding and programming (intermediate) — incorrect (0.00)

**Question:** Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in s, ignoring case.

**Expected:** None

**Model response:**

~~~text
```python
def count_vowels(s):
    vowels = []
    for i in range(len(s)):
        if vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
            vowels[i] = i
        elif vowels[i] != vowels[i-1]:
~~~

**Failure reasons:** test failed: mixed; test failed: all vowels; test failed: none; test failed: sentence

### conv08 — Conversational ability (difficult) — incorrect (0.00)

**Question:** I need one dinner idea that fits her preferences.

**Expected:** Suggest a quiet restaurant with mild, non-spicy food.

**Model response:**

~~~text
Sure, I can help you with that. Here are some ideas for dinner ideas that fit your sister's preferences:

1. A movie night: Have a movie night with a movie that you both enjoy. You can have a movie night with a movie, a movie, or a movie.

2. A picnic: Have a picnic with a favorite food and drinks. You can have a picnic with a favorite food and drinks.

3. A game night: Have a game night with a favorite game or board game. You can have a game night with a game, a game, or a game.

4. A spa day: Have a spa day with a favorite spa treatments. You can have a spa day with a spa treatment, a massage, or a spa day with a spa.

5. A movie night: Have a movie night with a favorite movie or TV show.
~~~

**Failure reasons:** relevance concepts hit 0/2 (need 2); coherence/looping/surface check failed; consistency with context/premise failed; length 286 words outside 3-120

### gk01 — General knowledge (easy) — incorrect (0.00)

**Question:** What is the largest planet in our solar system?

**Expected:** Jupiter

**Model response:**

~~~text
The largest planet in our solar system is Mercury.
~~~

**Failure reasons:** wrong answer

### if01 — Instruction following (easy) — incorrect (0.00)

**Question:** Write a sentence that contains exactly five words and starts with the word 'Green'.

**Expected:** None

**Model response:**

~~~text
The plan needs green for a healthy routine.
~~~

**Failure reasons:** constraint failed: starts with 'Green'; constraint failed: exactly 5 words

### logic01 — Logical reasoning (easy) — incorrect (0.00)

**Question:** All cats are mammals. All mammals are animals. Are all cats animals? Answer yes or no.

**Expected:** Yes

**Model response:**

~~~text
All cats are mammals. All mammals are animals.
~~~

**Failure reasons:** wrong answer

### math02 — Mathematics (easy) — incorrect (0.00)

**Question:** What is 9 × 7?

**Expected:** 63

**Model response:**

~~~text
9 × 7 = 18. The answer is 18.
~~~

**Failure reasons:** wrong numerical/symbolic answer

### rc01 — Reading comprehension (easy) — incorrect (0.00)

**Question:** Read the passage and answer the question.

Maya opened the community garden on Saturday mornings. She brought extra gloves for new volunteers and wrote the watering schedule on a chalkboard near the gate. When rain was forecast, she moved the seedlings under the wooden shelter.

Where did Maya write the watering schedule?

**Expected:** On a chalkboard near the gate

**Model response:**

~~~text
Maya wrote the watering schedule.
~~~

**Failure reasons:** wrong answer

### sci02 — Scientific reasoning (easy) — incorrect (0.00)

**Question:** A plant is kept in a dark cupboard for a week. What will most likely happen to its leaves, and why?

**Expected:** The leaves turn yellow/pale and the plant weakens because it cannot photosynthesize without light.

**Model response:**

~~~text
If you leave the plant in a dark cupboard for a week, it will likely produce a few leaves. The leaves will be a good source of nutrients and oxygen, and they will also help to keep the plant healthy and vibrant. Additionally, the leaves will be a good source of water and will help to keep the plant hydrated.
~~~

**Failure reasons:** factual coverage 0.00; reasoning coverage 0.00

## Capabilities, limitations, and honest assessment

- Strongest domains by accuracy/mean score: Conversational ability, Scientific reasoning, Uncertainty and hallucination resistance.
- Weakest domains by accuracy/mean score: Coding and programming, Mathematics, Logical reasoning.
- The model received full credit on 31 of 100 evaluated questions; its mean item score was 42.8%.
- Rubric scores and exact-match accuracy are reported separately. Subjective domains are evaluated by deterministic keyword rubrics, so they are approximate and must not be read as human ground truth.
- The model is a 114M-parameter decoder-only model after pretraining and SFT only (no DPO or RL). Its evaluated capabilities are therefore limited, even where individual answers succeed.
- No score was inflated or adjusted manually. Every item in the benchmark was attempted, and infrastructure failures are reported separately if any occurred.

## Limitations and contamination note

- Contamination cannot be ruled out: the pretraining and SFT corpora were not independently checked against every item. Items were hand-written for this benchmark rather than copied from standard test sets, which reduces but does not eliminate overlap.
- Subjective domains use deterministic lexical rubrics, not a human panel or an LLM judge. Paraphrases can be missed and keyword mentions can be over-credited; rubric scores are not objective ground truth.
- The model has no native system-role token in its chat template, so the fixed system prompt is embedded at the start of the first user turn for every item.
- The code sandbox blocks unsafe imports/names and runs each response in an isolated subprocess with an 8-second timeout, but it is not a full OS security sandbox.
- Latency and tokens/s are single-run measurements on one local RTX 5060 Laptop GPU with batch size 1, fp16 weights, and fixed per-question seeds. They do not include checkpoint loading time.
- One sample per question at temperature 0.1 was collected; different seeds or sampling settings could change individual answers.

## Recommendations for the next training stage

- Add more SFT examples for the weakest domains before starting DPO or RL.
- Train explicit abstention/uncertainty examples and false-premise correction examples.
- Add chain-of-thought and unit-test-verified coding traces; current coding scores depend on exact executable behavior.
- Improve instruction-following coverage with format, length, and negative-constraint examples.
- Evaluate DPO/RL candidates with the same 100 items plus a larger human-reviewed rubric set, not only keyword heuristics.

## Artifacts

- `benchmark.jsonl` — 100 questions with expected answers/scoring criteria.
- `results.jsonl` — raw responses, token/latency data, and per-item scoring details.
- `evaluation_summary.json` — aggregated metrics and dashboard data.
- `evaluation_report.md` — this report.
- `domain_scores.csv` — scores for all 10 domains.
