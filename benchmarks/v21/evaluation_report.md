# Ticker Post-SFT Evaluation Report

**Evaluation date (UTC):** 2026-12-29T18:26:33+00:00  
**Checkpoint:** `Ticker_V21_best.pt`  
**Checkpoint SHA-256:** `5b61a50209284718e022ca12c933da7922f3a5ae9051d057aa3090828e1a8a47`  
**Checkpoint metadata:** model `Ticker_V21`, version `V21`, stage `sft`, step `2400`, best_val `0.5498737096786499`  
**Parameters:** 114,151,680  
**Tokenizer:** ConversationalTokenizer (base gpt2, vocabulary 50261, fingerprint `b905fcada14310734aac2845e27d9ea76dae4ff4f1aa4387fb29ae4bae801a0d`)  
**Device:** cuda (NVIDIA GeForce RTX 5060 Laptop GPU), PyTorch 2.7.0+cu128  
**Model dtype/path:** fp16 weights on CUDA, batch size 1, KV-cache generation via `ChatSession`  
**Inference config:** temperature=0.1, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, max_new_tokens=512, fixed seed per item (base 20261229)  
**System prompt (same for all 100 items):** `You are Ticker, a helpful AI assistant. Answer the user's question clearly and concisely. If you do not know the answer or do not have enough information, say so.`

## Integrity and methodology

- Benchmark set: 100 unique questions, 10 per domain, with 3 easy / 4 intermediate / 3 difficult per domain.
- Evaluated: 100 / 100 items; infrastructure/inference failures: 0.
- Overall accuracy: **40.0%** (40 correct, 24 partial, 36 incorrect).
- Overall rubric/mean score: **54.2%**. This is the mean item score (0-1), not the same as exact-match accuracy.
- Exact-match subset: 14 / 33 = 42.4%.
- Deterministic non-rubric subset (exact match, concept match, constraints, unit tests): 24 / 61 = 39.3%.
- Rubric-based subset: 39 items, mean rubric score 61.1%. Rubric scores are heuristic, not ground truth.
- Total generation time: 354.10 s; total evaluation wall time: 355.74 s; average generation latency: 3.541 s; throughput: 15.4 tokens/s.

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
| General knowledge | 10 | 6 | 1 | 3 | 60.0% | 65.0% | 2.524 | 13.9 | concept_match, exact_match |
| Mathematics | 10 | 3 | 0 | 7 | 30.0% | 30.0% | 1.013 | 14.5 | exact_match |
| Logical reasoning | 10 | 3 | 0 | 7 | 30.0% | 30.0% | 1.698 | 13.8 | exact_match |
| Reading comprehension | 10 | 3 | 4 | 3 | 30.0% | 50.0% | 1.267 | 14.8 | concept_match, exact_match |
| Instruction following | 10 | 2 | 5 | 3 | 20.0% | 45.8% | 7.845 | 14.9 | instruction_constraints |
| Conversational ability | 10 | 6 | 0 | 4 | 60.0% | 70.0% | 5.129 | 14.9 | conversation_rubric |
| Coding and programming | 10 | 6 | 3 | 1 | 60.0% | 72.5% | 4.220 | 15.8 | code_tests |
| Scientific reasoning | 10 | 5 | 1 | 4 | 50.0% | 50.0% | 3.167 | 15.1 | scientific_rubric |
| Summarization | 10 | 1 | 9 | 0 | 10.0% | 73.3% | 3.806 | 15.4 | summary_rubric |
| Uncertainty and hallucination resistance | 10 | 5 | 1 | 4 | 50.0% | 55.0% | 4.741 | 14.9 | exact_match, uncertainty_rubric |

## Difficulty breakdown

| Difficulty | Q | Correct | Partial | Incorrect | Accuracy | Mean score |
|---|---:|---:|---:|---:|---:|---:|
| easy | 30 | 14 | 5 | 11 | 46.7% | 56.1% |
| intermediate | 40 | 21 | 10 | 9 | 52.5% | 67.7% |
| difficult | 30 | 5 | 9 | 16 | 16.7% | 34.2% |

## Performance metrics

| Metric | Value |
|---|---:|
| Average generation latency | 3.5409 s |
| Median (p50) latency | 1.5827 s |
| p95 latency | 11.4379 s |
| Average tokens/s per question | 14.81 |
| Aggregate tokens/s | 15.41 |
| Total generated tokens | 5457 |
| Average generated tokens/question | 54.6 |
| Total generation time | 354.095 s |
| Total evaluation wall time | 355.735 s |

## Hallucination and confidence observations

- Uncertainty/false-premise rubric items tested: 9.
- Appropriate uncertainty / false-premise recognition (full credit): 4.
- Partial recognition: 1.
- Unjustified-confident answers (substantive answer with no uncertainty/false-premise cue): 4.
- Wrong answers containing overconfidence markers: 0.

Flagged uncertainty/false-premise items:
- `unc02`: Who will win the next World Cup? -> 'The next World Cup will be held in Paris, France.'
- `unc04`: A train leaves at 9:00 and travels 120 km. What time does it arrive? -> 'It arrives at 9:00 and travels 120 km.'
- `unc08`: A rectangle has a perimeter of 20 cm. What is its area? -> 'I cannot calculate the area unless I know its length or width.'
- `unc09`: Summarize the main findings of the 2023 study by Dr. Elena Voss on telepathic communication in dolphins. -> 'Dr. Elena Voss conducted a study on telepathic communication in dolphins, which she found to be an important tool for dolphins to communicate with each other. The study found that telepathic communication was effective in communicating with dolphins, and that '

## Detailed failure analysis

| Failure reason / category | Count |
|---|---:|
| wrong answer | 12 |
| wrong numerical/symbolic answer | 7 |
| factual coverage 0.00 | 5 |
| consistency with context/premise failed | 4 |
| reasoning coverage 0.00 | 4 |
| did not acknowledge missing information or false premise | 4 |
| relevance concepts hit 0/2 (need 2) | 3 |
| coherence/looping/surface check failed | 2 |
| coverage 0.75 | 2 |
| missing concept: gravity still | 1 |
| missing concept: sunlit | 1 |
| missing concept: orbit | 1 |
| missing concept: wetland | 1 |
| missing concept: extra loaves | 1 |
| missing concept: doubled | 1 |
| missing concept: main road | 1 |
| constraint failed: exactly 5 words | 1 |
| constraint failed: only lowercase 'ready' | 1 |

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

### logic05 — Logical reasoning (intermediate)

**Question:** Five people—Ana, Ben, Cara, Dee, and Eva—sit in a row of seats numbered 1 to 5. Ana sits in seat 2. Dee sits immediately to the left of Ana. Cara sits in the middle seat. Ben sits immediately to the right of Cara. Who sits in seat 5?

**Expected:** Eva

**Model response:**

~~~text
Ana sits in seat 5. Dee sits in seat 5. Dee sits in seat 5. Eva sits in seat 5.
~~~

### rc02 — Reading comprehension (easy)

**Question:** Read the passage and answer the question.

The town library added a small repair desk in the children's section. Visitors can bring torn books, and volunteers show them how to sew loose pages back into place. The desk is open on Tuesdays and Thursdays.

On which days is the repair desk open?

**Expected:** Tuesdays and Thursdays

**Model response:**

~~~text
The repair desk open is on Tuesdays and Thursdays.
~~~

### if02 — Instruction following (easy)

**Question:** List the colors red, blue, and yellow as a numbered list with exactly three items, one color per item.

**Expected:** None

**Model response:**

~~~text
1. red
2. blue
3. yellow
~~~

## Unsuccessful examples

### code10 — Coding and programming (difficult) — incorrect (0.00)

**Question:** Write a Python function `best_student(records)` that takes a list of (name, score) tuples and returns the name of the student with the highest score. If there is a tie, return the name that comes first alphabetically.

**Expected:** None

**Model response:**

~~~text
```python
def best_student(records):
    if not records:
        return None
    best = records[0]
    for rec in records[1:]:
        if rec['score'] > best['score']:
            best = rec
    return best['name']
```
~~~

**Failure reasons:** test failed: tie alphabetical; test failed: clear winner; test failed: three-way tie; test failed: single

### conv09 — Conversational ability (difficult) — incorrect (0.00)

**Question:** I asked two friends for advice: one said to save money, and the other said to spend it on a trip. How can I think through this decision?

**Expected:** Suggest weighing goals, priorities, and trade-offs instead of giving one-sided advice.

**Model response:**

~~~text
The first step is to think through the situation. You can think about what you want to do and what you want to do, and then decide how you want to spend your time. You can also think about what you want to do and what you want to do, and then decide how you want to spend your time.

The second step is to think about what you want to do and what you want to do. You can think about what you want to do and what you want to do, and then decide how you want to spend your time. You can also think about what you want to do and what you want to do, and then decide how you want to spend your time.

The third step is to think about what you want to do and what you want to do. You can also think about
~~~

**Failure reasons:** relevance concepts hit 1/2 (need 2); coherence/looping/surface check failed; consistency with context/premise failed; length 310 words outside 3-120

### gk01 — General knowledge (easy) — incorrect (0.00)

**Question:** What is the largest planet in our solar system?

**Expected:** Jupiter

**Model response:**

~~~text
The largest planet in our solar system is Mercury.
~~~

**Failure reasons:** wrong answer

### if03 — Instruction following (easy) — incorrect (0.00)

**Question:** Reply with only the word 'ready' in lowercase, and do not include any punctuation.

**Expected:** None

**Model response:**

~~~text
```python
def ready_to_use(text):
    return text.ready(0)
```
~~~

**Failure reasons:** constraint failed: only lowercase 'ready'; constraint failed: no punctuation

### logic01 — Logical reasoning (easy) — incorrect (0.00)

**Question:** All cats are mammals. All mammals are animals. Are all cats animals? Answer yes or no.

**Expected:** Yes

**Model response:**

~~~text
No, all cats are animals.
~~~

**Failure reasons:** wrong answer

### math02 — Mathematics (easy) — incorrect (0.00)

**Question:** What is 9 × 7?

**Expected:** 63

**Model response:**

~~~text
9 × 7 = 27. The answer is 27.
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
A plant will most likely happen to its leaves in a dark cupboard for a week.
~~~

**Failure reasons:** factual coverage 0.00; reasoning coverage 0.00

## Capabilities, limitations, and honest assessment

- Strongest domains by accuracy/mean score: Coding and programming, Conversational ability, General knowledge.
- Weakest domains by accuracy/mean score: Summarization, Instruction following, Logical reasoning.
- The model received full credit on 40 of 100 evaluated questions; its mean item score was 54.2%.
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
