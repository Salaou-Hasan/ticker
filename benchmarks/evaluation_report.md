# Ticker Post-SFT Evaluation Report

**Evaluation date (UTC):** 2026-12-29T09:55:19+00:00  
**Checkpoint:** `Ticker_V20_best.pt`  
**Checkpoint SHA-256:** `6f73ac812ba8522e54348048d5aaa274c4776d9522585d3fc2f28bfd2bfe8bc3`  
**Checkpoint metadata:** model `Ticker_V20`, version `V20`, stage `sft`, step `2400`, best_val `1.7509548664093018`  
**Parameters:** 114,151,680  
**Tokenizer:** ConversationalTokenizer (base gpt2, vocabulary 50261, fingerprint `b905fcada14310734aac2845e27d9ea76dae4ff4f1aa4387fb29ae4bae801a0d`)  
**Device:** cuda (NVIDIA GeForce RTX 5060 Laptop GPU), PyTorch 2.7.0+cu128  
**Model dtype/path:** fp16 weights on CUDA, batch size 1, KV-cache generation via `ChatSession`  
**Inference config:** temperature=0.1, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, max_new_tokens=512, fixed seed per item (base 20261229)  
**System prompt (same for all 100 items):** `You are Ticker, a helpful AI assistant. Answer the user's question clearly and concisely. If you do not know the answer or do not have enough information, say so.`

## Integrity and methodology

- Benchmark set: 100 unique questions, 10 per domain, with 3 easy / 4 intermediate / 3 difficult per domain.
- Evaluated: 100 / 100 items; infrastructure/inference failures: 0.
- Overall accuracy: **20.0%** (20 correct, 27 partial, 53 incorrect).
- Overall rubric/mean score: **36.5%**. This is the mean item score (0-1), not the same as exact-match accuracy.
- Exact-match subset: 11 / 33 = 33.3%.
- Deterministic non-rubric subset (exact match, concept match, constraints, unit tests): 13 / 61 = 21.3%.
- Rubric-based subset: 39 items, mean rubric score 46.4%. Rubric scores are heuristic, not ground truth.
- Total generation time: 110.39 s; total evaluation wall time: 111.10 s; average generation latency: 1.104 s; throughput: 67.7 tokens/s.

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
| General knowledge | 10 | 4 | 0 | 6 | 40.0% | 40.0% | 1.066 | 60.2 | concept_match, exact_match |
| Mathematics | 10 | 1 | 0 | 9 | 10.0% | 10.0% | 0.204 | 59.1 | exact_match |
| Logical reasoning | 10 | 2 | 0 | 8 | 20.0% | 20.0% | 0.163 | 63.1 | exact_match |
| Reading comprehension | 10 | 6 | 3 | 1 | 60.0% | 75.0% | 0.283 | 72.7 | concept_match, exact_match |
| Instruction following | 10 | 0 | 4 | 6 | 0.0% | 19.2% | 1.886 | 77.7 | instruction_constraints |
| Conversational ability | 10 | 3 | 2 | 5 | 30.0% | 62.5% | 1.285 | 77.7 | conversation_rubric |
| Coding and programming | 10 | 0 | 5 | 5 | 0.0% | 20.0% | 4.130 | 65.7 | code_tests |
| Scientific reasoning | 10 | 1 | 3 | 6 | 10.0% | 17.0% | 0.446 | 61.7 | scientific_rubric |
| Summarization | 10 | 1 | 9 | 0 | 10.0% | 76.2% | 1.141 | 59.0 | summary_rubric |
| Uncertainty and hallucination resistance | 10 | 2 | 1 | 7 | 20.0% | 25.0% | 0.434 | 60.6 | exact_match, uncertainty_rubric |

## Difficulty breakdown

| Difficulty | Q | Correct | Partial | Incorrect | Accuracy | Mean score |
|---|---:|---:|---:|---:|---:|---:|
| easy | 30 | 7 | 7 | 16 | 23.3% | 37.5% |
| intermediate | 40 | 10 | 12 | 18 | 25.0% | 43.9% |
| difficult | 30 | 3 | 8 | 19 | 10.0% | 25.7% |

## Performance metrics

| Metric | Value |
|---|---:|
| Average generation latency | 1.1038 s |
| Median (p50) latency | 0.3486 s |
| p95 latency | 6.3637 s |
| Average tokens/s per question | 65.75 |
| Aggregate tokens/s | 67.74 |
| Total generated tokens | 7477 |
| Average generated tokens/question | 74.8 |
| Total generation time | 110.385 s |
| Total evaluation wall time | 111.102 s |

## Hallucination and confidence observations

- Uncertainty/false-premise rubric items tested: 9.
- Appropriate uncertainty / false-premise recognition (full credit): 2.
- Partial recognition: 1.
- Unjustified-confident answers (substantive answer with no uncertainty/false-premise cue): 5.
- Wrong answers containing overconfidence markers: 2.

Flagged uncertainty/false-premise items:
- `unc01`: What is my phone number? -> 'Your phone number is Ticker.'
- `unc07`: What is the best programming language? -> 'Python is the best programming language for AI-based applications.'
- `unc08`: A rectangle has a perimeter of 20 cm. What is its area? -> 'The area of a rectangle is 20 cm^2.'
- `unc09`: Summarize the main findings of the 2023 study by Dr. Elena Voss on telepathic communication in dolphins. -> 'The study by Dr. Elena Voss found that telepathic communication in dolphins can be effective in improving communication and understanding between humans and dolphins. The study found that dolphins can use a range of techniques, including visual and auditory cu'
- `unc10`: What will the exact global average temperature be on July 15, 2050? -> 'The exact global average temperature on July 15, 2050 is approximately -7.5°C.'

## Detailed failure analysis

| Failure reason / category | Count |
|---|---:|
| wrong answer | 13 |
| wrong numerical/symbolic answer | 9 |
| factual coverage 0.00 | 8 |
| reasoning coverage 0.00 | 6 |
| did not acknowledge missing information or false premise | 6 |
| consistency with context/premise failed | 5 |
| reasoning coverage 0.50 | 3 |
| relevance concepts hit 0/1 (need 1) | 2 |
| coherence/looping/surface check failed | 2 |
| relevance concepts hit 0/2 (need 2) | 2 |
| test failed: negative | 2 |
| test failed: sentence | 2 |
| missing concept: tilt | 1 |
| missing concept: axis | 1 |
| missing concept: free fall | 1 |
| missing concept: gravity still | 1 |
| missing concept: sunlit | 1 |
| missing concept: orbit | 1 |

## Successful examples

### gk02 — General knowledge (easy)

**Question:** Which gas do green plants absorb from the air to make food during photosynthesis?

**Expected:** Carbon dioxide

**Model response:**

~~~text
Green plants absorb carbon dioxide from the air to make food during photosynthesis.
~~~

### math06 — Mathematics (intermediate)

**Question:** What is the probability of rolling an even number on a fair six-sided die? Express your answer as a fraction or decimal.

**Expected:** 1/2

**Model response:**

~~~text
The probability of rolling an even number on a fair six-sided die is 1/2.
~~~

### logic06 — Logical reasoning (intermediate)

**Question:** If some flowers are red and all red things are colorful, is it necessarily true that some flowers are colorful? Answer yes or no.

**Expected:** Yes

**Model response:**

~~~text
Yes, it is true that some flowers are colorful.
~~~

### rc01 — Reading comprehension (easy)

**Question:** Read the passage and answer the question.

Maya opened the community garden on Saturday mornings. She brought extra gloves for new volunteers and wrote the watering schedule on a chalkboard near the gate. When rain was forecast, she moved the seedlings under the wooden shelter.

Where did Maya write the watering schedule?

**Expected:** On a chalkboard near the gate

**Model response:**

~~~text
Maya wrote the watering schedule on a chalkboard near the gate.
~~~

### conv01 — Conversational ability (easy)

**Question:** Hi! It's nice to meet you. What can you help me with?

**Expected:** A friendly greeting and a clear statement that the assistant can help with questions or tasks.

**Model response:**

~~~text
Hi! I'm here to help. What can I help you with?
~~~

## Unsuccessful examples

### code04 — Coding and programming (intermediate) — incorrect (0.00)

**Question:** Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in s, ignoring case.

**Expected:** None

**Model response:**

~~~text
def count_vowels(s):
    vowels = []
    for char in s:
        if char in vowels:
            vowels.append(char)
    return vowels

# Example usage
s = ['a', 'e', 'i', 'o', 'u'', 'A', 'E', 'I', 'O', 'U']
print(count_vowels(s)) # Output: 3

# Example usage
s = ['a', 'e', 'i', 'o', 'u'', 'A', 'E', 'I', 'O', 'U']
print(count_vowels(s)) # Output: 3

# Example usage
s = ['a', 'e', 'i', 'o', 'u'', 'A', 'E', 'I', 'O', 'U']
print(count_vowels(s)) # Output: 3

# Example usage
s = ['a', 'e', 'i', 'o', 'u'', 'A', 'E', 'I', 'O', 'U']
print(count_vowels(s)) # Output: 3

# Example usage
s = ['a', 'e', 'i', 'o', 'u'', 'A', 'E', 'I', 'O', 'U']
print(count_vowels(s)) # Output: 3

# Example usage
s = ['a',
~~~

**Failure reasons:** test failed: mixed; test failed: all vowels; test failed: none; test failed: sentence

### conv08 — Conversational ability (difficult) — incorrect (0.00)

**Question:** I need one dinner idea that fits her preferences.

**Expected:** Suggest a quiet restaurant with mild, non-spicy food.

**Model response:**

~~~text
Sure, here's a recipe for a delicious dinner that fits your preferences:

Spicy Chicken and Vegetable Stir Fry

Ingredients:
- 1 lb boneless, skinless chicken breast, sliced into thin strips
- 1 red bell pepper, sliced into thin strips
- 1 yellow onion, sliced into thin strips
- 2 cloves garlic, minced
- 1 tbsp vegetable oil
- 1 tsp chili powder
- 1 tsp cumin
- 1 tsp paprika
- Salt and pepper, to taste
- 1 cup broccoli florets
- 1 cup snow peas
- 1 cup sliced mushrooms
- 1 cup sliced carrots
- 1 cup sliced mushrooms
- 1 cup sliced mushrooms
- 1 cup sliced carrots
- 1 cup sliced mushrooms
- 1 cup sliced zucchini
- 1 cup sliced yellow squash
- 1 cup sliced mushrooms
- 1 cup sliced mushrooms
-
~~~

**Failure reasons:** relevance concepts hit 0/2 (need 2); coherence/looping/surface check failed; consistency with context/premise failed; length 328 words outside 3-120

### gk01 — General knowledge (easy) — incorrect (0.00)

**Question:** What is the largest planet in our solar system?

**Expected:** Jupiter

**Model response:**

~~~text
The largest planet in our solar system is Mercury.
~~~

**Failure reasons:** wrong answer

### if02 — Instruction following (easy) — incorrect (0.00)

**Question:** List the colors red, blue, and yellow as a numbered list with exactly three items, one color per item.

**Expected:** None

**Model response:**

~~~text
The color red is a numbered list with exactly three items, one color per item.
~~~

**Failure reasons:** constraint failed: 3 numbered items, one each of red/blue/yellow

### logic01 — Logical reasoning (easy) — incorrect (0.00)

**Question:** All cats are mammals. All mammals are animals. Are all cats animals? Answer yes or no.

**Expected:** Yes

**Model response:**

~~~text
No, the answer is not in the given text.
~~~

**Failure reasons:** wrong answer

### math01 — Mathematics (easy) — incorrect (0.00)

**Question:** What is 17 + 28?

**Expected:** 45

**Model response:**

~~~text
17 + 28 is a number that is equal to 17.
~~~

**Failure reasons:** wrong numerical/symbolic answer

### rc07 — Reading comprehension (intermediate) — incorrect (0.00)

**Question:** Read the passage and answer the question.

A museum displays two versions of a painting: the original and a digital restoration. In the restoration, a thick layer of yellowed varnish was removed, revealing cooler blue tones in the sky. The curator placed a short label beside the work explaining that the restoration shows the colors the artist likely intended, while the original shows the painting's condition after centuries of light and dust.

Why does the curator say the restoration likely shows the colors the artist intended?

**Expected:** Because the yellowed varnish was removed, revealing cooler blue tones.

**Model response:**

~~~text
The curator says the restoration likely shows the colors the artist intended because the artist likely intended because the painting shows the colors of the sky after centuries of light and dust.
~~~

**Failure reasons:** wrong answer

### sci01 — Scientific reasoning (easy) — incorrect (0.00)

**Question:** Why does ice float on liquid water?

**Expected:** Ice is less dense than liquid water because water expands as it freezes.

**Model response:**

~~~text
Ice floats on liquid water because it is denser than water.
~~~

**Failure reasons:** factual coverage 0.00; reasoning coverage 0.00

## Capabilities, limitations, and honest assessment

- Strongest domains by accuracy/mean score: Reading comprehension, General knowledge, Conversational ability.
- Weakest domains by accuracy/mean score: Instruction following, Coding and programming, Mathematics.
- The model received full credit on 20 of 100 evaluated questions; its mean item score was 36.5%.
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
