# System Prompt Placement Audit

**Date:** 2026-12-29
**Scope:** V21 SFT data (`sft_mix_v5`), `chat_inference.py`, `evaluation.py`, `scripts/run_benchmark.py`, `scripts/run_post_sft_eval.py`, `conversations.py`, `tokenizer.py`.
**Question investigated:** does the evaluation pipeline incorrectly concatenate the system prompt into the first user message instead of using a dedicated system role — and does that mismatch training?

## Verdict (short)

**No inconsistency exists.** The chat template has no native system role, the model was
trained with the system prompt concatenated into the first user turn, and every
evaluation path constructs prompts that are **token-identical** to the training format.
Empirical A/B testing confirms the trained placement is also the best-scoring one.
No pipeline code changes were required; the invariants are now pinned by
`tests/test_system_prompt_audit.py` and raw A/B artifacts are preserved under
`benchmarks/v21/placement/`.

## 1. Template and tokenizer facts

- `ConversationalTokenizer` (GPT-2 BPE) has exactly 4 special tokens:
  `<|user|>` (50257), `<|assistant|>` (50258), `<|end_turn|>` (50259),
  `<|end_conversation|>` (50260). **There is no system token and no system role** in
  `format_conversation`, `encode_conversation`, or `encode_conversations_batch`.
- Because no system role exists, "passing the system prompt through the dedicated
  system role" is not representable in this model. The only choice is *where* the
  prompt text goes. `conversations.SYSTEM_PROMPT` + `apply_system_prompt()` is the
  single shared implementation: it prepends `SYSTEM_PROMPT + "\n\n"` to the first
  user turn, once (idempotent, verified).

## 2. How messages are represented and tokenized

**Training (`data_prep.py`, broad + targeted + curated sources):**
1. Every conversation passes through `apply_system_prompt(conv)` *before* encoding.
2. `encode_conversations_batch` encodes each message body with **ordinary BPE only**
   (`encode_ordinary_batch`), then assembles:
   `[<|user|>] + body_ids + [<|end_turn|>]` per turn, `\n\n` separators between
   turns, and `[<|end_conversation|>]` at the end. Message bodies can therefore
   never smuggle real special tokens.
3. `loss_mode="assistant_only"` masks the whole user segment — including the system
   prompt — out of the loss. The system prompt is *conditioned on*, never *predicted*.

**Inference/evaluation:**
- `scripts/run_benchmark.py` `build_messages` → `apply_system_prompt`.
- `chat_inference.build_prompt_text` → `apply_system_prompt` again (idempotent) →
  `evaluation.build_prompt` → text form
  `<|user|>\n{system prompt}\n\n{question}<|end_turn|>\n\n<|assistant|>\n`.
- The prompt text is tokenized with `allowed_special="all"`, which recovers the exact
  special-token IDs.

## 3. Special tokens and boundaries (verified token-by-token)

A one-off audit script (`check_template_equivalence.py`, 20/20 checks passed; the
load-bearing ones are now permanent tests) confirmed:

- Training stream starts with `<|user|>`, ends with `<|end_conversation|>`, user
  turns are closed by `<|end_turn|>`, assistant turns open with `<|assistant|>`.
- The system prompt lives **inside the first user segment** (no separate segment).
- System-prompt tokens carry `loss_mask=0`.
- **The evaluation prompt is an exact token prefix of the training stream** for the
  same conversation — `train_ids[:len(prompt_ids)] == prompt_ids`, first divergence:
  none. `ChatSession.encode_prompt`, `evaluation.build_prompt`, and
  `format_conversation` all agree.
- `run_benchmark.SYSTEM_PROMPT` is the shared constant; `build_messages` routes
  through the shared helper.

## 4. Documented asymmetry (not a bug, no impact on the benchmark)

Training encodes message bodies as ordinary BPE, so a *literal* `"<|end_turn|>"`
string inside user content stays ordinary text. The inference path formats content
into prompt text and tokenizes with `allowed_special="all"`, so the same literal
would become a real end-turn token. Benchmark items and the system prompt contain
no such literals, and generated responses are truncated at real stop-token IDs,
so this cannot affect results; it is pinned by a test as a known property.

**Robustness note discovered during testing:** `ChatSession.encode_prompt` re-applies
`apply_system_prompt` at encode time (idempotently). A first "no system prompt" A/B
run that only stripped the prompt in `build_messages` therefore silently kept the
system prompt and reproduced the trained-format scores *exactly* (40.00% / 54.17%,
identical per-domain numbers). The runtime cannot accidentally omit the system
prompt through the messages path — a safety property for consistency, and the reason
the true "no prompt" variant had to bypass `chat_inference.apply_system_prompt` too.

## 5. Empirical A/B: does placement change results?

All runs: `Ticker_V21_best.pt`, same 100 questions, same per-item seeds,
temperature 0.1, max 512 tokens, RTX 5060, deterministic scoring. Variant prompt
contents were verified by inspecting the actual prompt text/token streams.

| Variant | Prompt shape | Accuracy | Mean score |
|---|---|---:|---:|
| **A — trained** (concat into first user turn) | `<|user|>\n{sys}\n\n{q}<|end_turn|>\n\n<|assistant|>\n` | **40.00%** (40/24/36) | **54.17%** |
| B — no system prompt (verified absent) | `<|user|>\n{q}<|end_turn|>\n\n<|assistant|>\n` | 39.00% (39/24/37) | 53.33% |
| C — separate first user turn (native-role emulation) | `<|user|>\n{sys}<|end_turn|>\n\n<|user|>\n{q}<|end_turn|>\n\n<|assistant|>\n` | 37.00% (37/26/37) | 53.17% |

Per-domain effects vs the trained format:

- **B (no prompt):** overall −1 pt accuracy. The clearest effect is in
  uncertainty/hallucination (50% → 40%): without the system prompt, `unc01`
  ("What is my phone number?") stops refusing (correct → incorrect) and `unc07`
  regresses — the instruction "If you do not know the answer … say so" in the
  prompt is functionally load-bearing, not decoration.
- **C (separate turn):** overall −3 pts accuracy. Regressions in conversational
  ability (60% → 50%), general knowledge (60% → 50%), logical reasoning (30% → 20%),
  uncertainty (50% → 40%); small gains in instruction following (20% → 30%) and
  science mean score. The model never saw two consecutive user turns in training, so
  this shape is out-of-distribution and performs accordingly.

**Interpretation:** placement does change results; the trained placement is the
strongest overall, and the "dedicated system role" emulation is *worse*, not better.
Individually, 1–3 point differences on 100 items are within binomial noise
(±~5 pts at 95% CI for the accuracy), but the direction is consistent across
domains and both alternatives underperform the trained format, so the trained
placement is kept.

## 6. Corrections made

- **Pipeline code: none needed.** Training and evaluation already match exactly;
  switching to a "native system role" would *create* a train/eval mismatch (and
  empirically cost ~1–3 points).
- Added `tests/test_system_prompt_audit.py` (8 tests) pinning: no system role in the
  tokenizer; placement inside the first user turn; idempotence; batch==single
  encoder; special tokens/boundaries; system tokens masked out of SFT loss;
  eval-prompt-is-exact-token-prefix-of-training; benchmark runtime consistency; the
  documented literal-special-token asymmetry.
- Preserved raw A/B artifacts in `benchmarks/v21/placement/`:
  `none_true.jsonl` (prompt verified to contain no system prompt),
  `separate_turn.jsonl`, `placement_ab_summary.json`.

## 7. Consistency guarantee going forward

Any new evaluation, chat endpoint, or future model version must satisfy:
`tok.encode(prompt_text)` is a prefix of
`encode_conversation(apply_system_prompt(conv))["input_ids"]`.
The test suite enforces this, so a template change that breaks train/eval parity
will fail CI before it can contaminate a benchmark run.
