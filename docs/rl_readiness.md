# RL / Preference Readiness Plan

RL is **not** run in the Ticker-v0 base release. Only interfaces, schema, and
guardrails are prepared.

## Prepared Interfaces

- `src/ticker/rl/preference.py` — versioned preference-pair schema:
  - `id` (unique string)
  - `prompt` (system/user messages; must end with a user turn, no assistant turn)
  - `chosen` and `rejected` assistant responses (must differ)
  - `split` in `{train, validation, test}`
  - `provenance` with at least `source` and `license`
  - optional `reward_metadata` (verifier scores, timestamps, audit status)
  - deterministic split helper `assign_preference_split`
  - duplicate-id rejection and validation on write/load.
- `src/ticker/rl/logprobs.py` — token-level log-probability scoring using the
  same canonical chat template and assistant-only end-turn convention as SFT
  and inference (`response_token_logprobs`, `sequence_logprob`).
- Chat template rendering is shared through `ticker.tokenizer.chat` so SFT,
  evaluation, and RL cannot drift.

## Safe Future Experiment Plan

1. Use only an audited preference corpus with documented licenses, provenance,
   and decontamination against evaluation benchmarks.
2. Start from the immutable SFT checkpoint; keep base/SFT checkpoints and hashes
   recorded.
3. Prefer verifiable outcomes (deterministic math/code checkers) or
   human-validated preference pairs over unverified synthetic labels.
4. Run a manual audit sample comparing automated and human judgments, checking
   for reward hacking, verbosity bias, answer-format shortcuts, and distribution
   shift.
5. Train a small DPO experiment with held-out evaluation for general language,
   math, code, and instruction following; report gains and regressions
   separately, with seed/variance estimates.
6. Reject any candidate that degrades held-out SFT/pretraining metrics or
   increases unsafe/repetitive behavior without compensating gains.

Potential objective: Direct Preference Optimization (DPO, Rafailov et al.
2023) on chosen/rejected pairs using the frozen SFT reference model log-probs.
Do not claim RL alignment until independent evaluation is complete.
