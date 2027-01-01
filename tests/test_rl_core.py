import torch

import config
import grpo_losses
import rl_rewards
import targeted_verify
from rl_prompts import build_rl_prompt_bank, sample_prompts


def test_rl_config_defaults_are_opt_in_and_use_v22b():
    assert config.RL_RECIPE == "grpo_v1"
    assert config.RL_VERSION == "V23"
    assert config.RL_INIT_FILE == "Ticker_V22b_best.pt"
    assert config.RL_GROUP_SIZE == 4
    assert config.RL_PROMPTS_PER_STEP == 4
    assert 0.0 < config.RL_KL_COEF < 0.1
    assert 0.0 < config.RL_PPO_CLIP < 0.5
    assert config.RL_REWARD_PENALTY_CAP == 0.40
    assert set(config.RL_PROMPT_CATEGORIES) == {
        "coding_programming", "mathematics", "logical_reasoning", "instruction_following"
    }


def test_group_advantages_standardizes_and_skips_zero_variance():
    adv = rl_rewards.group_advantages([0.0, 1.0])
    assert adv is not None
    assert abs(adv[0] + 1.0) < 1e-5
    assert abs(adv[1] - 1.0) < 1e-5
    assert rl_rewards.group_advantages([0.7, 0.7, 0.7]) is None
    assert rl_rewards.group_advantages([]) == []


def test_repetition_penalty_is_graded_and_capped():
    normal = (
        "The quick brown fox jumps over the lazy dog while the children watch "
        "from the old wooden bridge near the quiet river."
    )
    normal_metrics = rl_rewards.compute_repetition_metrics(normal, "general_knowledge")
    assert normal_metrics["rep4"] == 0.0
    assert rl_rewards.repetition_penalty(normal_metrics) < 0.05

    repetitive = "The answer is clear and correct. " * 12
    rep_metrics = rl_rewards.compute_repetition_metrics(repetitive, "mathematics")
    assert rep_metrics["rep4"] > 0.5
    assert rep_metrics["word_rep"] > 0.5
    assert rl_rewards.repetition_penalty(rep_metrics) > 0.1

    mild = "The answer is clear. The answer is clear because the answer is clear."
    mild_metrics = rl_rewards.compute_repetition_metrics(mild, "mathematics")
    assert rl_rewards.repetition_penalty(mild_metrics) > 0.0

    worst = {
        "rep4": 1.0, "rep3": 1.0, "word_rep": 1.0, "content_conc": 1.0,
        "long_loop_flag": 1.0, "truncated": 1.0,
    }
    assert rl_rewards.repetition_penalty(worst) == config.RL_REWARD_PENALTY_CAP
    shaped = rl_rewards.shape_reward(1.0, worst)
    assert shaped["reward_verify"] == 1.0
    assert shaped["rep_penalty"] == 0.40
    assert abs(shaped["reward_total"] - 0.60) < 1e-9


def test_short_answer_concentration_ignores_code():
    short = "yes yes yes yes yes"
    metrics = rl_rewards.compute_repetition_metrics(short, "general_knowledge")
    assert metrics["content_conc"] > 0.9

    code = """```python
def f(x):
    if x:
        return x
    return 0
```"""
    code_metrics = rl_rewards.compute_repetition_metrics(code, "coding_programming")
    assert code_metrics["is_code"] is True
    assert code_metrics["content_conc"] == 0.0
    # Braces/indentation are not tokenized as content repetition, and ordinary
    # identifier reuse does not count as duplicated code lines.
    assert code_metrics["rep4"] == 0.0
    assert code_metrics["word_rep"] == 0.0


def test_coding_verifier_returns_partial_credit():
    meta = {
        "function_name": "factorial",
        "tests": [
            {"args": [0], "expected": 1},
            {"args": [1], "expected": 1},
            {"args": [5], "expected": 120},
            {"args": [7], "expected": 5040},
        ],
    }
    correct = [{"role": "user", "content": "factorial"}, {"role": "assistant", "content": """```python
def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
```"""}]
    score, passed, total = targeted_verify.coding_programming_score(correct, meta)
    assert (score, passed, total) == (1.0, 4, 4)
    assert targeted_verify.verify_example("coding_programming", correct, meta)

    partial = [{"role": "user", "content": "factorial"}, {"role": "assistant", "content": """```python
def factorial(n):
    return 1
```"""}]
    score, passed, total = targeted_verify.coding_programming_score(partial, meta)
    assert total == 4
    assert passed == 2
    assert abs(score - 0.5) < 1e-9
    assert not targeted_verify.verify_example("coding_programming", partial, meta)

    broken = [{"role": "user", "content": "factorial"}, {"role": "assistant", "content": "def factorial(n):\n    return n * 2"}]
    score, passed, total = targeted_verify.coding_programming_score(broken, meta)
    assert score == 0.0 and passed == 0 and total == 4


def test_rl_prompt_bank_is_decontaminated_and_split_by_family():
    bank = build_rl_prompt_bank(seed=1234, per_category=25)
    assert len(bank) >= 80
    ids = [p["id"] for p in bank]
    assert len(ids) == len(set(ids))

    train = [p for p in bank if p["split"] == "train"]
    evals = [p for p in bank if p["split"] == "eval"]
    assert train and evals

    train_families = {(p["category"], p["family"]) for p in train}
    eval_families = {(p["category"], p["family"]) for p in evals}
    assert train_families.isdisjoint(eval_families)

    for p in bank:
        assert p["messages"]
        assert p["messages"][-1]["role"] == "user"
        assert p["reference_answer"]
        assert p["max_new_tokens"] in (256, 384)
        if p["category"] == "coding_programming":
            assert p["max_new_tokens"] == 384

    batch = sample_prompts(bank, 4, split="train")
    assert len(batch) == 4
    assert all(p["split"] == "train" for p in batch)


def test_grpo_losses_mask_clipping_and_kl():
    new = torch.tensor([[0.0, 0.0]])
    old = torch.tensor([[0.0, 0.0]])
    mask = torch.tensor([[0.0, 1.0]])
    adv = torch.tensor([1.0])

    loss = grpo_losses.clipped_policy_loss(new, old, adv, mask, clip=0.2)
    assert torch.isfinite(loss)
    assert abs(loss.item() + 1.0) < 1e-5

    # A large positive ratio is clipped for a positive advantage.
    new_high = torch.tensor([[0.0, 1.0]])  # exp(1) > 1.2
    clipped_loss = grpo_losses.clipped_policy_loss(new_high, old, adv, mask, clip=0.2)
    assert abs(clipped_loss.item() + 1.2) < 1e-4

    kl_zero = grpo_losses.approximate_kl(new, old, mask)
    assert abs(kl_zero.item()) < 1e-6
    ref = torch.tensor([[0.0, -1.0]])
    kl_positive = grpo_losses.approximate_kl(new, ref, mask)
    assert kl_positive.item() > 0.0

    logits = torch.randn(1, 4, 32)
    token_ids = torch.randint(0, 32, (1, 4))
    logp = grpo_losses.sequence_token_logprobs(logits, token_ids)
    assert logp.shape == (1, 3)
    entropy = grpo_losses.entropy_from_logits(logits, torch.ones(1, 4))
    assert entropy.item() > 0.0
