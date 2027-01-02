import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ticker.evaluation.diagnostics import run_diagnostics
from ticker.rl.logprobs import response_token_logprobs
from ticker.rl.preference import (
    PreferencePair, assign_preference_split, load_preference_pairs,
    validate_preference_record, write_preference_pairs,
)
from ticker.tokenizer import END_TURN_ID
from ticker.tokenizer.chat import fit_chat_messages, render_chat


class ToyLM(nn.Module):
    def __init__(self, vocab_size=32768, max_seq_len=64):
        super().__init__()
        self.cfg = SimpleNamespace(max_seq_len=max_seq_len, vocab_size=vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, labels=None, return_logits=True):
        b, t = input_ids.shape
        v = self.cfg.vocab_size
        base = torch.arange(v, device=input_ids.device, dtype=torch.float32)
        logits = (-base / 1000.0).view(1, 1, v).expand(b, t, v).clone()
        out = {"logits": logits}
        if labels is not None:
            n_valid = (labels != -100).sum()
            flat_logits = logits.reshape(-1, v)
            flat_labels = labels.reshape(-1)
            if n_valid.item() > 0:
                loss_sum = torch.nn.functional.cross_entropy(
                    flat_logits, flat_labels, ignore_index=-100, reduction="sum")
            else:
                loss_sum = flat_logits.sum() * 0.0
            out["loss_sum"] = loss_sum
            out["loss"] = loss_sum / n_valid.clamp_min(1)
            out["n_tokens"] = n_valid.float()
        return out


def test_fit_chat_messages_preserves_boundaries():
    tok = SimpleNamespace(encode=lambda s: list(range(len(s))))
    # Approximate 1 token per char to exercise the budget logic without tokenizer fixtures.
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    full = fit_chat_messages(tok, msgs, 200)
    assert full == msgs
    trimmed = fit_chat_messages(tok, msgs, len(render_chat([msgs[0], msgs[-1]], add_generation_prompt=True)) + 2)
    assert trimmed is not None
    assert trimmed[0]["role"] == "system" and trimmed[-1]["content"] == "u2"
    assert all(m["content"] != "u1" for m in trimmed)
    assert fit_chat_messages(tok, msgs, 1) is None


def test_preference_schema_roundtrip(tmp_path):
    raw = {
        "id": "pair-1",
        "prompt": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        "chosen": "4",
        "rejected": "5",
        "split": "train",
        "provenance": {"source": "unit-test", "license": "CC0-1.0"},
        "reward_metadata": {"verified": True},
    }
    pair = validate_preference_record(raw)
    assert pair.chosen == "4" and pair.rejected == "5"
    path = tmp_path / "prefs.jsonl"
    assert write_preference_pairs([pair], path) == 1
    loaded = load_preference_pairs(path)
    assert len(loaded) == 1 and loaded[0].id == pair.id
    assert assign_preference_split("x") in {"train", "validation", "test"}
    with pytest.raises(ValueError):
        validate_preference_record({**raw, "chosen": "5"})
    with pytest.raises(ValueError):
        validate_preference_record({**raw, "prompt": [{"role": "assistant", "content": "x"}]})
    with pytest.raises(ValueError):
        validate_preference_record({**raw, "provenance": {}})


def test_response_token_logprobs_next_token_alignment(trained_tokenizer):
    model = ToyLM()
    msgs = [{"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"}]
    res = response_token_logprobs(model, trained_tokenizer, msgs, "Hello", device="cpu")
    assert res["response_ids"][-1] == END_TURN_ID
    assert len(res["token_logprobs"]) == len(res["response_ids"])
    assert res["sum_logprob"] == pytest.approx(sum(res["token_logprobs"]))
    # Check one position manually against the toy logits.
    prompt_ids = trained_tokenizer.encode(render_chat(msgs, add_generation_prompt=True))
    ids = prompt_ids + res["response_ids"]
    t = len(prompt_ids) - 1
    logprobs = torch.log_softmax(torch.tensor([-i / 1000.0 for i in range(32768)]), dim=-1)
    assert res["token_logprobs"][0] == pytest.approx(float(logprobs[ids[len(prompt_ids)]]))


def test_diagnostics_smoke(trained_tokenizer):
    model = ToyLM()
    item = {"id": "x", "category": "math", "prompt": "2 + 2 =", "choices": [" 4", " 5"]}
    out = run_diagnostics(model, trained_tokenizer, "cpu", items=[item])
    assert out["n_items"] == 1 and len(out["items"][0]["logprobs"]) == 2
    assert out["items"][0]["prediction"] in {"4", "5"}
