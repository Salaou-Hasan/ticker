import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import run_benchmark as rb  # noqa: E402


class _FakeTokenizer:
    def decode(self, ids):
        return "42"


class _FakeModel:
    max_seq = 1024

    def generate_stream(self, idx, **kwargs):
        yield torch.tensor(100)


class _FakeSession:
    device = "cpu"
    stop_ids = set()
    padded_vocab_max = 50304

    def __init__(self):
        self.model = _FakeModel()
        self.tokenizer = _FakeTokenizer()

    def encode_prompt(self, messages, prompt="", system_prompt=None):
        return "PROMPT_TEXT"

    def prompt_ids(self, messages, prompt="", system_prompt=None):
        return [1, 2, 3]


def test_generate_one_includes_prompt_text_and_response():
    item = {"id": "unit-1", "question": "What is 6 * 7?"}
    result = rb.generate_one(_FakeSession(), item, seed=123)

    assert result["prompt_text"] == "PROMPT_TEXT"
    assert result["response"] == "42"
    assert result["raw_response"] == "42"
    assert result["info"]["generated_tokens"] == 1
    assert result["info"]["seed"] == 123
    assert result["messages"][0]["content"].startswith(rb.SYSTEM_PROMPT)
