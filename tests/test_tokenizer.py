from pathlib import Path

import pytest

from ticker.tokenizer import (
    ASSISTANT_ID, EOS_ID, SPECIAL_TOKENS, TickerTokenizer, VOCAB_SIZE,
)


def test_vocab_and_special_tokens(trained_tokenizer):
    assert trained_tokenizer.vocab_size == VOCAB_SIZE
    for i, tok in enumerate(SPECIAL_TOKENS):
        assert trained_tokenizer.token_to_id(tok) == i
    # Special tokens are never split into ordinary pieces.
    ids = trained_tokenizer.encode("Hello <|user|> world <|assistant|> hi<|end_turn|>")
    assert 4 in ids and 5 in ids and 6 in ids


def test_round_trip_prose_code_math_unicode(trained_tokenizer):
    samples = [
        "Hello, world!\n\nThis is English prose with punctuation: (parentheses), [brackets].",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "LaTeX: $\\int_0^1 x^2\\,dx = \\frac{1}{3}$, α ≠ β, 42 ± 0.5, https://example.com/a?b=1",
        "Tabs\tand  multiple   spaces\nline breaks and Unicode punctuation — “quotes” …",
    ]
    for s in samples:
        ids = trained_tokenizer.encode(s)
        assert ids
        assert all(0 <= i < VOCAB_SIZE for i in ids)
        assert trained_tokenizer.decode(ids, skip_special_tokens=False) == s


def test_save_load_and_hash(tmp_path, trained_tokenizer):
    out = tmp_path / "tok"
    trained_tokenizer.save(out, sample_manifest={"docs": 1})
    loaded = TickerTokenizer.from_pretrained(out)
    assert loaded.vocab_size == VOCAB_SIZE
    assert loaded.encode("code: x = 1") == trained_tokenizer.encode("code: x = 1")
    assert (out / "special_tokens.json").exists()
    assert (out / "tokenizer_config.json").exists()
    assert len(loaded.meta["tokenizer_sha256"]) == 64
    # Tampering with tokenizer.json must fail hash check.
    p = out / "tokenizer.json"
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(Exception):
        TickerTokenizer.from_pretrained(out)
