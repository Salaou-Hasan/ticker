import math
import torch

from conversations import USER_TOKEN, ASSISTANT_TOKEN, END_TURN
from evaluation import build_prompt, perplexity, repetition_ratio, generate_samples
from model import GPT
from tokenizer import ConversationalTokenizer


def test_build_prompt_newlines():
    prompt = build_prompt([{"role": "user", "content": "Hello!"}])
    assert prompt == f"{USER_TOKEN}\nHello!{END_TURN}\n\n{ASSISTANT_TOKEN}\n"

    multi = build_prompt([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ])
    expected = (
        f"{USER_TOKEN}\nHi{END_TURN}\n\n"
        f"{ASSISTANT_TOKEN}\nHello!{END_TURN}\n\n"
        f"{USER_TOKEN}\nHow are you?{END_TURN}\n\n"
        f"{ASSISTANT_TOKEN}\n"
    )
    assert multi == expected


def test_perplexity_and_repetition():
    assert math.isclose(perplexity(0.0), 1.0)
    assert math.isinf(perplexity(10000.0))
    assert repetition_ratio("a b") == 0.0
    assert repetition_ratio("the cat sat on the mat") > 0.0


def test_generate_samples_smoke():
    tok = ConversationalTokenizer()
    m = GPT(vocab_size=tok.n_vocab, max_seq=64, n_layer=1, n_head=2, n_kv_head=1, dim=8, mlp_mult=2, dropout=0.0)
    m.eval()
    samples = generate_samples(m, tok, device="cpu", max_new_tokens=4)
    assert len(samples) == 8
    assert all("response" in s and "repetition" in s for s in samples)
    limited = generate_samples(m, tok, device="cpu", max_new_tokens=4, limit=3)
    assert len(limited) == 3
