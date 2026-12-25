import json

from tokenizer import ConversationalTokenizer, SPECIAL_TOKENS


def test_special_tokens_present():
    tok = ConversationalTokenizer()
    assert tok.n_vocab == 50261
    for name, tid in SPECIAL_TOKENS.items():
        assert tok.encode(name, allowed_special="all") == [tid]


def test_encode_decode_roundtrip():
    tok = ConversationalTokenizer()
    text = "<|user|>\nHello<|end_turn|>\n\n<|assistant|>\nHi<|end_turn|>"
    ids = tok.encode(text, allowed_special="all")
    assert tok.decode(ids) == text


def test_save_load(tmp_path):
    tok = ConversationalTokenizer()
    p = str(tmp_path / "tok.json")
    tok.save(p)
    tok2 = ConversationalTokenizer.load(p)
    assert tok.fingerprint() == tok2.fingerprint()
    assert tok2.n_vocab == tok.n_vocab


def test_version_mismatch(tmp_path):
    tok = ConversationalTokenizer()
    p = str(tmp_path / "tok.json")
    tok.save(p)
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    data["version"] = "0.0.0"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    try:
        ConversationalTokenizer.load(p)
        assert False
    except ValueError:
        pass
