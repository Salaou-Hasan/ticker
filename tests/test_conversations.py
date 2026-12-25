from tokenizer import ConversationalTokenizer
from conversations import encode_conversation, format_conversation, validate_conversation


def test_validate():
    assert validate_conversation([{"role": "user", "content": "hi"}])
    assert not validate_conversation([{"role": "x", "content": "hi"}])
    assert not validate_conversation("bad")


def test_format_matches_encode():
    tok = ConversationalTokenizer()
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "   "},
        {"role": "user", "content": "bye"},
    ]
    formatted = format_conversation(msgs)
    encoded = encode_conversation(msgs, tok, loss_mode="all_tokens")
    assert tok.decode(encoded["input_ids"]) == formatted


def test_loss_mask_assistant_only():
    tok = ConversationalTokenizer()
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    enc = encode_conversation(msgs, tok, loss_mode="assistant_only")
    ids = enc["input_ids"]
    mask = enc["loss_mask"]
    assert len(ids) == len(mask)
    # at least some assistant tokens marked
    assert sum(mask) > 0
    # user-only conversation has no assistant mask
    enc2 = encode_conversation([{"role": "user", "content": "hi"}], tok, loss_mode="assistant_only")
    assert sum(enc2["loss_mask"]) == 0


def test_all_tokens_mask():
    tok = ConversationalTokenizer()
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    enc = encode_conversation(msgs, tok, loss_mode="all_tokens")
    assert all(m == 1 for m in enc["loss_mask"])
