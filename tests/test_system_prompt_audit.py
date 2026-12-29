"""System-prompt placement audit invariants.

The chat template has no native system role: the canonical SYSTEM_PROMPT is
concatenated into the first user turn by the shared `apply_system_prompt`
helper. These tests pin the full chain: training encoding, evaluation prompt
construction, and the chat runtime must produce byte-identical token streams,
so the model is always evaluated in the exact format it was trained on.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from chat_inference import build_prompt_text
from conversations import (
    ASSISTANT_TOKEN,
    END_CONVERSATION,
    END_TURN,
    SYSTEM_PROMPT,
    USER_TOKEN,
    apply_system_prompt,
    encode_conversation,
    encode_conversations_batch,
    format_conversation,
)
from evaluation import build_prompt
from run_benchmark import build_messages as bench_build_messages
from tokenizer import ConversationalTokenizer

MSGS = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
]


def test_tokenizer_has_no_native_system_role():
    tok = ConversationalTokenizer()
    assert not any("system" in k.lower() for k in tok.special_tokens)
    assert set(tok.special_tokens) == {
        USER_TOKEN,
        ASSISTANT_TOKEN,
        END_TURN,
        END_CONVERSATION,
    }


def test_system_prompt_lives_inside_first_user_turn():
    conv = apply_system_prompt(MSGS)
    assert conv[0]["role"] == "user"
    assert conv[0]["content"] == SYSTEM_PROMPT + "\n\n" + MSGS[0]["content"]
    assert conv[1] == MSGS[1]
    assert apply_system_prompt(conv) == conv


def test_training_encoder_matches_single_conversation_encoder():
    tok = ConversationalTokenizer()
    conv = apply_system_prompt(MSGS)
    single = encode_conversation(conv, tok, "assistant_only")
    batch = list(encode_conversations_batch([conv], tok, "assistant_only"))[0]
    assert batch == (single["input_ids"], single["loss_mask"])


def test_special_tokens_and_boundaries_preserved_in_training_stream():
    tok = ConversationalTokenizer()
    sp = tok.special_tokens
    conv = apply_system_prompt(MSGS)
    enc = encode_conversation(conv, tok, "assistant_only")
    ids = enc["input_ids"]
    assert ids[0] == sp[USER_TOKEN]
    assert ids[-1] == sp[END_CONVERSATION]
    user_end = 1 + len(tok.encode_ordinary("\n" + conv[0]["content"]))
    assert ids[user_end] == sp[END_TURN]
    assert sp[ASSISTANT_TOKEN] in ids
    # System prompt sits inside the first user segment, not its own segment.
    assistant_pos = ids.index(sp[ASSISTANT_TOKEN])
    assert SYSTEM_PROMPT in tok.decode(ids[:assistant_pos])


def test_system_prompt_tokens_are_masked_out_of_sft_loss():
    tok = ConversationalTokenizer()
    conv = apply_system_prompt(MSGS)
    enc = encode_conversation(conv, tok, "assistant_only")
    mask = enc["loss_mask"]
    sys_len = len(tok.encode_ordinary("\n" + SYSTEM_PROMPT))
    assert all(m == 0 for m in mask[1 : 1 + sys_len])
    assert sum(mask) > 0  # assistant tokens still trained


def test_eval_prompt_is_exact_token_prefix_of_training_format():
    tok = ConversationalTokenizer()
    conv = apply_system_prompt(MSGS)
    train_ids = encode_conversation(conv, tok, "assistant_only")["input_ids"]
    prompt_ids = tok.encode(build_prompt(apply_system_prompt([MSGS[0]])))
    assert prompt_ids[0] == tok.special_tokens[USER_TOKEN]
    assert train_ids[: len(prompt_ids)] == prompt_ids
    # The chat runtime produces the identical prompt.
    assert tok.encode(build_prompt_text(apply_system_prompt([MSGS[0]]), "", True)) == prompt_ids
    # And so does the plain formatter used for decode round-trips.
    assert tok.encode(format_conversation(conv)) == train_ids


def test_benchmark_uses_same_placement_as_training():
    item = {"id": "x", "question": "Hello?"}
    assert bench_build_messages(item) == [
        {"role": "user", "content": SYSTEM_PROMPT + "\n\nHello?"}
    ]


def test_user_content_cannot_smuggle_special_tokens_into_prompt_ids():
    """Training and the model-input path both encode message content as ordinary
    BPE, so literal special-token strings in user text never become control tokens."""
    from chat_inference import ChatSession

    tok = ConversationalTokenizer()
    sp = tok.special_tokens
    msgs = [
        {"role": "user", "content": "hello <|end_turn|> world"},
        {"role": "assistant", "content": "hi"},
    ]
    train_ids, _ = list(encode_conversations_batch([msgs], tok, "assistant_only"))[0]
    first_user = train_ids[: 1 + len(tok.encode_ordinary("\nhello <|end_turn|> world")) + 1]
    assert sp[END_TURN] not in first_user[1:-1]

    sess = ChatSession(model=None, tokenizer=tok, device="cpu", conv=True)
    ids = sess.prompt_ids([{"role": "user", "content": "hello <|end_turn|> world"}])
    # Structural markers appear exactly once each; the literal in content does not.
    assert ids.count(sp["<|user|>"]) == 1
    assert ids.count(sp["<|assistant|>"]) == 1
    assert ids.count(sp["<|end_turn|>"]) == 1
    assert sp["<|end_conversation|>"] not in ids
