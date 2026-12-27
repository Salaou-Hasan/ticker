import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import GPT


def _resolve_ckpt(path):
    candidates = [path, os.path.join("models", path), "eval_artifacts/kaggle_output/best.pt", "models/best_pretrain.pt"]
    for c in candidates:
        if c and os.path.exists(c) and os.path.getsize(c) > 0:
            return c
    return path


CKPT = _resolve_ckpt(os.environ.get("CKPT", "best.pt"))
device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ckpt["config"]
state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state"].items()}
model = GPT(**cfg)
model.load_state_dict(state)
model = model.to(torch.float16 if device == "cuda" else torch.float32)
model.eval().to(device)

use_conv = cfg.get("vocab_size", 0) >= 50261
from tokenizer import StreamingDecoder

padded_vocab_max = None
if use_conv:
    from tokenizer import ConversationalTokenizer
    from conversations import END_TURN, END_CONVERSATION
    from evaluation import build_prompt
    tok = ConversationalTokenizer()
    stop_ids = {tok.special_tokens[END_TURN], tok.special_tokens[END_CONVERSATION]}
    padded_vocab_max = len(tok.special_tokens) + 50257
else:
    import tiktoken
    tok = tiktoken.get_encoding("gpt2")
    stop_ids = set()

print("loaded", CKPT, "on", device, "conv" if use_conv else "base")


def format_history(messages):
    if use_conv:
        return build_prompt(messages)
    lines = []
    for m in messages:
        label = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{label}: {m['content'].strip()}")
    lines.append("Assistant:")
    return "\n".join(lines)


def stream_reply(messages, max_new_tokens=128, temperature=0.8, top_k=50, top_p=0.95, min_p=0.05, repetition_penalty=1.1):
    prompt_text = format_history(messages)
    toks = tok.encode(prompt_text)
    idx = torch.tensor([toks], dtype=torch.long, device=device)
    chunks = []
    decoder = StreamingDecoder(tok)
    print("Bot: ", end="", flush=True)
    for tok_t in model.generate_stream(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        stop_token_ids=stop_ids,
        vocab_mask_max=padded_vocab_max,
    ):
        piece = decoder.decode_token(tok_t.item())
        if piece:
            chunks.append(piece)
            print(piece, end="", flush=True)
    tail = decoder.flush()
    if tail:
        chunks.append(tail)
        print(tail, end="", flush=True)
    print("\n")
    return "".join(chunks).strip()


if __name__ == "__main__":
    print("Type your message ('/reset' to clear history, empty line to quit).")
    history = []
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        if q == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue
        history.append({"role": "user", "content": q})
        reply = stream_reply(history)
        history.append({"role": "assistant", "content": reply})
