import os

from chat_inference import ChatSession, resolve_checkpoint

CKPT = resolve_checkpoint(os.environ.get("CKPT", "best.pt"))
session = ChatSession.from_checkpoint(CKPT)

print("loaded", CKPT, "on", session.device, "conv" if session.conv else "base")


def stream_reply(messages, max_new_tokens=128, temperature=0.8, top_k=50, top_p=0.95, min_p=0.05, repetition_penalty=1.1):
    prompt_text = session.encode_prompt(messages)
    chunks = []
    print("Bot: ", end="", flush=True)
    for piece in session.stream_text(
        prompt_text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
    ):
        chunks.append(piece)
        print(piece, end="", flush=True)
    print("\n\n")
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
