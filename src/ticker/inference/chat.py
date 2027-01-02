"""Minimal terminal chat CLI for a trained Ticker checkpoint."""
from __future__ import annotations

import argparse

import torch

from ..tokenizer.chat import DEFAULT_SYSTEM_PROMPT, fit_chat_messages, render_chat
from ..tokenizer import TickerTokenizer
from .generate import generate, load_model_for_inference


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--prompt", default=None, help="single prompt; otherwise interactive")
    args = ap.parse_args()

    model, tokenizer, _ = load_model_for_inference(args.checkpoint, device=args.device,
                                                   tokenizer_dir=args.tokenizer)
    if tokenizer is None:
        raise SystemExit("tokenizer.json not found; pass --tokenizer")
    messages = [{"role": "system", "content": args.system}]

    def answer(user_text: str) -> str:
        messages.append({"role": "user", "content": user_text})
        reserve = max(0, args.max_new_tokens)
        fitted = fit_chat_messages(
            tokenizer, messages, model.cfg.max_seq_len - reserve,
            add_generation_prompt=True,
        )
        if fitted is None:
            messages.pop()
            return "[context limit reached: please start a new conversation or use a shorter prompt]"
        prompt = render_chat(fitted, add_generation_prompt=True)
        ids = tokenizer.encode(prompt)
        out = generate(model, ids, max_new_tokens=args.max_new_tokens,
                       temperature=args.temperature, top_p=args.top_p, device=args.device)
        reply_ids = out[len(ids):]
        reply = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        messages.append({"role": "assistant", "content": reply})
        return reply

    if args.prompt:
        print(answer(args.prompt))
        return 0
    print("Ticker chat — Ctrl-C or empty line to exit.")
    while True:
        try:
            user = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            break
        print("assistant>", answer(user))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
