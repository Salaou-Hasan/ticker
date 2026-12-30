import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
from script_utils import ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

from chat_inference import ChatSession, resolve_checkpoint  # noqa: E402
from conversations import SYSTEM_PROMPT  # noqa: E402


def _default_ckpt():
    for name in ("Ticker_V21_best.pt", "best.pt", "models/best.pt"):
        resolved = resolve_checkpoint(name)
        if resolved != name and os.path.exists(resolved) and os.path.getsize(resolved) > 0:
            return resolved
    return resolve_checkpoint("best.pt")


def _build_parser():
    p = argparse.ArgumentParser(
        prog="serve_local.py",
        description="Chat with a local Ticker checkpoint in the terminal.",
    )
    p.add_argument("ckpt", nargs="?", default=None, help="Checkpoint path (default: auto-detect).")
    p.add_argument("--max-new-tokens", type=int, default=384, help="Max tokens to generate per reply.")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (0 = greedy).")
    p.add_argument("--top-k", type=int, default=50, help="Top-k sampling.")
    p.add_argument("--top-p", type=float, default=0.9, help="Top-p (nucleus) sampling.")
    p.add_argument("--min-p", type=float, default=0.05, help="Min-p sampling floor.")
    p.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty (>1 discourages repeats).")
    p.add_argument("--system", default=None, help="Override system prompt text.")
    p.add_argument("--no-system", action="store_true", help="Do not prepend any system prompt (for debugging).")
    p.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    p.add_argument("--dtype", choices=["auto", "fp16", "fp32", "fp32_amp"], default="auto")
    p.add_argument("--no-stream", action="store_true", help="Print the full reply at once instead of streaming.")
    return p


def _print_banner(session, ckpt, args, system_prompt):
    params = sum(p.numel() for p in session.model.parameters())
    print()
    print("Ticker chat")
    print(f"  checkpoint : {ckpt}")
    print(f"  device     : {session.device}  ({args.dtype})")
    print(f"  params     : {params/1e6:.1f}M")
    print(f"  mode       : {'conversational' if session.conv else 'base'}")
    print(f"  sampling   : temp={args.temperature} top_k={args.top_k} top_p={args.top_p} min_p={args.min_p} rep={args.repetition_penalty} max_tokens={args.max_new_tokens}")
    if system_prompt is None:
        print("  system     : (none)")
    else:
        preview = system_prompt.replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:117] + "..."
        print(f"  system     : {preview}")
    print()
    print("Commands: /reset  clear history")
    print("          /system show the active system prompt")
    print("          /exit   quit (also empty line or Ctrl+C)")
    print()


def main(argv=None):
    args = _build_parser().parse_args(argv)

    ckpt = args.ckpt or os.environ.get("CKPT") or _default_ckpt()
    ckpt = resolve_checkpoint(ckpt)
    if not os.path.exists(ckpt):
        print(f"error: checkpoint not found: {ckpt}", file=sys.stderr)
        print("Pass a path, e.g.  python serve_local.py Ticker_V21_best.pt", file=sys.stderr)
        return 2

    device = "cpu" if args.cpu else None
    session = ChatSession.from_checkpoint(ckpt, device=device, dtype_mode=args.dtype)

    if args.no_system:
        system_prompt = None
    elif args.system is not None:
        # Empty string means "no system prompt"; otherwise use the override.
        system_prompt = args.system if args.system.strip() else None
    else:
        # Default to the canonical prompt the model was trained with.
        system_prompt = SYSTEM_PROMPT

    _print_banner(session, ckpt, args, system_prompt)

    history = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user:
            break
        if user.lower() in ("/exit", "/quit"):
            break
        if user.lower() == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue
        if user.lower() == "/system":
            if system_prompt is None:
                print("(no system prompt)\n")
            else:
                print(f"System prompt:\n{system_prompt}\n")
            continue

        history.append({"role": "user", "content": user})
        prompt_ids = session.prompt_ids(history, system_prompt=system_prompt)

        t0 = time.perf_counter()
        chunks = []
        try:
            if args.no_stream:
                reply = session.generate_reply(
                    prompt_ids=prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repetition_penalty=args.repetition_penalty,
                )
                print(f"Ticker: {reply}")
                chunks.append(reply)
            else:
                print("Ticker: ", end="", flush=True)
                for piece in session.stream_text(
                    prompt_ids=prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repetition_penalty=args.repetition_penalty,
                ):
                    chunks.append(piece)
                    print(piece, end="", flush=True)
                print()
        except KeyboardInterrupt:
            # Keep the partial reply as context only if something was generated.
            print("\n(interrupted)")
            partial = "".join(chunks).strip()
            if partial:
                history.append({"role": "assistant", "content": partial})
            else:
                history.pop()  # remove the unanswered user turn
            print()
            continue

        dt = time.perf_counter() - t0
        reply = "".join(chunks).strip()
        if not reply:
            # Avoid poisoning history with an empty assistant turn.
            history.pop()
            print("(empty reply)\n")
            continue

        # Rough token count for feedback (BPE IDs, not words).
        try:
            n_out = len(session.tokenizer.encode(reply))
        except Exception:
            n_out = 0
        if dt > 0 and n_out > 0:
            print(f"  [{n_out} tok, {n_out/dt:.1f} tok/s, {dt:.1f}s]\n")
        else:
            print()

        history.append({"role": "assistant", "content": reply})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
