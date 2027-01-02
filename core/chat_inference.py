"""Compatibility adapter from retained serving code to ``src/ticker``.

Imports of torch/tokenizers are lazy so a metrics-only API host can import
``resolve_checkpoint`` and serve ``/metrics`` without loading model weights.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
_SRC = str(ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_UNSET = object()


def _candidate_dirs() -> list[Path]:
    return [
        ROOT,
        ROOT / "models",
        ROOT / "runs" / "sft" / "checkpoints",
        ROOT / "runs" / "pretrain" / "checkpoints",
        ROOT / "runs" / "pretrain",
        ROOT / "sft",
    ]


def resolve_checkpoint(name: str) -> str:
    """Resolve a checkpoint name or path used by serving entrypoints."""
    raw = str(name or "")
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return str(p)
    dirs = _candidate_dirs()
    # Explicit requested filename first.
    for d in dirs:
        cand = d / raw
        if cand.exists() and cand.is_file():
            return str(cand)
    # Friendly aliases for the fresh pretrain/SFT layout.
    aliases: list[str] = []
    if raw in ("best.pt", "final.pt", "latest.pt"):
        aliases.extend([
            "runs/sft/checkpoints/final.pt",
            "runs/sft/checkpoints/best.pt",
            "runs/pretrain/checkpoints/final.pt",
            "runs/pretrain/checkpoints/latest.pt",
        ])
    if raw in ("Ticker_V21_best.pt",):
        aliases.extend(["runs/pretrain/checkpoints/final.pt", "runs/sft/checkpoints/final.pt"])
    for rel in aliases:
        cand = ROOT / rel
        if cand.exists() and cand.is_file():
            return str(cand)
    return str(ROOT / raw)


class ChatSession:
    """Thin generation adapter exposing the legacy serving ChatSession API."""

    def __init__(self, model: Any, tokenizer: Any, device: Any, payload: dict[str, Any]):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.payload = payload
        self.conv = tokenizer is not None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | None = None,
        dtype_mode: str = "auto",
    ) -> "ChatSession":
        import torch
        from ticker.inference.generate import load_model_for_inference

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer, payload = load_model_for_inference(
            checkpoint_path, device=dev, tokenizer_dir=None
        )
        mode = (dtype_mode or "auto").lower()
        if str(dev).startswith("cuda") and mode in ("auto", "fp16"):
            # The fresh pretraining checkpoints are stored in FP32; FP16 halves
            # serving memory on T4/consumer GPUs while keeping logits in FP32.
            model = model.half()
        return cls(model, tokenizer, dev, payload)

    def prompt_ids(
        self,
        messages: Any = None,
        prompt: str | None = None,
        *,
        system_prompt: Any = _UNSET,
    ) -> list[int]:
        from ticker.tokenizer.chat import (
            DEFAULT_SYSTEM_PROMPT,
            fit_chat_messages,
            render_chat,
        )

        msgs: list[dict[str, str]] = []
        if isinstance(messages, str):
            if messages:
                msgs.append({"role": "user", "content": messages})
        elif isinstance(messages, list):
            for item in messages:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                if role not in ("system", "user", "assistant"):
                    continue
                content = item.get("content", "")
                msgs.append({"role": role, "content": str(content)})
        if prompt:
            if not msgs:
                msgs.append({"role": "user", "content": str(prompt)})
            elif not (msgs[-1]["role"] == "user" and msgs[-1]["content"] == str(prompt)):
                msgs.append({"role": "user", "content": str(prompt)})
        if not msgs:
            msgs = [{"role": "user", "content": ""}]
        if not any(m["role"] == "system" for m in msgs):
            if system_prompt is _UNSET:
                msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
            elif system_prompt:
                msgs.insert(0, {"role": "system", "content": str(system_prompt)})
        if self.tokenizer is None:
            raise ValueError("checkpoint has no tokenizer")
        max_seq = int(getattr(self.model.cfg, "max_seq_len", 4096))
        max_prompt = max(16, max_seq - 512)
        fitted = fit_chat_messages(
            self.tokenizer, msgs, max_prompt, add_generation_prompt=True
        )
        if fitted is None:
            raise ValueError("conversation exceeds the model context limit")
        rendered = render_chat(fitted, add_generation_prompt=True)
        ids = self.tokenizer.encode(rendered)
        if len(ids) > max_seq:
            raise ValueError("prompt exceeds the model context limit")
        return ids

    def _sample_next(
        self,
        logits: Any,
        generated: list[int],
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        repetition_penalty: float,
        generator: Any,
    ) -> int:
        import torch
        import torch.nn.functional as F

        logits = logits.float().clone()
        if repetition_penalty and repetition_penalty != 1.0 and generated:
            for tid in set(generated):
                if 0 <= int(tid) < logits.numel():
                    v = logits[int(tid)]
                    logits[int(tid)] = v / repetition_penalty if v > 0 else v * repetition_penalty
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        logits = logits / max(1e-5, float(temperature))
        if top_k and top_k > 0:
            k = min(int(top_k), logits.numel())
            thresh = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < thresh, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            keep = cumulative - sorted_probs <= top_p
            keep[0] = True
            probs = torch.zeros_like(probs)
            probs[sorted_idx[keep]] = sorted_probs[keep]
            probs = probs / probs.sum()
        if min_p and min_p > 0.0:
            threshold = probs.max() * float(min_p)
            probs = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
            total = probs.sum()
            if float(total) > 0:
                probs = probs / total
        return int(torch.multinomial(probs.cpu(), 1, generator=generator).item())

    def _iter_ids(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> Iterator[int]:
        import torch
        from ticker.tokenizer import END_CONVERSATION_ID, END_TURN_ID, EOS_ID

        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        max_len = int(self.model.cfg.max_seq_len)
        if len(prompt_ids) > max_len:
            raise ValueError("prompt exceeds the model context limit")
        stop = {EOS_ID, END_TURN_ID, END_CONVERSATION_ID}
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed))
        tokens = list(prompt_ids)
        generated: list[int] = []
        self.model.eval()
        for _ in range(max(0, int(max_new_tokens))):
            ctx = tokens[-max_len:]
            x = torch.tensor([ctx], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.model(x)["logits"][0, -1]
            next_id = self._sample_next(
                logits, generated,
                temperature=temperature, top_k=top_k, top_p=top_p,
                min_p=min_p, repetition_penalty=repetition_penalty,
                generator=generator,
            )
            generated.append(next_id)
            tokens.append(next_id)
            yield next_id
            if next_id in stop:
                break

    def generate_reply(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> str:
        ids = list(self._iter_ids(
            prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, min_p=min_p,
            repetition_penalty=repetition_penalty, seed=seed,
        ))
        if self.tokenizer is None:
            return ""
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def stream_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> Iterator[str]:
        if self.tokenizer is None:
            return
        from ticker.tokenizer import END_CONVERSATION_ID, END_TURN_ID, EOS_ID

        stop = {EOS_ID, END_TURN_ID, END_CONVERSATION_ID}
        ids: list[int] = []
        emitted = ""
        for tid in self._iter_ids(
            prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, min_p=min_p,
            repetition_penalty=repetition_penalty, seed=seed,
        ):
            if tid in stop:
                break
            ids.append(tid)
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            if not text or "\ufffd" in text[len(emitted):]:
                continue
            if text.startswith(emitted):
                piece = text[len(emitted):]
                if piece:
                    emitted = text
                    yield piece
        if ids:
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            if text.startswith(emitted) and len(text) > len(emitted):
                yield text[len(emitted):]
