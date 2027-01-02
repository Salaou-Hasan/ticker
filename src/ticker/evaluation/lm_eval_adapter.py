"""Optional adapter exposing a Ticker checkpoint to lm-evaluation-harness."""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F


def _build_lm_class():
    try:
        from lm_eval.api.model import LM
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "lm-evaluation-harness is not installed; install `lm-eval` to run "
            "standardized benchmarks (e.g. `pip install lm-eval==0.4.8`)"
        ) from exc

    class TickerLMWrapper(LM):
        def __init__(self, model, tokenizer, device: str | torch.device = "cpu", batch_size: int = 1):
            super().__init__()
            self.model = model
            self.tokenizer = tokenizer
            self.device = torch.device(device)
            self._batch_size = batch_size
            self.model.eval()

        @property
        def eot_token_id(self) -> int:
            return int(self.tokenizer.eos_id)

        @property
        def max_length(self) -> int:
            return int(self.model.cfg.max_seq_len)

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._batch_size

        @batch_size.setter
        def batch_size(self, value: int) -> None:
            self._batch_size = value

        def tok_encode(self, string: str, **kwargs) -> list[int]:
            return self.tokenizer.encode(string)

        def tok_decode(self, tokens: list[int], **kwargs) -> str:
            return self.tokenizer.decode(tokens, skip_special_tokens=False)

        def _logits(self, ids: list[int]) -> torch.Tensor:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            return self.model(x)["logits"][0].float()

        @torch.no_grad()
        def loglikelihood(self, requests, disable_tqdm: bool = False):
            out = []
            for context, continuation in requests:
                ctx_ids = self.tok_encode(context)
                cont_ids = self.tok_encode(continuation)
                if not cont_ids:
                    out.append((0.0, False))
                    continue
                kept_ctx = ctx_ids[-(self.max_length - len(cont_ids)):] if len(ctx_ids) + len(cont_ids) > self.max_length else ctx_ids
                if len(cont_ids) >= self.max_length:
                    cont_ids = cont_ids[-(self.max_length - 1):]
                ids = kept_ctx + cont_ids
                if len(ids) < 2:
                    out.append((0.0, False))
                    continue
                logits = self._logits(ids[:-1])
                logp = F.log_softmax(logits, dim=-1)
                targets = torch.tensor(ids[1:], dtype=torch.long, device=self.device)
                token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
                start = len(ids) - len(cont_ids) - 1
                total = float(token_logp[start:].sum().item())
                greedy = bool((logits[start:].argmax(dim=-1) == targets[start:]).all().item())
                out.append((total, greedy))
            return out

        @torch.no_grad()
        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            out = []
            stride = max(1, self.max_length // 2)
            for (text,) in requests:
                ids = self.tok_encode(text)
                total = 0.0
                for start in range(0, max(0, len(ids) - 1), stride):
                    window = ids[start:start + self.max_length]
                    if len(window) < 2:
                        continue
                    logits = self._logits(window[:-1])
                    logp = F.log_softmax(logits, dim=-1)
                    targets = torch.tensor(window[1:], dtype=torch.long, device=self.device)
                    token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
                    # Only score positions not already scored by the previous window.
                    if start == 0:
                        total += float(token_logp.sum().item())
                    else:
                        fresh = len(window) - stride
                        total += float(token_logp[-fresh:].sum().item())
                out.append(total)
            return out

        @torch.no_grad()
        def generate_until(self, requests, disable_tqdm: bool = False):
            from ..inference.generate import generate

            out = []
            for context, gen_kwargs in requests:
                gen_kwargs = gen_kwargs or {}
                max_gen = int(gen_kwargs.get("max_gen_toks", 256))
                until = gen_kwargs.get("until") or []
                if isinstance(until, str):
                    until = [until]
                temperature = float(gen_kwargs.get("temperature", 0.0))
                ids = self.tok_encode(context)
                prompt_len = len(ids)
                generated = generate(
                    self.model, ids, max_new_tokens=max_gen,
                    temperature=temperature, top_p=float(gen_kwargs.get("top_p", 1.0)),
                    top_k=int(gen_kwargs.get("top_k", 0)),
                    stop_token_ids={self.tokenizer.eos_id},
                    device=self.device,
                )
                text = self.tok_decode(generated[prompt_len:], skip_special_tokens=False)
                for stop in until:
                    if stop and stop in text:
                        text = text.split(stop, 1)[0]
                out.append(text)
            return out

    return TickerLMWrapper


def run_lm_eval(model, tokenizer, *, tasks: list[str], limit: int | None = None,
                device: str | torch.device = "cpu", batch_size: int = 1) -> dict[str, Any]:
    """Run lm-evaluation-harness and return a JSON-serializable summary."""
    try:
        import lm_eval
        from lm_eval.evaluator import simple_evaluate
    except Exception as exc:
        raise RuntimeError("lm-eval package is not installed") from exc
    wrapper_cls = _build_lm_class()
    lm = wrapper_cls(model, tokenizer, device=device, batch_size=batch_size)
    t0 = time.time()
    results = simple_evaluate(
        model=lm, tasks=tasks, limit=limit, num_fewshot=None,
        log_samples=False,
    )
    return {
        "tasks": tasks,
        "limit": limit,
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        "elapsed_sec": time.time() - t0,
        "results": results.get("results", {}),
        "config": results.get("config", {}),
    }
