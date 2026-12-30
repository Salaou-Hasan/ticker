"""Shared chat inference session: checkpoint resolve/load, prompt format, streaming decode.

Used by the HTTP server, the local CLI chat and the post-SFT eval script so the
sampling, stop-token and decode rules live in one module.
"""
import os

from conversations import END_TURN, END_CONVERSATION, apply_system_prompt


def resolve_checkpoint(path):
    candidates = [
        path,
        os.path.join("checkpoints", path),
        os.path.join("models", path),
        os.path.join("checkpoints", "models", path),
        "eval_artifacts/kaggle_output/best.pt",
        "checkpoints/best_pretrain.pt",
        "models/best_pretrain.pt",
        "checkpoints/models/best_pretrain.pt",
    ]
    for c in candidates:
        if c and os.path.exists(c) and os.path.getsize(c) > 0:
            return c
    return path


def load_model_weights(path, device=None, dtype_mode="auto"):
    """Load GPT weights from a checkpoint and return (model, ckpt, device)."""
    import torch
    from model import GPT

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("_orig_mod."): v for k, v in ck["model_state"].items()}
    model = GPT(**ck["config"])
    model.load_state_dict(state)
    model = model.to(device).eval()
    if dtype_mode == "auto":
        dtype_mode = "fp16" if device == "cuda" else "fp32"
    if dtype_mode == "fp16" and device == "cuda":
        model = model.to(torch.float16)
    elif dtype_mode == "fp32_amp":
        model = model.to(torch.float32)
        if device == "cuda":
            model.residual_dtype = torch.float16
    else:
        model = model.to(torch.float32)
    return model, ck, device


def load_tokenizer(vocab_size):
    """Return (tokenizer, conversational) for the checkpoint vocabulary."""
    if vocab_size >= 50261:
        from tokenizer import ConversationalTokenizer
        return ConversationalTokenizer(), True
    import tiktoken
    return tiktoken.get_encoding("gpt2"), False


def validate_messages(messages):
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    conv = []
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise ValueError("each message must have role 'user' or 'assistant'")
        conv.append({"role": item["role"], "content": str(item.get("content", ""))})
    return conv


def build_prompt_text(messages, prompt, conv, system_prompt=None):
    """Format a request or message list into prompt text ending in assistant turn.

    `system_prompt` only applies to conversational checkpoints. When None, the
    canonical training prompt from conversations.SYSTEM_PROMPT is used.
    """
    if conv:
        from evaluation import build_prompt
        if messages is not None:
            parsed = validate_messages(messages)
            if not parsed or parsed[-1]["role"] != "user":
                raise ValueError("messages must end with a user turn")
            turns = parsed
        else:
            turns = [{"role": "user", "content": prompt}]
        if system_prompt is None:
            turns = apply_system_prompt(turns)
        elif isinstance(system_prompt, str) and not system_prompt.strip():
            turns = list(turns)  # explicit "no system prompt"
        else:
            turns = apply_system_prompt(turns, system_prompt=system_prompt)
        return build_prompt(turns)
    if messages is not None:
        parsed = validate_messages(messages)
        lines = []
        for item in parsed:
            role_label = "User" if item["role"] == "user" else "Assistant"
            lines.append(f"{role_label}: {item['content'].strip()}")
        lines.append("Assistant:")
        return "\n".join(lines)
    return f"User: {prompt}\nAssistant:"


class ChatSession:
    """Loaded model + tokenizer with shared prompt/stream/reply methods."""

    def __init__(self, model, tokenizer, device, conv):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.conv = conv
        self.end_turn_id = None
        self.end_conv_id = None
        self.end_turn_str = END_TURN
        self.padded_vocab_max = None
        if conv:
            special = tokenizer.special_tokens
            self.end_turn_id = special[END_TURN]
            self.end_conv_id = special[END_CONVERSATION]
            self.padded_vocab_max = len(special) + 50257

    @classmethod
    def from_checkpoint(cls, path, device=None, dtype_mode="auto"):
        model, ck, device = load_model_weights(path, device=device, dtype_mode=dtype_mode)
        tokenizer, conv = load_tokenizer(ck["config"].get("vocab_size", 50257))
        return cls(model, tokenizer, device, conv)

    @property
    def stop_ids(self):
        if not self.conv:
            return set()
        return {i for i in (self.end_turn_id, self.end_conv_id) if i is not None}

    def encode_prompt(self, messages, prompt="", system_prompt=None):
        return build_prompt_text(messages, prompt, self.conv, system_prompt=system_prompt)

    def prompt_ids(self, messages=None, prompt="", system_prompt=None):
        """Build prompt token IDs. For conv models, user text is encoded as ordinary bytes
        so special-token strings inside messages cannot become control tokens."""
        if not self.conv:
            text = self.encode_prompt(messages, prompt, system_prompt=system_prompt)
            return self.tokenizer.encode(text)

        if messages is not None:
            parsed = validate_messages(messages)
            if not parsed or parsed[-1]["role"] != "user":
                raise ValueError("messages must end with a user turn")
            turns = parsed
        else:
            turns = [{"role": "user", "content": prompt}]
        if system_prompt is None:
            turns = apply_system_prompt(turns)
        elif isinstance(system_prompt, str) and not system_prompt.strip():
            turns = list(turns)
        else:
            turns = apply_system_prompt(turns, system_prompt=system_prompt)

        st = self.tokenizer.special_tokens
        user_id = st["<|user|>"]
        asst_id = st["<|assistant|>"]
        end_turn_id = st["<|end_turn|>"]
        sep_ids = self.tokenizer.encode_ordinary("\n\n")

        ids = []
        for i, m in enumerate(turns):
            role = m["role"]
            content = (m.get("content") or "").strip()
            if i > 0:
                ids.extend(sep_ids)
            if role == "user":
                ids.append(user_id)
                ids.extend(self.tokenizer.encode_ordinary("\n" + content))
                ids.append(end_turn_id)
            else:
                ids.append(asst_id)
                ids.extend(self.tokenizer.encode_ordinary("\n" + content))
                ids.append(end_turn_id)
        ids.extend(sep_ids)
        ids.append(asst_id)
        ids.extend(self.tokenizer.encode_ordinary("\n"))
        return ids

    def _encode_ids(self, prompt_text=None, prompt_ids=None):
        import torch
        if prompt_ids is None:
            if prompt_text is None:
                raise ValueError("prompt_text or prompt_ids required")
            if self.conv:
                # Safety: do not allow user-supplied text to smuggle special tokens.
                ids = self.tokenizer.encode_ordinary(prompt_text)
            else:
                ids = self.tokenizer.encode(prompt_text)
        else:
            ids = list(prompt_ids)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        return ids, idx

    def stream_text(
        self,
        prompt_text=None,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        min_p=0.05,
        repetition_penalty=1.1,
        prompt_ids=None,
    ):
        """Yield decoded text pieces for a prompt without splitting UTF-8 characters."""
        from tokenizer import StreamingDecoder

        _, idx = self._encode_ids(prompt_text=prompt_text, prompt_ids=prompt_ids)
        decoder = StreamingDecoder(self.tokenizer)
        for tok_t in self.model.generate_stream(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
            vocab_mask_max=self.padded_vocab_max,
        ):
            piece = decoder.decode_token(tok_t.item())
            if piece:
                yield piece
        tail = decoder.flush()
        if tail:
            yield tail

    def generate_reply(
        self,
        prompt_text=None,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        min_p=0.05,
        repetition_penalty=1.1,
        prompt_ids=None,
    ):
        """Generate a complete reply text for a prompt."""
        ids, idx = self._encode_ids(prompt_text=prompt_text, prompt_ids=prompt_ids)
        out = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
            vocab_mask_max=self.padded_vocab_max,
        )
        gen_ids = out[0, idx.size(1):].tolist()
        response = self.tokenizer.decode(gen_ids)
        if self.conv:
            for stop_s in (self.end_turn_str, END_CONVERSATION):
                if stop_s and stop_s in response:
                    response = response.split(stop_s, 1)[0]
            response = response.strip()
        return response
