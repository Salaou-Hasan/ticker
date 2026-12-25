"""Conversational tokenizer built on tiktoken GPT-2 with genuine special tokens."""

import hashlib
import json
import os

import tiktoken
from tiktoken.core import Encoding

TOKENIZER_VERSION = "1.1.0"

SPECIAL_TOKENS = {
    "<|user|>": 50257,
    "<|assistant|>": 50258,
    "<|end_turn|>": 50259,
    "<|end_conversation|>": 50260,
}

BASE_ENCODING = "gpt2"
VOCAB_SIZE = 50257 + len(SPECIAL_TOKENS)


class ConversationalTokenizer:
    def __init__(self, base_encoding=BASE_ENCODING):
        self.base_name = base_encoding
        self.base = tiktoken.get_encoding(base_encoding)
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.special_token_set = set(self.special_tokens)
        self._encoding = Encoding(
            name=f"ticker_conv_{TOKENIZER_VERSION}",
            pat_str=self.base._pat_str,
            mergeable_ranks=self.base._mergeable_ranks,
            special_tokens=self.special_tokens,
        )

    @property
    def n_vocab(self):
        return self._encoding.n_vocab

    def encode(self, text, allowed_special="all"):
        return list(self._encoding.encode(text, allowed_special=allowed_special))

    def decode(self, ids):
        return self._encoding.decode(list(ids))

    def is_special_token(self, token_id):
        return token_id in self.special_tokens.values()

    def token_name(self, token_id):
        for name, value in self.special_tokens.items():
            if value == token_id:
                return name
        return None

    def fingerprint(self):
        payload = {
            "version": TOKENIZER_VERSION,
            "base": self.base_name,
            "special_tokens": self.special_tokens,
            "n_vocab": self.n_vocab,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": TOKENIZER_VERSION,
                    "base_encoding": self.base_name,
                    "special_tokens": self.special_tokens,
                    "fingerprint": self.fingerprint(),
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != TOKENIZER_VERSION:
            raise ValueError(
                f"Tokenizer version mismatch: file={data.get('version')} code={TOKENIZER_VERSION}"
            )
        obj = cls(base_encoding=data.get("base_encoding", BASE_ENCODING))
        if data.get("special_tokens") != obj.special_tokens:
            raise ValueError("Tokenizer special tokens mismatch")
        return obj

    def __eq__(self, other):
        return isinstance(other, ConversationalTokenizer) and self.fingerprint() == other.fingerprint()