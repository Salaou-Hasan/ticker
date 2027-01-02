"""From-scratch byte-level BPE tokenizer with explicit chat special tokens."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from ..config import ConfigError

VOCAB_SIZE = 32768
SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
    "<|end_conversation|>",
]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SYSTEM_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
END_TURN_ID = 6
END_CONVERSATION_ID = 7
SPECIAL_TOKEN_IDS = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TickerTokenizer:
    def __init__(self, tok: Tokenizer, meta: dict | None = None):
        self._tok = tok
        self.meta = meta or {}
        self._ensure_specials()

    def _ensure_specials(self) -> None:
        vocab = self._tok.get_vocab()
        for tok, expected_id in SPECIAL_TOKEN_IDS.items():
            if vocab.get(tok) != expected_id:
                raise ConfigError(f"special token {tok} must have id {expected_id}, got {vocab.get(tok)}")
        if self._tok.get_vocab_size() != VOCAB_SIZE:
            raise ConfigError(f"vocab size must be {VOCAB_SIZE}, got {self._tok.get_vocab_size()}")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        out_dir: str | Path,
        *,
        vocab_size: int = VOCAB_SIZE,
        min_frequency: int = 2,
        sample_manifest: dict | None = None,
    ) -> "TickerTokenizer":
        if vocab_size != VOCAB_SIZE:
            raise ConfigError(f"baseline tokenizer vocab_size must be {VOCAB_SIZE}")
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens([
            AddedToken(s, special=True, normalized=False) for s in SPECIAL_TOKENS
        ])
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        vocab = tok.get_vocab()
        for s, expected_id in SPECIAL_TOKEN_IDS.items():
            if vocab.get(s) != expected_id:
                raise ConfigError(f"trained tokenizer special token {s} got id {vocab.get(s)}")
        if tok.get_vocab_size() != vocab_size:
            raise ConfigError(
                f"tokenizer produced vocabulary {tok.get_vocab_size()}, expected {vocab_size}; "
                "provide a larger/more diverse training sample"
            )
        wrapper = cls(tok)
        wrapper.save(out_dir, sample_manifest=sample_manifest)
        return wrapper

    def save(self, out_dir: str | Path, *, sample_manifest: dict | None = None) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tok_json = out / "tokenizer.json"
        self._tok.save(str(tok_json))
        special = {
            "tokens": SPECIAL_TOKENS,
            "ids": SPECIAL_TOKEN_IDS,
            "pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID,
        }
        (out / "special_tokens.json").write_text(json.dumps(special, indent=2), encoding="utf-8")
        meta = {
            "version": "1.0.0",
            "vocab_size": self._tok.get_vocab_size(),
            "language": "en",
            "tokenizer_type": "byte_level_bpe",
            "special_tokens": SPECIAL_TOKEN_IDS,
            "tokenizer_sha256": _sha256_file(tok_json),
            "sample_manifest": sample_manifest or {},
        }
        self.meta = meta
        (out / "tokenizer_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, tokenizer_dir: str | Path) -> "TickerTokenizer":
        d = Path(tokenizer_dir)
        tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        meta = {}
        cfg_path = d / "tokenizer_config.json"
        if cfg_path.exists():
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            expected = meta.get("tokenizer_sha256")
            actual = _sha256_file(d / "tokenizer.json")
            if expected and expected != actual:
                raise ConfigError(f"tokenizer hash mismatch: expected {expected}, got {actual}")
        return cls(tok, meta)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def batch_encode(self, texts: list[str]) -> list[list[int]]:
        return [enc.ids for enc in self._tok.encode_batch(texts, add_special_tokens=False)]

    def encode_iter(self, texts: Iterable[str]) -> Iterator[list[int]]:
        for t in texts:
            yield self.encode(t)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    def token_to_id(self, token: str) -> int:
        return self._tok.token_to_id(token)
