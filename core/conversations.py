"""Canonical conversation prompt for retained terminal chat clients."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ticker.tokenizer.chat import DEFAULT_SYSTEM_PROMPT  # noqa: E402

SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT
