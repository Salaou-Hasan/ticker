"""Run tokenizer sample construction then tokenizer training in one Kaggle job."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_tokenizer_sample import main as sample_main  # noqa: E402
from train_tokenizer import main as train_main  # noqa: E402


def main() -> int:
    rc = sample_main()
    if rc != 0:
        return rc
    return train_main()


if __name__ == "__main__":
    raise SystemExit(main())
