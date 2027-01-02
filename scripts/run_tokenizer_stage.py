"""Run tokenizer sample construction then tokenizer training in one Kaggle job."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_tokenizer_sample import main as sample_main  # noqa: E402
from train_tokenizer import main as train_main  # noqa: E402
from ticker.telemetry import begin_stage, emit_status, read_git_sha  # noqa: E402

RUN_ID = "ticker-v0-tokenizer"
STAGE = "tokenizer"


def main() -> int:
    begin_stage(
        run_id=RUN_ID, stage=STAGE, status="preparing",
        model="Ticker v0", model_version="ticker-v0",
        git_sha=read_git_sha(ROOT),
        detail="building tokenizer training sample and 32,768-token BPE",
    )
    rc = sample_main()
    if rc != 0:
        emit_status(run_id=RUN_ID, stage=STAGE, status="error",
                    model="Ticker v0", model_version="ticker-v0",
                    detail=f"tokenizer sample stage exited with {rc}")
        return rc
    rc = train_main()
    emit_status(run_id=RUN_ID, stage=STAGE,
                status="done" if rc == 0 else "error",
                model="Ticker v0", model_version="ticker-v0",
                detail="tokenizer frozen" if rc == 0 else f"tokenizer training exited with {rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
