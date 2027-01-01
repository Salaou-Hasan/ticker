"""Generate the Kaggle notebook for the V23 GRPO pilot.

The RL notebook is separate from the SFT notebook because it embeds the
verifier/reward/GRPO modules and launches ``grpo_trainer.py`` directly.
"""

from __future__ import annotations

import base64
import copy
import itertools
import json
import os
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join("kaggle", "v23_rl", "kaggle_grpo.ipynb")

MODULE_SOURCES = {
    "config.py": "core/config.py",
    "muon.py": "core/muon.py",
    "model.py": "core/model.py",
    "tokenizer.py": "core/tokenizer.py",
    "conversations.py": "core/conversations.py",
    "telemetry.py": "core/telemetry.py",
    "chat_inference.py": "core/chat_inference.py",
    "checkpoint_store.py": "core/checkpoint_store.py",
    "script_utils.py": "core/script_utils.py",
    "targeted_sft.py": "data/targeted_sft.py",
    "targeted_verify.py": "data/targeted_verify.py",
    "rl_prompts.py": "data/rl_prompts.py",
    "code_sandbox.py": "benchmarks/code_sandbox.py",
    "rl_rewards.py": "training/rl_rewards.py",
    "grpo_losses.py": "training/grpo_losses.py",
    "grpo_trainer.py": "training/grpo_trainer.py",
}

cells = []
_id_iter = itertools.count()


def _id():
    return f"cell{next(_id_iter):04d}"


def md(text):
    cells.append({
        "cell_type": "markdown",
        "id": _id(),
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")],
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "id": _id(),
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in text.split("\n")],
    })


def read_source(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


_BENCHMARK_BYTES = open(os.path.join(ROOT, "benchmarks", "benchmark.jsonl"), "rb").read()
_BENCHMARK_B85 = base64.b85encode(zlib.compress(_BENCHMARK_BYTES, 9)).decode("ascii")


def build_notebook():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": copy.deepcopy(cells),
    }
    return nb


md(r"""# Ticker V23 - Verifiable-Reward GRPO Pilot

This notebook launches the first V23 RL pilot from the completed **V22b best**
SFT checkpoint. It uses deterministic verifiers for coding, math, logic, and
instruction following; group-relative GRPO advantages; and the required graded
repetition/truncation penalty.

**Pilot scope:** 100 optimizer steps, 4 prompts/step, group size 4, single T4 GPU
for the first rollout/update path. The second T4 is unused until DDP is added
after the pilot is stable. Checkpoints are written as
`Ticker_V23_latest/best/final.pt`; V22b/V22/V21/V20 files are never overwritten.

The V22b kernel output is attached as a kernel source and supplies
`Ticker_V22b_best.pt` under `/kaggle/input`.""")

code("!pip install -q tiktoken")

for module_name, source_rel in MODULE_SOURCES.items():
    code(f"%%writefile /kaggle/working/{module_name}\n" + read_source(source_rel))

code(r"""# Write the canonical benchmark so RL prompt decontamination runs in Kaggle.
import base64 as _b64
import os as _os
import zlib as _zlib

_BENCH_B85 = "__BENCH_B85__"
_os.makedirs("/kaggle/working/benchmarks", exist_ok=True)
with open("/kaggle/working/benchmarks/benchmark.jsonl", "wb") as _f:
    _f.write(_zlib.decompress(_b64.b85decode(_BENCH_B85)))
print("benchmark references written")
""".replace("__BENCH_B85__", _BENCHMARK_B85))

code(r"""# ===================== LOCATE V22b INIT/REFERENCE CHECKPOINT =====================
import glob
import os
import shutil

WORK_DIR = "/kaggle/working"
os.makedirs(WORK_DIR, exist_ok=True)
dst = os.path.join(WORK_DIR, "Ticker_V22b_best.pt")

if not os.path.exists(dst):
    matches = sorted(glob.glob("/kaggle/input/**/Ticker_V22b_best.pt", recursive=True))
    print("V22b checkpoint matches:", matches)
    if not matches:
        raise FileNotFoundError("Attach hasansalaou/ticker-v22b-sft as a kernel source or upload Ticker_V22b_best.pt")
    shutil.copy2(matches[0], dst)

print("using checkpoint:", dst, os.path.getsize(dst) / 1e9, "GB")""")

code(r"""# ===================== V23 GRPO 100-STEP PILOT =====================
# The trainer prints LIVE_STATUS / LIVE_METRIC / LIVE_EVAL / LIVE_DONE lines for
# the Kaggle log bridge. It writes rl_metrics.json and Ticker_V23_*.pt.
import subprocess
import sys

rl_cmd = [
    sys.executable, "grpo_trainer.py",
    "--work-dir", "/kaggle/working",
    "--init-checkpoint", "Ticker_V22b_best.pt",
    "--reference-checkpoint", "Ticker_V22b_best.pt",
    "--pilot",
    "--steps", "100",
    "--lr", "1e-5",
    "--kl-guard", "0.5",
    "--group-size", "4",
    "--prompts-per-step", "4",
    "--prompt-per-category", "500",
    "--eval-limit", "20",
    "--eval-interval", "50",
    "--save-interval", "100",
    "--device", "cuda",
]
print("launching:", " ".join(rl_cmd), flush=True)
subprocess.run(rl_cmd, check=True)""")

md(r"""## After the pilot

1. Download `Ticker_V23_best.pt`, `Ticker_V23_final.pt`, `rl_metrics.json`, and the log.
2. Run the canonical benchmark locally into `benchmarks/v23/`.
3. Compare verifier pass rate, repetition/truncation, KL, benchmark mean, and coding/math/logic scores against V22b.
4. Do not launch the full 1,000–2,000-step run until the pilot shows stable rewards, no checkpoint/resume bug, and no benchmark regression.""")


def main():
    out_path = os.path.join(ROOT, OUTPUT)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(build_notebook(), f, indent=1, ensure_ascii=False)
    print("wrote", out_path)
    print("cells:", len(cells), "modules:", len(MODULE_SOURCES))


if __name__ == "__main__":
    main()
