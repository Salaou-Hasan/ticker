import copy
import itertools
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_OUTPUTS = ("kaggle_train.ipynb", os.path.join("kaggle_kernel", "kaggle_train.ipynb"))
REPO_MODULES = (
    "config.py",
    "muon.py",
    "model.py",
    "tokenizer.py",
    "conversations.py",
    "data_cache.py",
    "evaluation.py",
    "telemetry.py",
    "chat_inference.py",
    "checkpoint_store.py",
    "data_plan.py",
    "eval_runner.py",
    "data_prep.py",
    "kaggle_launch.py",
    "kaggle_trainer.py",
)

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


def _read_py(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def build_notebook():
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": copy.deepcopy(cells),
    }


md("""# Ticker V20 — Continuation Pretrain + Expanded SFT (Kaggle GPU T4 x2)

Continue training **Ticker**, a ~114M parameter GPT (`SwiGLU 2048`, `QK-Norm`,
`GQA`, `RoPE` with document reset, padded vocab `50304`, fixed `BLOCK_SIZE=1024`),
using a **two-stage pipeline**:

1. **Stage 1 — Continuation Pretrain** (`all_tokens`): warm-start from the V19
   pretrain best checkpoint and stream **1B fresh** FineWeb-Edu prose tokens
   (skipping the V19 slice), tokenized into sharded uint16 mmap caches with
   `<|end_conversation|>` doc boundaries, pure PyTorch (no NumPy).
2. **Stage 2 — SFT** (`assistant_only`, 2x V19 token budget): expanded,
   deduplicated dialogues (curated + OASST1 + Alpaca + Dolly + UltraChat) mixed
   with 10% prose replay, initialized from `Ticker_V20_pretrain_best.pt`.
   Prose validation loss (`val_loss_prose`) is tracked alongside chat loss.

Outputs are versioned as `Ticker_V20_latest.pt`, `Ticker_V20_best.pt`,
`Ticker_V20_final.pt` (pretrain artifacts keep the `Ticker_V20_pretrain_*` prefix).

**Before running:** Settings → Accelerator → GPU T4 x2. Enable Internet.
Attach the `ticker-pretrain-ckpt` dataset to seed the V19 checkpoint (or set
`PREBUILT_CKPT_DIR`); optional `PREBUILT_CACHE_DIR` reuses pre-tokenized caches.""")

code("""# Install dependencies not pre-installed on Kaggle
!pip install -q tiktoken datasets
!pip install -q cut-cross-entropy==25.1.1 || true
!pip install -q liger-kernel==0.8.7 || true""")

# Write canonical repo modules so the notebook uses the exact same code (zero duplication).
for _mod_name in REPO_MODULES:
    code(f"%%writefile /kaggle/working/{_mod_name}\n" + _read_py(_mod_name))

code(r"""# ===================== CONFIG =====================
import os, json, sys, random, time

WORK_DIR = "/kaggle/working"
sys.path.insert(0, WORK_DIR)

try:
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass

# Hyperparameters and stage presets live in config.py (single source of truth).
import config as cfg
from kaggle_launch import prepare_stage_configs

MODEL_NAME = cfg.MODEL_NAME
MODEL_VERSION = cfg.MODEL_VERSION
DATA_DIR = os.path.join(WORK_DIR, "data")
# Point to an attached Kaggle Dataset directory to reuse pre-tokenized uint16 shards.
PREBUILT_CACHE_DIR = os.environ.get("PREBUILT_CACHE_DIR", "")
# Optional attached checkpoint dataset to resume V20 stages / seed the V19 init.
PREBUILT_CKPT_DIR = os.environ.get("PREBUILT_CKPT_DIR", "")
CACHE_ROOT = PREBUILT_CACHE_DIR if (PREBUILT_CACHE_DIR and os.path.exists(PREBUILT_CACHE_DIR)) else os.path.join(WORK_DIR, "token_cache")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CACHE_ROOT, exist_ok=True)

MODEL_CFG = cfg.model_config(max_seq=cfg.BLOCK_SIZE)
VAL_FRACTION = cfg.VAL_FRACTION
SEED = cfg.SEED
COMPILE = True
RUN_ID = os.environ.get("TICKER_RUN_ID") or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{random.randrange(16**6):06x}"
print("model:", MODEL_NAME, "version:", MODEL_VERSION, "run:", RUN_ID)
print("final checkpoints:", cfg.versioned_filenames(MODEL_VERSION))
print("LIVE_STATUS " + json.dumps({"status": "preparing", "model": MODEL_NAME, "model_version": MODEL_VERSION, "stage": "pretrain_cont", "run_id": RUN_ID}), flush=True)

# Throughput tuning by GPU (keeps effective tokens/step high, stays OOM-safe).
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print("torch:", torch.__version__, "device:", device, "cache:", CACHE_ROOT)
gpu_names = []
total_vram_gb = 0.0
if device == "cuda":
    n = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n)]
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) / 1e9
    print("gpus:", n, gpu_names, "total_vram_gb:", round(total_vram_gb, 2))

stage_configs = prepare_stage_configs(
    WORK_DIR, CACHE_ROOT, model_name=MODEL_NAME, device=device, gpu_names=gpu_names, compile=COMPILE, run_id=RUN_ID
)
PRETRAIN_512_CONFIG = stage_configs["pretrain_512"]
PRETRAIN_1024_CONFIG = stage_configs["pretrain_1024"]
PRETRAIN_CONT_CONFIG = stage_configs["pretrain_cont"]
SFT_CONFIG = stage_configs["sft"]
print("stage configs:")
for name, c, seq in [
    ("pretrain_512", PRETRAIN_512_CONFIG, 512),
    ("pretrain_1024", PRETRAIN_1024_CONFIG, 1024),
    ("pretrain_cont", PRETRAIN_CONT_CONFIG, 1024),
    ("sft", SFT_CONFIG, 1024),
]:
    print(name, "bs", c["batch_size"], "ga", c["grad_accum"], "seq", seq,
          "tokens/step", c.get("tokens_per_step"), "max_steps", c["max_steps"],
          "out", c["best_file"])""")

code(r"""# Load canonical modules
sys.path.insert(0, WORK_DIR)
from model import GPT
from tokenizer import ConversationalTokenizer
from data_cache import build_cache, build_text_cache
from data_prep import prepare_caches""")

code(r"""# ===================== STREAMING DATA PREP (PURE PYTORCH, PRE-TOKENIZED CACHES) =====================
prepare_caches(
    PRETRAIN_CONT_CONFIG["train_cache_dir"],
    PRETRAIN_CONT_CONFIG["val_cache_dir"],
    SFT_CONFIG["train_cache_dir"],
    SFT_CONFIG["val_cache_dir"],
    model_name=MODEL_NAME,
    model_version=MODEL_VERSION,
    seed=SEED,
    val_fraction=VAL_FRACTION,
)""")

code(r"""# ===================== SEED CHECKPOINTS + LAUNCH V20 TRAINING (DDP ON T4 x2) =====================
from kaggle_launch import seed_checkpoints, run_stage

seed_checkpoints(WORK_DIR, model_version=MODEL_VERSION, ckpt_dir=PREBUILT_CKPT_DIR)
run_stage(os.path.join(WORK_DIR, "pretrain_cont_config.json"), "stage1c_pretrain_cont", WORK_DIR)
run_stage(os.path.join(WORK_DIR, "sft_config.json"), "stage2_sft", WORK_DIR)""")

code(r"""# ===================== SAMPLE GENERATION =====================
from evaluation import generate_samples, avg_repetition

tok = ConversationalTokenizer()
_vfiles = cfg.versioned_filenames(MODEL_VERSION)
best_ckpt_path = os.path.join(WORK_DIR, _vfiles["best"])
if not os.path.exists(best_ckpt_path):
    best_ckpt_path = os.path.join(WORK_DIR, _vfiles["final"])
print("sample checkpoint:", best_ckpt_path, flush=True)
best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
m = GPT(**best_ckpt["config"]).to(device)
m.load_state_dict(best_ckpt["model_state"])
m = m.to(torch.float16 if device == "cuda" else torch.float32).eval()

samples = generate_samples(m, tok, device=device, max_new_tokens=96, repetition_penalty=1.1, min_p=0.05)
print(f"avg repetition: {avg_repetition(samples):.4f}\n")
for s in samples:
    print("User:", s["prompt"])
    print("Bot:", s["response"])
    print()""")

md("""## After training

1. Download `Ticker_V20_best.pt`, `Ticker_V20_latest.pt`, `Ticker_V20_final.pt`
   (and `metrics.json`) from the Output tab.
2. Chat locally with streaming + multi-turn history:
   ```bash
   CKPT=Ticker_V20_best.pt python serve_local.py
   ```
3. Serve metrics + streaming `/generate` locally with `python serve_api.py`, then
   run the Next.js dashboard (`cd dashboard && npm run dev`) and open
   `http://localhost:3000`.

## Notes
- Pure PyTorch/CUDA (zero NumPy): batched fp16 Newton-Schulz Muon + fused AdamW, `fp16` + `GradScaler`, fused linear cross-entropy (cut-cross-entropy on Ampere+, Liger Triton on T4, chunked fallback otherwise), fp16 residual stream, `RMSNorm` with fp32 internal accumulation, QK-Norm, dropout=0, fused compile, and streaming pre-tokenized mmap caches.
- Continuation pretrain skips the V19 FineWeb-Edu slice, streams 1.05B fresh tokens (2% val) through strict quality filters and exact dedupe, tokenizes in batches, and writes sharded uint16 caches. Fixed `BLOCK_SIZE=1024`.
- SFT expands UltraChat to 180M tokens (2x V19 token budget overall), uses deduplicated source-balanced dialogues, and mixes one prose replay microbatch every 10 microbatches. `val_loss_prose` and `val_loss_chat` are both evaluated each interval.
- Versioned checkpoints: `Ticker_V20_pretrain_latest/best/final.pt` for Stage 1c and `Ticker_V20_latest/best/final.pt` for Stage 2.
- Training resumes cleanly from the versioned latest checkpoints; attach them as a Kaggle Dataset to resume across sessions.
- Save `token_cache/` as a Kaggle Dataset and set `PREBUILT_CACHE_DIR` to skip re-tokenizing on restarts.""")


if __name__ == "__main__":
    nb = build_notebook()
    for out_rel in NOTEBOOK_OUTPUTS:
        out_path = os.path.join(ROOT, out_rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("wrote", out_path)
    print("cells:", len(nb["cells"]))
