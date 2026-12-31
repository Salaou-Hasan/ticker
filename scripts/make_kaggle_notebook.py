import base64
import copy
import itertools
import json
import os
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK_OUTPUTS = (os.path.join("kaggle", "v22b_sft", "kaggle_train.ipynb"),)
# Flat Kaggle runtime module name -> organized local source path. The notebook
# still writes every module to /kaggle/working/<flat-name>; only the repository
# source layout is categorized.
MODULE_SOURCES = {
    "config.py": "core/config.py",
    "muon.py": "core/muon.py",
    "model.py": "core/model.py",
    "tokenizer.py": "core/tokenizer.py",
    "conversations.py": "core/conversations.py",
    "evaluation.py": "core/evaluation.py",
    "telemetry.py": "core/telemetry.py",
    "chat_inference.py": "core/chat_inference.py",
    "checkpoint_store.py": "core/checkpoint_store.py",
    "eval_runner.py": "core/eval_runner.py",
    "data_cache.py": "data/data_cache.py",
    "data_plan.py": "data/data_plan.py",
    "targeted_sft.py": "data/targeted_sft.py",
    "data_prep.py": "data/data_prep.py",
    "kaggle_launch.py": "training/kaggle_launch.py",
    "kaggle_trainer.py": "training/kaggle_trainer.py",
}
REPO_MODULES = tuple(MODULE_SOURCES)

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


def _read_py(module_name):
    rel_path = MODULE_SOURCES.get(module_name, module_name)
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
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


md(r"""# Ticker V22b - Corrected SFT Mix v8 (Kaggle GPU T4 x2, SFT-only)

Run **Ticker V22b** SFT, a ~114M parameter GPT (SwiGLU 2048, QK-Norm,
GQA, RoPE, padded vocab 50304, fixed BLOCK_SIZE=1024), starting from the
V20 pretrain base.

**This run is SFT-only** (no continuation pretrain). It is the corrected V22
rerun after the V22 verifier/holdout/mix diagnosis:

1. **Stage 2 - SFT** (assistant_only, 1.5x V21 token budget / 3x V19 base, recipe
   sft_mix_v8): broad chat (curated + OASST1 + Alpaca + Dolly + UltraChat
   capped at 45M tokens, 23% share) mixed with verified targeted supervision
   (compositional cross-skill tasks, instruction following, reading
   comprehension, summarization, math, logic, coding, science, uncertainty,
   general knowledge, memory; 77% share). V22b restores V21-level budgets for
   coding, science, GK, instruction, uncertainty, and memory. Distinct-skill
   and fact/concept families (coding, instruction, math, logic, RC, memory,
   uncertainty, compositional, GK, and science) stay in training and use
   prompt-key validation; only redundant summary passage variants are held out
   for OOD validation. The V21 repeat ceiling is restored for finite pools.
   Data is benchmark-decontaminated, with 10% prose replay. The canonical
   system prompt is prepended to the first user turn in training data, chat
   runtime, and benchmark evaluation.

Outputs are versioned as Ticker_V22b_latest.pt, Ticker_V22b_best.pt,
Ticker_V22b_final.pt plus Kaggle metrics.json / log.txt. **V22/V21/V20 checkpoints are not overwritten.**

**Before running:** Settings -> Accelerator -> GPU T4 x2. Enable Internet.
Attach a dataset containing Ticker_V20_pretrain_best.pt (or set
PREBUILT_CKPT_DIR); optional PREBUILT_CACHE_DIR reuses pre-tokenized caches.
The SFT cache is recipe-fingerprinted, so v8 will not reuse an older v5/v6/v7 cache.""")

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
# Optional attached checkpoint dataset containing Ticker_V20_pretrain_best.pt (SFT init).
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
print("LIVE_STATUS " + json.dumps({"status": "preparing", "model": MODEL_NAME, "model_version": MODEL_VERSION, "stage": "sft", "run_id": RUN_ID}), flush=True)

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
SFT_CONFIG = stage_configs["sft"]
print("SFT config:")
print("sft", "bs", SFT_CONFIG["batch_size"], "ga", SFT_CONFIG["grad_accum"], "seq", 1024,
      "tokens/step", SFT_CONFIG.get("tokens_per_step"), "max_steps", SFT_CONFIG["max_steps"],
      "init", SFT_CONFIG.get("init_from"), "out", SFT_CONFIG["best_file"])""")

code(r"""# Load canonical modules
sys.path.insert(0, WORK_DIR)
from model import GPT
from tokenizer import ConversationalTokenizer
from data_cache import build_cache, build_text_cache
from data_prep import prepare_caches""")

_BENCH_BYTES = open(os.path.join(ROOT, "benchmarks", "benchmark.jsonl"), "rb").read()
_BENCH_B85 = base64.b85encode(zlib.compress(_BENCH_BYTES, 9)).decode("ascii")
code(r"""# Write benchmark references so SFT cache construction decontaminates every source.
import base64 as _b64
import os as _os
import zlib as _zlib

_BENCH_B85 = "__BENCH_B85__"
_os.makedirs("/kaggle/working/benchmarks", exist_ok=True)
with open("/kaggle/working/benchmarks/benchmark.jsonl", "wb") as _f:
    _f.write(_zlib.decompress(_b64.b85decode(_BENCH_B85)))
""".replace("__BENCH_B85__", _BENCH_B85))

code(r"""# ===================== STREAMING DATA PREP (PURE PYTORCH, PRE-TOKENIZED CACHES) =====================
# SFT-only V22b: build/reuse the recipe-fingerprinted SFT cache (+ prose replay val cache if needed).
from tokenizer import ConversationalTokenizer
from data_prep import prepare_sft_cache
tok = ConversationalTokenizer()
prepare_sft_cache(tok, SFT_CONFIG["train_cache_dir"], SFT_CONFIG["val_cache_dir"], seed=SEED, val_fraction=VAL_FRACTION)
# Prose replay cache is required by SFT (one replay microbatch every N). Reuse if present.
replay_train = SFT_CONFIG.get("prose_replay_train_cache_dir")
replay_val = SFT_CONFIG.get("prose_replay_val_cache_dir")
if replay_train and replay_val and (not os.path.exists(os.path.join(replay_train, "metadata.json")) or not os.path.exists(os.path.join(replay_val, "metadata.json"))):
    from data_prep import prepare_pretrain_cont_cache
    print("[data] building prose replay cache for SFT replay...", flush=True)
    prepare_pretrain_cont_cache(tok, replay_train, replay_val, seed=SEED, val_fraction=VAL_FRACTION)
print("[data] SFT caches ready", flush=True)
print("LIVE_STATUS " + json.dumps({"status": "data_ready", "model": MODEL_NAME, "model_version": MODEL_VERSION, "stage": "sft", "run_id": RUN_ID}), flush=True)""")

code(r"""# ===================== SEED CHECKPOINTS + LAUNCH V22b SFT (DDP ON T4 x2) =====================
from kaggle_launch import seed_checkpoints, run_stage

seed_checkpoints(WORK_DIR, model_version=MODEL_VERSION, ckpt_dir=PREBUILT_CKPT_DIR)
# SFT-only V22b run: start from Ticker_V20_pretrain_best.pt (seeded above).
run_stage(os.path.join(WORK_DIR, "sft_config.json"), "stage2_sft_v22b_sft_mix_v8", WORK_DIR)""")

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

1. Download `Ticker_V22b_best.pt`, `Ticker_V22b_latest.pt`, `Ticker_V22b_final.pt`
   (and `metrics.json`) from the Output tab.
2. Chat locally with streaming + multi-turn history:
   ```bash
   CKPT=checkpoints/Ticker_V22b_best.pt python serving/serve_local.py
   ```
3. Serve metrics + streaming `/generate` locally with `python serving/serve_api.py`, then
   run the Next.js dashboard (`cd dashboard && npm run dev`) and open
   `http://localhost:3000`.

## Notes
- Pure PyTorch/CUDA (zero NumPy): batched fp16 Newton-Schulz Muon + fused AdamW, `fp16` + `GradScaler`, fused linear cross-entropy (cut-cross-entropy on Ampere+, Liger Triton on T4, chunked fallback otherwise), fp16 residual stream, `RMSNorm` with fp32 internal accumulation, QK-Norm, dropout=0, fused compile, and streaming pre-tokenized mmap caches.
- SFT-only V22b: no continuation pretrain. The run warms from `Ticker_V20_pretrain_best.pt` and keeps fixed `BLOCK_SIZE=1024`.
- SFT (`sft_mix_v8`, 1.5x V21 token budget) caps UltraChat at 45M tokens and mixes deduplicated broad chat with deterministic, verifier-checked targeted sources (77% of the mix). v8 is the corrected V22 mix: fixed coding verifier builtins, skill-protected family holdout (whole-family OOD only for redundant summary passage variants), restored V21-level verification-domain budgets, and V21 repeat ceiling for finite pools. Data is decontaminated against `benchmarks/benchmark.jsonl` by exact match and 5-gram overlap. It mixes one prose replay microbatch every 10 microbatches; `val_loss_prose` and `val_loss_chat` are both evaluated each interval.
- The canonical system prompt is embedded in the first user turn for SFT training, local/API chat, and benchmark evaluation via the shared helper in `conversations.py`.
- Versioned checkpoints: `Ticker_V22b_latest/best/final.pt` for SFT (V22/V21/V20 checkpoints remain untouched).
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
