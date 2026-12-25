import json
import os
import uuid

cells = []


def _id():
    return uuid.uuid4().hex[:8]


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
    with open(path, encoding="utf-8") as f:
        return f.read()


md("""# Ticker — Two-Stage From-Scratch Conversational AI (Kaggle GPU T4 x2)

Train **Ticker**, a ~114M parameter GPT (`SwiGLU 2048`, `QK-Norm`, `FP32 RMSNorm`,
`GQA`, `RoPE` with document reset, padded vocab `50304`, `BLOCK_SIZE=1024`),
using a **two-stage pipeline**:

1. **Stage 1 — Pretrain** (`all_tokens`): FineWeb-Edu sample prose (with WikiText-103 fallback)
   stored in sharded `uint16` memmap caches with `<|end_conversation|>` doc boundaries.
2. **Stage 2 — SFT** (`assistant_only`): OpenAssistant + Alpaca + UltraChat 200k
   structured multi-turn dialogues, initialized from Stage 1 `best.pt`.

**Before running:** Settings → Accelerator → GPU T4 x2. Enable Internet.
Optional: attach a pre-tokenized Kaggle Dataset via `PREBUILT_CACHE_DIR` to skip data prep.""")

code("""# Install dependencies not pre-installed on Kaggle
!pip install -q tiktoken datasets""")

code(r"""# ===================== CONFIG =====================
import os, json, sys, random

try:
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass

MODEL_NAME = "Ticker"
WORK_DIR = "/kaggle/working"
DATA_DIR = os.path.join(WORK_DIR, "data")
# Point to an attached Kaggle Dataset directory to reuse pre-tokenized uint16 shards.
PREBUILT_CACHE_DIR = os.environ.get("PREBUILT_CACHE_DIR", "")
CACHE_ROOT = PREBUILT_CACHE_DIR if (PREBUILT_CACHE_DIR and os.path.exists(PREBUILT_CACHE_DIR)) else os.path.join(WORK_DIR, "token_cache")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CACHE_ROOT, exist_ok=True)

MODEL_CFG = {
    "vocab_size": 50304,  # padded from 50261 to multiple of 64
    "max_seq": 512,       # Stage 1a fast pretrain; Stage 1b & SFT extend to 1024
    "n_layer": 12,
    "n_head": 12,
    "n_kv_head": 4,
    "dim": 768,
    "mlp_hidden": 2048,
    "dropout": 0.1,
    "qk_norm": True,
    "rope_base": 10000.0,
    "grad_checkpoint": False,
}
MODEL_CFG_1024 = {**MODEL_CFG, "max_seq": 1024}

# Stage 1: Sequence-length curriculum pretraining (~131k tok/step across T4 x2)
PRETRAIN_MAX_TOKENS = 200_000_000
PRETRAIN_512_STEPS = 4000
PRETRAIN_1024_STEPS = 1000
# Stage 2: SFT (assistant_only loss masking)
ULTRACHAT_EXAMPLES = 200_000
SFT_STEPS = 1000
VAL_FRACTION = 0.02
SEED = 1337
COMPILE = True

PRETRAIN_512_CONFIG = {
    "model_name": MODEL_NAME,
    "stage": "pretrain_512",
    "model": MODEL_CFG,
    "batch_size": 16,
    "grad_accum": 8,
    "lr": 6e-4,
    "min_lr": 1.5e-4,
    "warmup_steps": 300,
    "max_steps": PRETRAIN_512_STEPS,
    "eval_interval": 250,
    "eval_batches": 30,
    "save_interval": 500,
    "grad_clip": 1.0,
    "weight_decay": 0.1,
    "seed": SEED,
    "compile": COMPILE,
    "use_doc_mask": False,  # keep fused causal SDPA fast on T4 SM 7.5
    "doc_boundary_id": 50260,
    "eval_samples": False,
    "eval_samples_interval": 1000,
    "eval_samples_limit": 4,
    "eval_max_new_tokens": 48,
    "eval_temperature": 0.8,
    "eval_top_k": 50,
    "eval_top_p": 0.95,
    "eval_min_p": 0.05,
    "eval_repetition_penalty": 1.1,
    "work_dir": WORK_DIR,
    "data_dir": DATA_DIR,
    "train_cache_dir": os.path.join(CACHE_ROOT, "pretrain_train"),
    "val_cache_dir": os.path.join(CACHE_ROOT, "pretrain_val"),
    "val_cache_dirs": {
        "prose": os.path.join(CACHE_ROOT, "pretrain_val"),
        "chat": os.path.join(CACHE_ROOT, "sft_val"),
    },
    "metrics_file": "metrics.json",
    "latest_file": "latest_pretrain_512.pt",
    "best_file": "best_pretrain_512.pt",
    "final_file": "final_pretrain_512.pt",
    "tokenizer_version": "1.1.0",
    "loss_mode": "all_tokens",
    "checkpoint_version": "3.0.0",
}

PRETRAIN_1024_CONFIG = {
    **PRETRAIN_512_CONFIG,
    "stage": "pretrain_1024",
    "model": MODEL_CFG_1024,
    "batch_size": 8,
    "grad_accum": 8,
    "lr": 1.5e-4,
    "min_lr": 6e-5,
    "warmup_steps": 50,
    "max_steps": PRETRAIN_1024_STEPS,
    "eval_samples": True,
    "eval_samples_interval": 500,
    "init_from": os.path.join(WORK_DIR, "best_pretrain_512.pt"),
    "latest_file": "latest_pretrain.pt",
    "best_file": "best_pretrain.pt",
    "final_file": "final_pretrain.pt",
}

SFT_CONFIG = {
    **PRETRAIN_1024_CONFIG,
    "stage": "sft",
    "lr": 1e-4,
    "min_lr": 1e-5,
    "warmup_steps": 100,
    "max_steps": SFT_STEPS,
    "eval_interval": 100,
    "save_interval": 250,
    "eval_samples": True,
    "eval_samples_interval": 250,
    "train_cache_dir": os.path.join(CACHE_ROOT, "sft_train"),
    "val_cache_dir": os.path.join(CACHE_ROOT, "sft_val"),
    "init_from": os.path.join(WORK_DIR, "best_pretrain.pt"),
    "metrics_file": "metrics.json",
    "latest_file": "latest.pt",
    "best_file": "best.pt",
    "final_file": "final.pt",
    "loss_mode": "assistant_only",
}

with open(os.path.join(WORK_DIR, "pretrain_512_config.json"), "w", encoding="utf-8") as f:
    json.dump(PRETRAIN_512_CONFIG, f, indent=2)
with open(os.path.join(WORK_DIR, "pretrain_1024_config.json"), "w", encoding="utf-8") as f:
    json.dump(PRETRAIN_1024_CONFIG, f, indent=2)
with open(os.path.join(WORK_DIR, "sft_config.json"), "w", encoding="utf-8") as f:
    json.dump(SFT_CONFIG, f, indent=2)

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print("torch:", torch.__version__, "device:", device, "cache:", CACHE_ROOT)
if device == "cuda":
    n = torch.cuda.device_count()
    print("gpus:", n, [torch.cuda.get_device_name(i) for i in range(n)])""")

# Write canonical repo modules so notebook uses exact same code (zero duplication).
for mod_name in ("model.py", "tokenizer.py", "conversations.py", "data_cache.py", "evaluation.py", "kaggle_trainer.py"):
    code(f"%%writefile /kaggle/working/{mod_name}\n" + _read_py(mod_name))

code(r"""# Load canonical modules
sys.path.insert(0, WORK_DIR)
from model import GPT
from tokenizer import ConversationalTokenizer
from data_cache import build_cache, build_text_cache""")

code(r"""# ===================== DATA PREP (TWO-STAGE UINT16 CACHES) =====================
from datasets import load_dataset

def _already_cached(path):
    return os.path.exists(os.path.join(path, "metadata.json"))

def prepare_caches():
    tok = ConversationalTokenizer()
    cache_cfg = {"max_seq": MODEL_CFG["max_seq"], "seed": SEED, "val_fraction": VAL_FRACTION}

    # --- Stage 1: Pretraining prose ---
    pt_train_dir = PRETRAIN_512_CONFIG["train_cache_dir"]
    pt_val_dir = PRETRAIN_512_CONFIG["val_cache_dir"]
    if not (_already_cached(pt_train_dir) and _already_cached(pt_val_dir)):
        docs = []
        est_tokens = 0
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for r in ds:
                txt = (r.get("text") or "").strip()
                if len(txt) < 120:
                    continue
                docs.append(txt)
                est_tokens += len(txt) // 4
                if est_tokens >= PRETRAIN_MAX_TOKENS:
                    break
            print(f"loaded {len(docs)} FineWeb-Edu docs (~{est_tokens/1e6:.1f}M est tokens)")
        except Exception as e:
            print("fineweb-edu skipped, falling back to wikitext-103:", e)
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            buf = []
            for r in ds:
                line = (r.get("text") or "").strip()
                if len(line) < 50:
                    continue
                buf.append(line)
                if len(buf) >= 12:
                    docs.append("\n".join(buf))
                    est_tokens += sum(len(x) for x in buf) // 4
                    buf = []
                if est_tokens >= PRETRAIN_MAX_TOKENS:
                    break
            if buf:
                docs.append("\n".join(buf))
            print(f"loaded {len(docs)} WikiText-103 docs (~{est_tokens/1e6:.1f}M est tokens)")

        random.Random(SEED).shuffle(docs)
        n_val = max(1, int(VAL_FRACTION * len(docs)))
        build_text_cache(docs[:n_val], tok, pt_val_dir, "pretrain_val_v1", cache_cfg, domain="prose")
        build_text_cache(docs[n_val:], tok, pt_train_dir, "pretrain_train_v1", cache_cfg, domain="prose")
        del docs
    else:
        print("reusing cached pretrain shards:", pt_train_dir)

    # --- Stage 2: SFT structured multi-turn conversations ---
    sft_train_dir = SFT_CONFIG["train_cache_dir"]
    sft_val_dir = SFT_CONFIG["val_cache_dir"]
    if not (_already_cached(sft_train_dir) and _already_cached(sft_val_dir)):
        convs = []
        counts = {}
        try:
            ds = load_dataset("OpenAssistant/oasst1", split="train")
            by_id = {r["message_id"]: r for r in ds}
            n = 0
            for r in ds:
                if r.get("lang") != "en" or r.get("role") != "assistant":
                    continue
                parent = by_id.get(r.get("parent_id"))
                if not parent or parent.get("role") != "prompter" or parent.get("lang") != "en":
                    continue
                p, a = (parent.get("text") or "").strip(), (r.get("text") or "").strip()
                if p and a:
                    convs.append([{"role": "user", "content": p}, {"role": "assistant", "content": a}])
                    n += 1
            counts["oasst1"] = n
        except Exception as e:
            print("oasst1 skipped:", e)

        try:
            ds = load_dataset("tatsu-lab/alpaca", split="train")
            n = 0
            for r in ds:
                instr = (r.get("instruction") or "").strip()
                inp = (r.get("input") or "").strip()
                out = (r.get("output") or "").strip()
                if not instr or not out:
                    continue
                p = instr + (f"\n{inp}" if inp else "")
                convs.append([{"role": "user", "content": p}, {"role": "assistant", "content": out}])
                n += 1
            counts["alpaca"] = n
        except Exception as e:
            print("alpaca skipped:", e)

        try:
            ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
            n = 0
            for r in ds:
                msgs = [
                    {"role": "user" if m.get("role") == "user" else "assistant", "content": (m.get("content") or "").strip()}
                    for m in (r.get("messages") or [])
                    if (m.get("content") or "").strip()
                ]
                if len(msgs) >= 2:
                    convs.append(msgs)
                    n += 1
                if n >= ULTRACHAT_EXAMPLES:
                    break
            counts["ultrachat"] = n
        except Exception as e:
            print("ultrachat skipped:", e)

        print("SFT conversations per source:", counts)
        random.Random(SEED).shuffle(convs)
        n_val = max(1, int(VAL_FRACTION * len(convs)))
        build_cache(convs[:n_val], tok, "assistant_only", sft_val_dir, "sft_val_v1", cache_cfg, domain="chat")
        build_cache(convs[n_val:], tok, "assistant_only", sft_train_dir, "sft_train_v1", cache_cfg, domain="chat")
        del convs
    else:
        print("reusing cached SFT shards:", sft_train_dir)

prepare_caches()""")

code(r"""# ===================== LAUNCH TWO-STAGE TRAINING (DDP ON T4 x2) =====================
import subprocess

def run_stage(cfg_path, label):
    trainer = os.path.join(WORK_DIR, "kaggle_trainer.py")
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu > 0:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={n_gpu}", trainer]
    else:
        cmd = [sys.executable, trainer]
    env = dict(os.environ)
    env["TRAIN_CONFIG"] = cfg_path
    print(f"=== launching {label}: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")
    print(f"=== {label} finished ===", flush=True)

run_stage(os.path.join(WORK_DIR, "pretrain_512_config.json"), "stage1a_pretrain_512")
run_stage(os.path.join(WORK_DIR, "pretrain_1024_config.json"), "stage1b_pretrain_1024")
run_stage(os.path.join(WORK_DIR, "sft_config.json"), "stage2_sft")""")

code(r"""# ===================== SAMPLE GENERATION =====================
from evaluation import generate_samples, avg_repetition

tok = ConversationalTokenizer()
best_ckpt = torch.load(os.path.join(WORK_DIR, "best.pt"), map_location="cpu", weights_only=False)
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

1. Download `best.pt` and `metrics.json` from the Output tab.
2. Chat locally with streaming + multi-turn history:
   ```bash
   CKPT=best.pt python serve_local.py
   ```
3. Serve metrics + streaming `/generate` locally with `python serve_api.py`, then
   open the Ticker dashboard at `http://localhost:5173`.

## Notes
- Uses T4 x2 with `fp16` + `GradScaler`, FP32 `RMSNorm`, QK-Norm, and document-aware masking.
- Save `token_cache/` as a Kaggle Dataset and set `PREBUILT_CACHE_DIR` to skip re-tokenizing on restarts.
- Training resumes cleanly from `latest_pretrain.pt` (Stage 1) or `latest.pt` (Stage 2).""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": cells,
}

for out_path in ("kaggle_train.ipynb", os.path.join("kaggle_kernel", "kaggle_train.ipynb")):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", out_path)
print("cells:", len(cells))
