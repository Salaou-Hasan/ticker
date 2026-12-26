import itertools
import json
import os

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
    with open(path, encoding="utf-8") as f:
        return f.read()


md("""# Ticker — Two-Stage From-Scratch Conversational AI (Kaggle GPU T4 x2)

Train **Ticker**, a ~114M parameter GPT (`SwiGLU 2048`, `QK-Norm`,
`GQA`, `RoPE` with document reset, padded vocab `50304`, `BLOCK_SIZE=1024`),
using a **two-stage pipeline**:

1. **Stage 1 — Pretrain** (`all_tokens`): FineWeb-Edu sample prose (with WikiText-103 fallback)
   stored in sharded `uint16` memmap caches with `<|end_conversation|>` doc boundaries.
2. **Stage 2 — SFT** (`assistant_only`): OpenAssistant + Alpaca + UltraChat 200k
   structured multi-turn dialogues, initialized from Stage 1 `best.pt`.

**Before running:** Settings → Accelerator → GPU T4 x2. Enable Internet.
Optional: attach a pre-tokenized Kaggle Dataset via `PREBUILT_CACHE_DIR` to skip data prep.""")

code("""# Install dependencies not pre-installed on Kaggle
!pip install -q tiktoken datasets
!pip install -q cut-cross-entropy || true""")

# Write canonical repo modules so notebook uses exact same code (zero duplication).
for mod_name in ("config.py", "model.py", "tokenizer.py", "conversations.py", "data_cache.py", "evaluation.py", "kaggle_trainer.py"):
    code(f"%%writefile /kaggle/working/{mod_name}\n" + _read_py(mod_name))

code(r"""# ===================== CONFIG =====================
import os, json, sys, random

WORK_DIR = "/kaggle/working"
sys.path.insert(0, WORK_DIR)

try:
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass

# Hyperparameters and stage presets live in config.py (single source of truth).
import config as cfg

MODEL_NAME = "Ticker"
DATA_DIR = os.path.join(WORK_DIR, "data")
# Point to an attached Kaggle Dataset directory to reuse pre-tokenized uint16 shards.
PREBUILT_CACHE_DIR = os.environ.get("PREBUILT_CACHE_DIR", "")
# Optional attached checkpoint dataset to resume stage 1b / SFT after an interruption.
PREBUILT_CKPT_DIR = os.environ.get("PREBUILT_CKPT_DIR", "")
CACHE_ROOT = PREBUILT_CACHE_DIR if (PREBUILT_CACHE_DIR and os.path.exists(PREBUILT_CACHE_DIR)) else os.path.join(WORK_DIR, "token_cache")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CACHE_ROOT, exist_ok=True)

MODEL_CFG = cfg.model_config(max_seq=512)
MODEL_CFG_1024 = cfg.model_config(max_seq=cfg.BLOCK_SIZE)
PRETRAIN_MAX_TOKENS = cfg.PRETRAIN_MAX_TOKENS
PRETRAIN_512_STEPS = cfg.PRETRAIN_512_STEPS
PRETRAIN_1024_STEPS = cfg.PRETRAIN_1024_STEPS
ULTRACHAT_EXAMPLES = cfg.ULTRACHAT_EXAMPLES
SFT_STEPS = cfg.SFT_MAX_STEPS
VAL_FRACTION = cfg.VAL_FRACTION
SEED = cfg.SEED
COMPILE = True

PRETRAIN_512_CONFIG, PRETRAIN_1024_CONFIG, SFT_CONFIG = cfg.build_stage_configs(
    WORK_DIR, CACHE_ROOT, model_name=MODEL_NAME, compile=COMPILE
)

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
    print("gpus:", n, [torch.cuda.get_device_name(i) for i in range(n)])

def _find_prebuilt_ckpt():
    candidates = []
    if PREBUILT_CKPT_DIR:
        candidates.append(PREBUILT_CKPT_DIR)
    if os.path.isdir("/kaggle/input"):
        for name in sorted(os.listdir("/kaggle/input")):
            candidates.append(os.path.join("/kaggle/input", name))
    for d in candidates:
        p = os.path.join(d, "best_pretrain.pt")
        if os.path.exists(p):
            return p
    return None""")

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

import shutil

def seed_resume_checkpoint():
    src = _find_prebuilt_ckpt()
    if not src:
        print("no attached resume checkpoint; starting from stage1a", flush=True)
        return
    dst_best = os.path.join(WORK_DIR, "best_pretrain.pt")
    dst_latest = os.path.join(WORK_DIR, "latest_pretrain.pt")
    if not os.path.exists(dst_best):
        shutil.copyfile(src, dst_best)
        print("seeded best_pretrain.pt from", src, flush=True)
    if not os.path.exists(dst_latest):
        shutil.copyfile(dst_best, dst_latest)
        print("seeded latest_pretrain.pt from", dst_best, flush=True)

seed_resume_checkpoint()
if os.path.exists(os.path.join(WORK_DIR, "latest_pretrain.pt")):
    print("stage1a skipped: resuming stage1b from existing checkpoint", flush=True)
else:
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
   run the Next.js dashboard (`cd dashboard && npm run dev`) and open
   `http://localhost:3000`.

## Notes
- Uses T4 x2 with `fp16` + `GradScaler`, fused/chunked linear cross-entropy, fp16 residual stream, `RMSNorm` with fp32 internal accumulation, QK-Norm, dropout=0, fused compile, and document-aware masking.
- Micro-batch is 32/GPU at block 512 and 16/GPU at block 1024 with 4 gradient accumulation steps (same 131,072 tokens/step as before).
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
