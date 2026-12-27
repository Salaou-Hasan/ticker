"""Central hyperparameters and helpers for Ticker (Kaggle T4 x2, two-stage).

This module is the single source of truth for both the local scripts and the
generated Kaggle notebook. The notebook imports it and calls
``build_stage_configs`` instead of duplicating training presets inline.
"""

import os


def pad_vocab_size(n: int, multiple: int = 64) -> int:
    return ((n + multiple - 1) // multiple) * multiple


# Tokenizer
TOKENIZER_VERSION = "1.1.0"
RAW_VOCAB_SIZE = 50261  # gpt2 (50257) + 4 conversational special tokens

# Model architecture (~114M params with SwiGLU hidden=2048, QK-Norm, padded vocab)
N_LAYER = 12
N_HEAD = 12
N_KV_HEAD = 4
N_EMBD = 768
MLP_HIDDEN = 2048  # ~8/3 * N_EMBD, rounded to multiple of 64 for SwiGLU
BLOCK_SIZE = 1024
DROPOUT = 0.0
VOCAB_SIZE = pad_vocab_size(RAW_VOCAB_SIZE, 64)  # 50304 for Tensor Core alignment
QK_NORM = True
ROPE_BASE = 10000.0
GRAD_CHECKPOINT = False

# Stage 1: Pretraining (sequence-length curriculum 512 -> 1024 on T4 x2)
# Clean, pre-tokenized, cached FineWeb-Edu corpus streamed from disk.
PRETRAIN_MAX_TOKENS = 350_000_000
PRETRAIN_MIN_CHARS = 400
PRETRAIN_MIN_SCORE = 3.0
PRETRAIN_512_STEPS = 4000
PRETRAIN_1024_STEPS = 1000
PRETRAIN_512_BATCH_SIZE = 32   # per GPU at block=512 (fused CE frees logits memory)
PRETRAIN_1024_BATCH_SIZE = 16  # per GPU at block=1024 (same tokens/step)
GRAD_ACCUM = 4                 # 32x4x512x2 = 16x4x1024x2 = 131,072 tokens/step
PRETRAIN_512_LR = 6e-4
PRETRAIN_512_MIN_LR = 1.5e-4
PRETRAIN_512_WARMUP_STEPS = 300
PRETRAIN_1024_LR = 1.5e-4
PRETRAIN_1024_MIN_LR = 6e-5
PRETRAIN_1024_WARMUP_STEPS = 50
WEIGHT_DECAY = 0.1
EVAL_INTERVAL = 250
EVAL_BATCHES = 30
SAVE_INTERVAL = 500
GRAD_CLIP = 1.0
SEED = 1337
LOSS_MODE = "all_tokens"
USE_DOC_MASK = False  # False keeps fused causal SDPA fast on T4 SM 7.5
MIXED_PRECISION = "fp16"  # fp16 for T4
DOC_BOUNDARY_ID = 50260  # <|end_conversation|>

# Backwards-compatible aliases for local scripts / older configs
BATCH_SIZE = PRETRAIN_512_BATCH_SIZE
LEARNING_RATE = PRETRAIN_512_LR
MIN_LR = PRETRAIN_512_MIN_LR
WARMUP_STEPS = PRETRAIN_512_WARMUP_STEPS
MAX_STEPS = PRETRAIN_512_STEPS + PRETRAIN_1024_STEPS

# Stage 2: Supervised fine-tuning (multi-turn chat, assistant_only loss)
ULTRACHAT_EXAMPLES = 150_000
ULTRACHAT_TOKEN_BUDGET = 100_000_000
SFT_MAX_CONV_TOKENS = 1280
SFT_CURATED_REPEATS = 200
SFT_LEARNING_RATE = 1e-4
SFT_MIN_LR = 1e-5
SFT_WARMUP_STEPS = 100
SFT_MAX_STEPS = 1200
SFT_EVAL_INTERVAL = 100
SFT_SAVE_INTERVAL = 250
SFT_LOSS_MODE = "assistant_only"

# Data & Cache
MAX_TOKENS = 350_000_000
CACHE_DIR = "token_cache"
CACHE_SHARD_TOKENS = 8_000_000
DATASET_ID = "oasst1_v1"
VAL_FRACTION = 0.02

# Evaluation / Sampling
EVAL_MAX_NEW_TOKENS = 128
EVAL_SAMPLES_LIMIT = 4
EVAL_TEMPERATURE = 0.8
EVAL_TOP_K = 50
EVAL_TOP_P = 0.95
EVAL_MIN_P = 0.05
EVAL_REPETITION_PENALTY = 1.1

# Optimizer (hybrid Muon on 2D hidden weights + fused AdamW on embed/head/norms)
OPTIMIZER = "muon"
MUON_LR = 0.02
MUON_MOMENTUM = 0.95
PRETRAIN_512_MUON_LR = 0.02
PRETRAIN_1024_MUON_LR = 0.008
SFT_MUON_LR = 0.004

# Checkpoint
CHECKPOINT_VERSION = "3.0.0"


def model_config(
    vocab_size: int = VOCAB_SIZE,
    max_seq: int = BLOCK_SIZE,
    n_layer: int = N_LAYER,
    n_head: int = N_HEAD,
    n_kv_head: int = N_KV_HEAD,
    dim: int = N_EMBD,
    mlp_hidden: int = MLP_HIDDEN,
    dropout: float = DROPOUT,
    qk_norm: bool = QK_NORM,
    rope_base: float = ROPE_BASE,
    grad_checkpoint: bool = GRAD_CHECKPOINT,
) -> dict:
    return {
        "vocab_size": vocab_size,
        "max_seq": max_seq,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "dim": dim,
        "mlp_hidden": mlp_hidden,
        "dropout": dropout,
        "qk_norm": qk_norm,
        "rope_base": rope_base,
        "grad_checkpoint": grad_checkpoint,
    }


MODEL_CFG = model_config(max_seq=512)
MODEL_CFG_1024 = model_config(max_seq=BLOCK_SIZE)


def build_stage_configs(work_dir: str, cache_root: str, model_name: str = "Ticker", compile: bool = True):
    """Build the three Kaggle stage configs from the central hyperparameters."""
    data_dir = os.path.join(work_dir, "data")
    pretrain_512 = {
        "model_name": model_name,
        "stage": "pretrain_512",
        "model": model_config(max_seq=512),
        "batch_size": PRETRAIN_512_BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "lr": PRETRAIN_512_LR,
        "min_lr": PRETRAIN_512_MIN_LR,
        "warmup_steps": PRETRAIN_512_WARMUP_STEPS,
        "max_steps": PRETRAIN_512_STEPS,
        "eval_interval": EVAL_INTERVAL,
        "eval_batches": EVAL_BATCHES,
        "save_interval": SAVE_INTERVAL,
        "grad_clip": GRAD_CLIP,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "compile": bool(compile),
        "use_doc_mask": USE_DOC_MASK,
        "doc_boundary_id": DOC_BOUNDARY_ID,
        "eval_samples": False,
        "eval_samples_interval": 250,
        "eval_samples_limit": EVAL_SAMPLES_LIMIT,
        "eval_max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "eval_temperature": EVAL_TEMPERATURE,
        "eval_top_k": EVAL_TOP_K,
        "eval_top_p": EVAL_TOP_P,
        "eval_min_p": EVAL_MIN_P,
        "eval_repetition_penalty": EVAL_REPETITION_PENALTY,
        "work_dir": work_dir,
        "data_dir": data_dir,
        "train_cache_dir": os.path.join(cache_root, "pretrain_train"),
        "val_cache_dir": os.path.join(cache_root, "pretrain_val"),
        "val_cache_dirs": {
            "prose": os.path.join(cache_root, "pretrain_val"),
            "chat": os.path.join(cache_root, "sft_val"),
        },
        "metrics_file": "metrics.json",
        "latest_file": "latest_pretrain_512.pt",
        "best_file": "best_pretrain_512.pt",
        "final_file": "final_pretrain_512.pt",
        "tokenizer_version": TOKENIZER_VERSION,
        "loss_mode": "all_tokens",
        "checkpoint_version": CHECKPOINT_VERSION,
        "optimizer": OPTIMIZER,
        "muon_lr": PRETRAIN_512_MUON_LR,
        "muon_momentum": MUON_MOMENTUM,
    }
    pretrain_1024 = {
        **pretrain_512,
        "stage": "pretrain_1024",
        "model": model_config(max_seq=BLOCK_SIZE),
        "batch_size": PRETRAIN_1024_BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "lr": PRETRAIN_1024_LR,
        "min_lr": PRETRAIN_1024_MIN_LR,
        "warmup_steps": PRETRAIN_1024_WARMUP_STEPS,
        "muon_lr": PRETRAIN_1024_MUON_LR,
        "max_steps": PRETRAIN_1024_STEPS,
        "eval_samples": True,
        "eval_samples_interval": 250,
        "init_from": os.path.join(work_dir, "best_pretrain_512.pt"),
        "latest_file": "latest_pretrain.pt",
        "best_file": "best_pretrain.pt",
        "final_file": "final_pretrain.pt",
    }
    sft = {
        **pretrain_1024,
        "stage": "sft",
        "lr": SFT_LEARNING_RATE,
        "min_lr": SFT_MIN_LR,
        "warmup_steps": SFT_WARMUP_STEPS,
        "muon_lr": SFT_MUON_LR,
        "max_steps": SFT_MAX_STEPS,
        "eval_interval": SFT_EVAL_INTERVAL,
        "save_interval": SFT_SAVE_INTERVAL,
        "eval_samples": True,
        "eval_samples_interval": 250,
        "train_cache_dir": os.path.join(cache_root, "sft_train"),
        "val_cache_dir": os.path.join(cache_root, "sft_val"),
        "init_from": os.path.join(work_dir, "best_pretrain.pt"),
        "metrics_file": "metrics.json",
        "latest_file": "latest.pt",
        "best_file": "best.pt",
        "final_file": "final.pt",
        "loss_mode": SFT_LOSS_MODE,
    }
    return pretrain_512, pretrain_1024, sft
