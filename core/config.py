"""Central hyperparameters and helpers for Ticker (Kaggle T4 x2).

This module is the single source of truth for both the local scripts and the
generated Kaggle notebook. The notebook imports it and calls
``build_stage_configs`` instead of duplicating training presets inline.
"""

import math
import os


def pad_vocab_size(n: int, multiple: int = 64) -> int:
    return ((n + multiple - 1) // multiple) * multiple


# Versioning
# V22b: corrected V22 SFT rerun after the V22 verifier/holdout/mix diagnosis.
# Preserve existing Ticker_V22_* artifacts; V22b writes Ticker_V22b_*.
MODEL_VERSION = "V22b"
MODEL_NAME = f"Ticker_{MODEL_VERSION}"
# Continuation pretrain warm-start (V20 path); V22 SFT-only rebalanced run uses V20 pretrain base.
PRETRAIN_INIT_FILE = "Ticker_V19_best_pretrain.pt"
SFT_INIT_FILE = "Ticker_V20_pretrain_best.pt"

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
T4_TOKENS_PER_STEP = PRETRAIN_1024_BATCH_SIZE * GRAD_ACCUM * BLOCK_SIZE * 2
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

# Stage 1 continuation: warm-start from V19 pretrain best, add fresh prose
# tokens at the proven block size 1024 (no context doubling).
# Target ~2.5B total pretrain tokens: 0.65B base + 1.85B continuation.
PRETRAIN_CONT_TOKENS = 1_850_000_000
PRETRAIN_CONT_DATA_TOKENS = 1_900_000_000  # train + val; val is ~2%
PRETRAIN_CONT_SKIP_DOCS = 370_000  # V19 consumed 364,955 FineWeb-Edu docs; skip past them
PRETRAIN_CONT_STEPS = math.ceil(PRETRAIN_CONT_TOKENS / T4_TOKENS_PER_STEP)
PRETRAIN_CONT_LR = 1.5e-4
PRETRAIN_CONT_MIN_LR = 3e-5
PRETRAIN_CONT_WARMUP_STEPS = 200
PRETRAIN_CONT_MUON_LR = 0.008
PRETRAIN_CONT_EVAL_INTERVAL = EVAL_INTERVAL
PRETRAIN_CONT_SAVE_INTERVAL = SAVE_INTERVAL

# Backwards-compatible aliases for local scripts / older configs
BATCH_SIZE = PRETRAIN_512_BATCH_SIZE
LEARNING_RATE = PRETRAIN_512_LR
MIN_LR = PRETRAIN_512_MIN_LR
WARMUP_STEPS = PRETRAIN_512_WARMUP_STEPS
MAX_STEPS = PRETRAIN_512_STEPS + PRETRAIN_1024_STEPS

# Stage 2: Supervised fine-tuning (multi-turn chat, assistant_only loss)
# V22b: corrected V22 SFT rerun with sft_mix_v8. Keeps v7's compositional
# cross-skill examples, family-held-out validation, summary key-fact checks and
# richer RC, but restores V21-level verified-skill budgets (coding/science/GK/
# instruction/uncertainty/memory) and the V21 repeat ceiling for finite pools.
SFT_RECIPE = "sft_mix_v8"
ULTRACHAT_EXAMPLES = 250_000
ULTRACHAT_TOKEN_BUDGET = 45_000_000
SFT_MAX_CONV_TOKENS = 1280
SFT_CURATED_REPEATS = 200
# Fraction of generator families held out (validation only) to measure
# generalization to unseen templates/families instead of prompt-key memorization.
SFT_FAMILY_HOLDOUT_FRACTION = 0.05
# Targeted verified SFT mix (sft_mix_v8): category, share of cache, unique generation cap.
# Shares sum to 0.77 targeted + 0.23 broad chat = 1.0. V22b restores V21-level
# coding/science/GK/instruction/uncertainty/memory allocations and keeps RC and
# summarization growth moderate instead of letting them crowd out verified skills.
TARGETED_SFT_SOURCES = (
    ("compositional", 0.03, 40_000),
    ("instruction_following", 0.14, 100_000),
    ("reading_comprehension", 0.04, 40_000),
    ("summarization", 0.06, 40_000),
    ("mathematics", 0.09, 60_000),
    ("logical_reasoning", 0.09, 50_000),
    ("coding_programming", 0.12, 60_000),
    ("scientific_reasoning", 0.07, 50_000),
    ("uncertainty_hallucination", 0.05, 30_000),
    ("general_knowledge", 0.04, 40_000),
    ("multi_turn_memory", 0.04, 24_000),
)
SFT_BROAD_CHAT_SHARE = 0.23
# V21 used cap 8. V22 lowered it to 6, which cut finite-pool science/GK/memory
# budgets even after shares were raised. Restore cap 8; expanded unique pools in
# coding/RC/summary keep their repeat factors below the cap naturally.
TARGETED_SFT_MAX_REPEAT = 8
SFT_LEARNING_RATE = 1e-4
SFT_MIN_LR = 1e-5
SFT_WARMUP_STEPS = 150
SFT_BASE_TOKENS = 1200 * T4_TOKENS_PER_STEP
SFT_TARGET_MULTIPLIER = 3
SFT_TARGET_TOKENS = SFT_TARGET_MULTIPLIER * SFT_BASE_TOKENS
SFT_MAX_STEPS = math.ceil(SFT_TARGET_TOKENS / T4_TOKENS_PER_STEP)
SFT_EVAL_INTERVAL = 200
SFT_SAVE_INTERVAL = 500
SFT_LOSS_MODE = "assistant_only"
SFT_PROSE_REPLAY_EVERY = 10  # one prose replay microbatch per ten microbatches

# V23: conditional verifiable-reward GRPO. These are preparation defaults;
# changing them does not alter the completed V22b SFT stage config.
RL_RECIPE = "grpo_v1"
RL_VERSION = "V23"
RL_INIT_FILE = "Ticker_V22b_best.pt"
RL_REFERENCE_FILE = "Ticker_V22b_best.pt"
RL_KERNEL_ID = "hasansalaou/ticker-v23-grpo-rl"
RL_PROMPT_CATEGORIES = (
    "coding_programming",
    "mathematics",
    "logical_reasoning",
    "instruction_following",
)
RL_PROMPT_BANK_PER_CATEGORY = 2_000
RL_FAMILY_HOLDOUT_FRACTION = 0.10
RL_PROMPTS_PER_STEP = 4
RL_GROUP_SIZE = 4
RL_GROUP_SIZE_FALLBACK = 6
RL_MAX_NEW_TOKENS_SHORT = 256
RL_MAX_NEW_TOKENS_CODE = 384
RL_LEARNING_RATE = 2e-5
RL_MIN_LR = 2e-6
RL_WARMUP_STEPS = 50
RL_KL_COEF = 0.04
RL_PPO_CLIP = 0.20
RL_GRAD_CLIP = 1.0
RL_ROLLOUT_TEMPERATURE = 0.85
RL_ROLLOUT_TOP_P = 0.95
RL_ROLLOUT_REPETITION_PENALTY = 1.03
RL_EVAL_INTERVAL = 100
RL_SAVE_INTERVAL = 200
RL_PILOT_STEPS = 100
RL_MAX_STEPS = 1_500
RL_REWARD_PENALTY_CAP = 0.40
RL_REPLAY_SFT_SHARE = 0.25

# Data & Cache
MAX_TOKENS = PRETRAIN_MAX_TOKENS
CACHE_DIR = "token_cache"
CACHE_SHARD_TOKENS = 32_000_000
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


def versioned_filenames(version: str = MODEL_VERSION) -> dict:
    """Canonical final-model checkpoint names for a Ticker version."""
    prefix = f"Ticker_{version}"
    return {
        "latest": f"{prefix}_latest.pt",
        "best": f"{prefix}_best.pt",
        "final": f"{prefix}_final.pt",
    }


def stage_filenames(version: str, stage: str) -> dict:
    """Versioned checkpoint names; pretrain stages stay separate from final SFT."""
    if stage == "sft":
        prefix = f"Ticker_{version}"
    elif stage == "pretrain_cont":
        prefix = f"Ticker_{version}_pretrain"
    else:
        prefix = f"Ticker_{version}_{stage}"
    return {name: f"{prefix}_{name}.pt" for name in ("latest", "best", "final")}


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


def build_stage_configs(
    work_dir: str,
    cache_root: str,
    model_name: str = None,
    compile: bool = True,
    version: str = None,
):
    """Build the versioned Kaggle stage configs from central hyperparameters."""
    # Resolve at call time so notebooks that override cfg.MODEL_VERSION /
    # cfg.MODEL_NAME (e.g. the V20 continuation pretrain kernel) get the right
    # checkpoint names.
    model_name = model_name or MODEL_NAME
    version = version or MODEL_VERSION
    data_dir = os.path.join(work_dir, "data")
    sft_train = os.path.join(cache_root, "sft_train")
    sft_val = os.path.join(cache_root, "sft_val")
    cont_train = os.path.join(cache_root, "pretrain_cont_train")
    cont_val = os.path.join(cache_root, "pretrain_cont_val")
    pretrain_train = os.path.join(cache_root, "pretrain_train")
    pretrain_val = os.path.join(cache_root, "pretrain_val")
    pretrain_val_dirs = {"prose": pretrain_val, "chat": sft_val}

    def stage(stage_name: str, **overrides):
        cfg = {
            "model_name": model_name,
            "model_version": version,
            "stage": stage_name,
            "model": model_config(max_seq=BLOCK_SIZE),
            "batch_size": PRETRAIN_1024_BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "eval_batches": EVAL_BATCHES,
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
            "metrics_file": "metrics.json",
            "tokenizer_version": TOKENIZER_VERSION,
            "loss_mode": "all_tokens",
            "checkpoint_version": CHECKPOINT_VERSION,
            "optimizer": OPTIMIZER,
            "muon_momentum": MUON_MOMENTUM,
            "prose_replay_every": 0,
        }
        cfg.update(overrides)
        files = stage_filenames(version, stage_name)
        cfg.setdefault("latest_file", files["latest"])
        cfg.setdefault("best_file", files["best"])
        cfg.setdefault("final_file", files["final"])
        return cfg

    p512_files = stage_filenames(version, "pretrain_512")
    pretrain_512 = stage(
        "pretrain_512",
        model=model_config(max_seq=512),
        batch_size=PRETRAIN_512_BATCH_SIZE,
        lr=PRETRAIN_512_LR,
        min_lr=PRETRAIN_512_MIN_LR,
        warmup_steps=PRETRAIN_512_WARMUP_STEPS,
        max_steps=PRETRAIN_512_STEPS,
        target_tokens=PRETRAIN_512_STEPS * T4_TOKENS_PER_STEP,
        eval_interval=EVAL_INTERVAL,
        save_interval=SAVE_INTERVAL,
        train_cache_dir=pretrain_train,
        val_cache_dir=pretrain_val,
        val_cache_dirs=dict(pretrain_val_dirs),
        val_domain="prose",
        muon_lr=PRETRAIN_512_MUON_LR,
    )

    pretrain_1024 = stage(
        "pretrain_1024",
        model=model_config(max_seq=BLOCK_SIZE),
        batch_size=PRETRAIN_1024_BATCH_SIZE,
        lr=PRETRAIN_1024_LR,
        min_lr=PRETRAIN_1024_MIN_LR,
        warmup_steps=PRETRAIN_1024_WARMUP_STEPS,
        muon_lr=PRETRAIN_1024_MUON_LR,
        max_steps=PRETRAIN_1024_STEPS,
        target_tokens=PRETRAIN_1024_STEPS * T4_TOKENS_PER_STEP,
        eval_interval=EVAL_INTERVAL,
        save_interval=SAVE_INTERVAL,
        eval_samples=True,
        eval_samples_interval=250,
        train_cache_dir=pretrain_train,
        val_cache_dir=pretrain_val,
        val_cache_dirs=dict(pretrain_val_dirs),
        val_domain="prose",
        init_from=os.path.join(work_dir, p512_files["best"]),
    )

    pcont_files = stage_filenames(version, "pretrain_cont")
    pretrain_cont = stage(
        "pretrain_cont",
        model=model_config(max_seq=BLOCK_SIZE),
        batch_size=PRETRAIN_1024_BATCH_SIZE,
        lr=PRETRAIN_CONT_LR,
        min_lr=PRETRAIN_CONT_MIN_LR,
        warmup_steps=PRETRAIN_CONT_WARMUP_STEPS,
        muon_lr=PRETRAIN_CONT_MUON_LR,
        max_steps=PRETRAIN_CONT_STEPS,
        target_tokens=PRETRAIN_CONT_TOKENS,
        eval_interval=PRETRAIN_CONT_EVAL_INTERVAL,
        save_interval=PRETRAIN_CONT_SAVE_INTERVAL,
        eval_samples=False,
        train_cache_dir=cont_train,
        val_cache_dir=cont_val,
        val_cache_dirs={"prose": cont_val, "chat": sft_val},
        val_domain="prose",
        init_from=os.path.join(work_dir, PRETRAIN_INIT_FILE),
        prose_replay_every=0,
    )

    sft = stage(
        "sft",
        model=model_config(max_seq=BLOCK_SIZE),
        batch_size=PRETRAIN_1024_BATCH_SIZE,
        lr=SFT_LEARNING_RATE,
        min_lr=SFT_MIN_LR,
        warmup_steps=SFT_WARMUP_STEPS,
        muon_lr=SFT_MUON_LR,
        max_steps=SFT_MAX_STEPS,
        target_tokens=SFT_TARGET_TOKENS,
        eval_interval=SFT_EVAL_INTERVAL,
        save_interval=SFT_SAVE_INTERVAL,
        eval_samples=True,
        eval_samples_interval=400,
        train_cache_dir=sft_train,
        val_cache_dir=sft_val,
        val_cache_dirs={"prose": cont_val, "chat": sft_val},
        val_domain="chat",
        prose_replay_train_cache_dir=cont_train,
        prose_replay_val_cache_dir=cont_val,
        prose_replay_every=SFT_PROSE_REPLAY_EVERY,
        init_from=os.path.join(work_dir, SFT_INIT_FILE),
        loss_mode=SFT_LOSS_MODE,
    )
    return pretrain_512, pretrain_1024, pretrain_cont, sft
