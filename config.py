"""Central hyperparameters and helpers for Ticker (Kaggle T4 x2, two-stage)."""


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
DROPOUT = 0.1
VOCAB_SIZE = pad_vocab_size(RAW_VOCAB_SIZE, 64)  # 50304 for Tensor Core alignment
QK_NORM = True
ROPE_BASE = 10000.0
GRAD_CHECKPOINT = False

# Stage 1: Pretraining (curriculum 512 -> 1024 on T4 x2, fast causal SDPA)
BATCH_SIZE = 16       # per GPU at block=512; 16*4*512*2 = 65,536 or 16*8*512*2 = 131,072 tok/step
GRAD_ACCUM = 8
LEARNING_RATE = 6e-4
MIN_LR = 6e-5
WARMUP_STEPS = 300
MAX_STEPS = 5000
PRETRAIN_512_STEPS = 4000
PRETRAIN_1024_STEPS = 1000
WEIGHT_DECAY = 0.1
EVAL_INTERVAL = 250
EVAL_BATCHES = 30
SAVE_INTERVAL = 500
GRAD_CLIP = 1.0
SEED = 1337
LOSS_MODE = "all_tokens"
USE_DOC_MASK = False  # False keeps fused causal SDPA fast on T4 SM 7.5
MIXED_PRECISION = "fp16"  # fp16 for T4

# Stage 2: Supervised fine-tuning (multi-turn chat, assistant_only loss)
SFT_LEARNING_RATE = 1e-4
SFT_MIN_LR = 1e-5
SFT_WARMUP_STEPS = 100
SFT_MAX_STEPS = 1000
SFT_EVAL_INTERVAL = 100
SFT_SAVE_INTERVAL = 250
SFT_LOSS_MODE = "assistant_only"

# Data & Cache
MAX_TOKENS = 200_000_000
CACHE_DIR = "token_cache"
DATASET_ID = "oasst1_v1"
VAL_FRACTION = 0.02

# Evaluation / Sampling
EVAL_MAX_NEW_TOKENS = 48
EVAL_SAMPLES_LIMIT = 4
EVAL_TEMPERATURE = 0.8
EVAL_TOP_K = 50
EVAL_TOP_P = 0.95
EVAL_MIN_P = 0.05
EVAL_REPETITION_PENALTY = 1.1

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
