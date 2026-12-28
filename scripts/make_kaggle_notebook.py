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

# Write canonical repo modules so notebook uses exact same code (zero duplication).
for mod_name in ("config.py", "muon.py", "model.py", "tokenizer.py", "conversations.py", "data_cache.py", "evaluation.py", "kaggle_trainer.py"):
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
PRETRAIN_512_CONFIG, PRETRAIN_1024_CONFIG, PRETRAIN_CONT_CONFIG, SFT_CONFIG = cfg.build_stage_configs(
    WORK_DIR, CACHE_ROOT, model_name=MODEL_NAME, compile=True
)
VAL_FRACTION = cfg.VAL_FRACTION
SEED = cfg.SEED
COMPILE = True
print("model:", MODEL_NAME, "version:", MODEL_VERSION)
print("final checkpoints:", cfg.versioned_filenames(MODEL_VERSION))
print("LIVE_STATUS " + json.dumps({"status": "preparing", "model": MODEL_NAME, "model_version": MODEL_VERSION, "stage": "pretrain_cont"}), flush=True)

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

def _tune_stage(cfg_stage, seq):
    # Keep proven defaults; scale up for larger GPUs.
    if device != "cuda":
        return cfg_stage
    name = " ".join(gpu_names).lower()
    is_h100 = "h100" in name
    is_a100 = "a100" in name
    is_l4 = "l4" in name
    n_gpu = max(1, torch.cuda.device_count())
    if is_h100 or is_a100:
        cfg_stage["batch_size"] = 16 if seq <= 512 else 8
        cfg_stage["grad_accum"] = 8 if seq <= 512 else 8
    elif is_l4:
        cfg_stage["batch_size"] = 8 if seq <= 512 else 4
        cfg_stage["grad_accum"] = 8 if seq <= 512 else 8
    else:
        # T4/P100 class: keep known-good per-GPU batch; DDP gives global throughput.
        cfg_stage["batch_size"] = 32 if seq <= 512 else 16
        cfg_stage["grad_accum"] = 4
    # Global tokens/step across all GPUs.
    cfg_stage["tokens_per_step"] = cfg_stage["batch_size"] * cfg_stage["grad_accum"] * seq * n_gpu
    cfg_stage["compile"] = True
    cfg_stage["eval_max_new_tokens"] = 128
    return cfg_stage

PRETRAIN_512_CONFIG = _tune_stage(PRETRAIN_512_CONFIG, 512)
PRETRAIN_1024_CONFIG = _tune_stage(PRETRAIN_1024_CONFIG, 1024)
PRETRAIN_CONT_CONFIG = _tune_stage(PRETRAIN_CONT_CONFIG, 1024)
SFT_CONFIG = _tune_stage(SFT_CONFIG, 1024)

for fname, stage_cfg in (
    ("pretrain_512_config.json", PRETRAIN_512_CONFIG),
    ("pretrain_1024_config.json", PRETRAIN_1024_CONFIG),
    ("pretrain_cont_config.json", PRETRAIN_CONT_CONFIG),
    ("sft_config.json", SFT_CONFIG),
):
    with open(os.path.join(WORK_DIR, fname), "w", encoding="utf-8") as f:
        json.dump(stage_cfg, f, indent=2)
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
from data_cache import build_cache, build_text_cache""")

code(r"""# ===================== STREAMING DATA PREP (PURE PYTORCH, PRE-TOKENIZED CACHES) =====================
import hashlib, time
from datasets import load_dataset
from data_cache import open_cache_writer
from conversations import (
    encode_conversations_batch, USER_TOKEN, ASSISTANT_TOKEN, END_TURN, END_CONVERSATION,
)

def _already_cached(path):
    return os.path.exists(os.path.join(path, "metadata.json"))

def _digest_bytes(data):
    if isinstance(data, str):
        data = data.encode("utf-8", "ignore")
    return hashlib.blake2b(data, digest_size=8).digest()

def _is_val_key(key):
    kb = key if isinstance(key, bytes) else key.encode("utf-8", "ignore")
    h = hashlib.blake2b(kb, digest_size=8, key=int(SEED).to_bytes(8, "little")).digest()
    return (int.from_bytes(h, "little") % 10000) < int(round(VAL_FRACTION * 10000))

def _open_pair(tok, train_dir, val_dir, loss_mode, cache_cfg, prefix, domain, write_masks):
    kw = dict(config=cache_cfg, domain=domain, shard_size=cfg.CACHE_SHARD_TOKENS, write_masks=write_masks)
    # Check whether both sides already match the current fingerprint.
    probe_t = open_cache_writer(train_dir, tok, loss_mode, f"{prefix}_train_v3", reuse=True, **kw)
    probe_v = open_cache_writer(val_dir, tok, loss_mode, f"{prefix}_val_v3", reuse=True, **kw)
    if probe_t.reused and probe_v.reused:
        return probe_t, probe_v, True
    del probe_t, probe_v
    # Partial/old caches: rebuild both sides cleanly so train/val stay disjoint.
    tw = open_cache_writer(train_dir, tok, loss_mode, f"{prefix}_train_v3", reuse=False, **kw)
    vw = open_cache_writer(val_dir, tok, loss_mode, f"{prefix}_val_v3", reuse=False, **kw)
    return tw, vw, False

def _pretrain_ok(txt):
    if len(txt) < cfg.PRETRAIN_MIN_CHARS or len(txt) > 60000:
        return False
    if "\ufffd" in txt:
        return False
    sample = txt[:6000].lower()
    words = sample.split()
    if len(words) >= 50 and len(set(words)) / len(words) < 0.30:
        return False
    nonempty = [ln for ln in txt.splitlines() if ln.strip()]
    if nonempty and (len(txt) / len(nonempty)) < 20:
        return False
    return True

def prepare_pretrain_cont_cache(tok):
    train_dir = PRETRAIN_CONT_CONFIG["train_cache_dir"]
    val_dir = PRETRAIN_CONT_CONFIG["val_cache_dir"]
    skip_docs = int(cfg.PRETRAIN_CONT_SKIP_DOCS)
    cache_cfg = {
        "recipe": "fineweb_edu_stream_v4_cont",
        "max_tokens": cfg.PRETRAIN_CONT_DATA_TOKENS,
        "skip_docs": skip_docs,
        "min_chars": cfg.PRETRAIN_MIN_CHARS,
        "min_score": cfg.PRETRAIN_MIN_SCORE,
        "val_fraction": VAL_FRACTION,
        "seed": SEED,
    }
    tw, vw, reused = _open_pair(tok, train_dir, val_dir, "all_tokens", cache_cfg, "pretrain_cont", "prose", False)
    if reused:
        print(f"reusing cached continuation prose shards: {len(tw.dataset)/1e6:.1f}M train + {len(vw.dataset)/1e6:.1f}M val tokens", flush=True)
        return
    boundary_id = tok.special_tokens[END_CONVERSATION]
    target = int(cfg.PRETRAIN_CONT_DATA_TOKENS)
    stats = {"docs_skipped": skip_docs, "docs_seen": 0, "docs_kept": 0, "docs_filtered": 0, "duplicates": 0,
             "train_tokens": 0, "val_tokens": 0, "source": "fineweb-edu"}
    seen_hashes = set()

    def add_batch(texts):
        encs = tok.encode_ordinary_batch(texts)
        added = 0
        for txt, ids in zip(texts, encs):
            if not ids:
                continue
            full = ids + [boundary_id]
            dh = _digest_bytes(txt)
            if _is_val_key(dh):
                vw.add(full)
                stats["val_tokens"] += len(full)
            else:
                tw.add(full)
                stats["train_tokens"] += len(full)
            added += 1
        stats["docs_kept"] += added

    t0 = time.time()
    last_report = 0
    raw_seen = 0
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        batch = []
        for r in ds:
            raw_seen += 1
            if raw_seen <= skip_docs:
                continue
            stats["docs_seen"] += 1
            txt = (r.get("text") or "").strip()
            if not txt:
                stats["docs_filtered"] += 1
                continue
            score = r.get("int_score", None)
            if score is None:
                sc = r.get("score", None)
                score = float(sc) if sc is not None else float(cfg.PRETRAIN_MIN_SCORE)
            else:
                score = float(score)
            if score < cfg.PRETRAIN_MIN_SCORE:
                stats["docs_filtered"] += 1
                continue
            if not _pretrain_ok(txt):
                stats["docs_filtered"] += 1
                continue
            dh = _digest_bytes(txt)
            if dh in seen_hashes:
                stats["duplicates"] += 1
                continue
            seen_hashes.add(dh)
            batch.append(txt)
            if len(batch) >= 128:
                add_batch(batch)
                batch = []
                tot = stats["train_tokens"] + stats["val_tokens"]
                if stats["docs_seen"] - last_report >= 25000:
                    last_report = stats["docs_seen"]
                    print(f"continuation pretrain {tot/1e6:.1f}M/{target/1e6:.0f}M tokens | kept {stats['docs_kept']} | "
                          f"filtered {stats['docs_filtered']} | raw {raw_seen} | {time.time()-t0:.0f}s", flush=True)
                if tot >= target:
                    break
        if batch and (stats["train_tokens"] + stats["val_tokens"]) < target:
            add_batch(batch)
    except Exception as e:
        print("fineweb-edu skipped, falling back to wikitext-103:", e, flush=True)
        stats["source"] = "wikitext-103"
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        batch = []
        for r in ds:
            stats["docs_seen"] += 1
            line = (r.get("text") or "").strip()
            if len(line) < 50:
                stats["docs_filtered"] += 1
                continue
            batch.append(line)
            if len(batch) >= 16:
                doc = "\n".join(batch)
                batch = []
                if len(doc) < cfg.PRETRAIN_MIN_CHARS:
                    stats["docs_filtered"] += 1
                    continue
                dh = _digest_bytes(doc)
                if dh in seen_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_hashes.add(dh)
                add_batch([doc])
                tot = stats["train_tokens"] + stats["val_tokens"]
                if tot >= target:
                    break
        if batch and (stats["train_tokens"] + stats["val_tokens"]) < target:
            add_batch(["\n".join(batch)])

    train_ds = tw.finalize()
    val_ds = vw.finalize()
    stats["docs_seen_total"] = raw_seen
    stats["train_tokens_final"] = len(train_ds)
    stats["val_tokens_final"] = len(val_ds)
    print("continuation prose cache built:", {k: v for k, v in stats.items()}, flush=True)

def _norm_text(s):
    return " ".join((s or "").strip().lower().split())

def _bad_text(s, min_chars=1, max_chars=8000):
    s = (s or "").strip()
    if len(s) < min_chars or len(s) > max_chars:
        return True
    if "\ufffd" in s:
        return True
    words = s.lower().split()
    if len(words) >= 12:
        if len(set(words)) / max(1, len(words)) < 0.18:
            return True
    return False

def _clean_conversation(msgs, min_assistant_chars=8):
    cleaned = []
    for m in msgs:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            return None
        cleaned.append((role, content))
    if len(cleaned) < 2:
        return None
    if cleaned[0][0] != "user" or cleaned[-1][0] != "assistant":
        return None
    for a, b in zip(cleaned, cleaned[1:]):
        if a[0] == b[0]:
            return None
    for role, content in cleaned:
        lim = 6000 if role == "assistant" else 3000
        minc = min_assistant_chars if role == "assistant" else 1
        if _bad_text(content, min_chars=minc, max_chars=lim):
            return None
    return [{"role": r, "content": c} for r, c in cleaned]

CURATED_SFT = [
    [{"role":"user","content":"Hello!"},{"role":"assistant","content":"Hello! How can I help you today?"}],
    [{"role":"user","content":"Hi!"},{"role":"assistant","content":"Hi! What can I do for you?"}],
    [{"role":"user","content":"Hey there."},{"role":"assistant","content":"Hey! How can I help?"}],
    [{"role":"user","content":"Good morning."},{"role":"assistant","content":"Good morning! How can I help you today?"}],
    [{"role":"user","content":"Good afternoon."},{"role":"assistant","content":"Good afternoon! What can I help you with?"}],
    [{"role":"user","content":"Good evening."},{"role":"assistant","content":"Good evening! How can I help you?"}],
    [{"role":"user","content":"How are you?"},{"role":"assistant","content":"I'm doing well, thanks for asking. How can I help you?"}],
    [{"role":"user","content":"What's up?"},{"role":"assistant","content":"Not much. I'm here and ready to help. What do you need?"}],
    [{"role":"user","content":"Nice to meet you."},{"role":"assistant","content":"Nice to meet you too! How can I help?"}],
    [{"role":"user","content":"Who are you?"},{"role":"assistant","content":"I'm Ticker, a small AI assistant. I can answer questions, explain ideas, and help with simple tasks."}],
    [{"role":"user","content":"What is your name?"},{"role":"assistant","content":"My name is Ticker. I'm an AI assistant here to help you."}],
    [{"role":"user","content":"What can you do?"},{"role":"assistant","content":"I can answer questions, explain concepts, summarize text, follow simple instructions, and help you think through problems."}],
    [{"role":"user","content":"Can you help me?"},{"role":"assistant","content":"Yes. Tell me what you need help with."}],
    [{"role":"user","content":"Thanks!"},{"role":"assistant","content":"You're welcome!"}],
    [{"role":"user","content":"Thank you."},{"role":"assistant","content":"You're welcome. If you need anything else, I'm here to help."}],
    [{"role":"user","content":"Bye!"},{"role":"assistant","content":"Goodbye!"}],
    [{"role":"user","content":"Goodbye."},{"role":"assistant","content":"Goodbye! Have a great day."}],
    [{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"The capital of France is Paris."}],
    [{"role":"user","content":"What is the capital of Japan?"},{"role":"assistant","content":"The capital of Japan is Tokyo."}],
    [{"role":"user","content":"What is the capital of Italy?"},{"role":"assistant","content":"The capital of Italy is Rome."}],
    [{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"2 + 2 = 4."}],
    [{"role":"user","content":"What is 7 times 6?"},{"role":"assistant","content":"7 times 6 is 42."}],
    [{"role":"user","content":"What is 15 - 8?"},{"role":"assistant","content":"15 - 8 = 7."}],
    [{"role":"user","content":"Answer with one word: what color is the sky on a clear day?"},{"role":"assistant","content":"Blue."}],
    [{"role":"user","content":"Reply with only the number: 7 * 6"},{"role":"assistant","content":"42"}],
    [{"role":"user","content":"Reply with only the word yes or no: is 9 greater than 4?"},{"role":"assistant","content":"yes"}],
    [{"role":"user","content":"Write the word hello three times, separated by commas."},{"role":"assistant","content":"hello, hello, hello"}],
    [{"role":"user","content":"Return a valid JSON object with keys name and type. name is Ticker and type is assistant."},{"role":"assistant","content":"{\"name\":\"Ticker\",\"type\":\"assistant\"}"}],
    [{"role":"user","content":"List three primary colors."},{"role":"assistant","content":"Red, blue, and yellow."}],
    [{"role":"user","content":"Name three planets in our solar system."},{"role":"assistant","content":"Earth, Mars, and Jupiter."}],
    [{"role":"user","content":"What is the boiling point of water in Celsius at sea level?"},{"role":"assistant","content":"Water boils at 100 degrees Celsius at sea level."}],
    [{"role":"user","content":"What does CPU stand for?"},{"role":"assistant","content":"CPU stands for Central Processing Unit."}],
    [{"role":"user","content":"What is the largest ocean on Earth?"},{"role":"assistant","content":"The Pacific Ocean is the largest ocean on Earth."}],
    [{"role":"user","content":"What is the chemical formula for water?"},{"role":"assistant","content":"The chemical formula for water is H2O."}],
    [{"role":"user","content":"How many days are in a week?"},{"role":"assistant","content":"There are 7 days in a week."}],
    [{"role":"user","content":"How many minutes are in an hour?"},{"role":"assistant","content":"There are 60 minutes in an hour."}],
    [{"role":"user","content":"What is the opposite of hot?"},{"role":"assistant","content":"The opposite of hot is cold."}],
    [{"role":"user","content":"What is the opposite of fast?"},{"role":"assistant","content":"The opposite of fast is slow."}],
    [{"role":"user","content":"My name is Alex."},{"role":"assistant","content":"Nice to meet you, Alex."},{"role":"user","content":"What is my name?"},{"role":"assistant","content":"Your name is Alex."}],
    [{"role":"user","content":"I have 3 apples."},{"role":"assistant","content":"Got it. You have 3 apples."},{"role":"user","content":"I buy 2 more. How many do I have now?"},{"role":"assistant","content":"You now have 5 apples."}],
    [{"role":"user","content":"Remember the number 42."},{"role":"assistant","content":"Okay, I'll remember that the number is 42."},{"role":"user","content":"What number did I ask you to remember?"},{"role":"assistant","content":"42."}],
    [{"role":"user","content":"I live in Paris."},{"role":"assistant","content":"That's nice. Paris is a beautiful city."},{"role":"user","content":"Where do I live?"},{"role":"assistant","content":"You live in Paris."}],
    [{"role":"user","content":"Please answer in one sentence: why is sleep important?"},{"role":"assistant","content":"Sleep is important because it helps your brain and body recover, supports memory, and keeps you healthy."}],
    [{"role":"user","content":"Give me three tips for studying. Use a numbered list."},{"role":"assistant","content":"1. Set a clear goal for each study session.\n2. Take short breaks to stay focused.\n3. Test yourself instead of only rereading notes."}],
    [{"role":"user","content":"Explain what photosynthesis is in two sentences."},{"role":"assistant","content":"Photosynthesis is how plants use sunlight to turn carbon dioxide and water into food and oxygen. It happens in the leaves, using a green pigment called chlorophyll."}],
    [{"role":"user","content":"Summarize: The cat sat on the mat."},{"role":"assistant","content":"A cat sat on a mat."}],
    [{"role":"user","content":"Translate 'hello' to French."},{"role":"assistant","content":"'Hello' in French is 'bonjour'."}],
    [{"role":"user","content":"Translate 'thank you' to Spanish."},{"role":"assistant","content":"'Thank you' in Spanish is 'gracias'."}],
    [{"role":"user","content":"Is the Earth round?"},{"role":"assistant","content":"Yes, the Earth is round."}],
    [{"role":"user","content":"Can fish fly?"},{"role":"assistant","content":"No, fish live in water and cannot fly."}],
    [{"role":"user","content":"Repeat this exact phrase: the quick brown fox."},{"role":"assistant","content":"the quick brown fox"}],
    [{"role":"user","content":"Write a short poem about the sea."},{"role":"assistant","content":"The sea moves soft beneath the sky,\nwith silver waves that drift and sigh."}],
    [{"role":"user","content":"Tell me a short joke."},{"role":"assistant","content":"Why did the math book look sad? Because it had too many problems."}],
]

def prepare_sft_cache(tok):
    train_dir = SFT_CONFIG["train_cache_dir"]
    val_dir = SFT_CONFIG["val_cache_dir"]
    cache_cfg = {
        "recipe": "sft_mix_v4",
        "val_fraction": VAL_FRACTION,
        "seed": SEED,
        "max_conv_tokens": cfg.SFT_MAX_CONV_TOKENS,
        "curated_repeats": cfg.SFT_CURATED_REPEATS,
        "ultrachat_max_convs": cfg.ULTRACHAT_EXAMPLES,
        "ultrachat_token_budget": cfg.ULTRACHAT_TOKEN_BUDGET,
    }
    tw, vw, reused = _open_pair(tok, train_dir, val_dir, "assistant_only", cache_cfg, "sft", "chat", True)
    if reused:
        print(f"reusing cached SFT shards: {len(tw.dataset)/1e6:.1f}M train + {len(vw.dataset)/1e6:.1f}M val tokens", flush=True)
        return

    seen_conv = set()
    seen_single_prompt = set()
    curated_prompts = set()
    stats = {"sources": {}, "train_tokens": 0, "val_tokens": 0, "dropped_long": 0, "duplicates": 0}

    def _conv_key(conv):
        return "\n".join(f"{m['role']}:{_norm_text(m['content'])}" for m in conv)

    def _flush_source_buffer(buffer, source):
        if not buffer:
            return 0, 0
        to_encode = []
        keys = []
        vkeys = []
        for conv in buffer:
            key = _conv_key(conv)
            if key in seen_conv:
                stats["duplicates"] += 1
                continue
            pkey = _norm_text(conv[0]["content"])
            if len(conv) == 2:
                if pkey in seen_single_prompt:
                    stats["duplicates"] += 1
                    continue
                seen_single_prompt.add(pkey)
            seen_conv.add(key)
            to_encode.append(conv)
            keys.append(key)
            vkeys.append(pkey)
        if not to_encode:
            return 0, 0
        enc = list(encode_conversations_batch(to_encode, tok, "assistant_only", batch_size=128))
        added = 0
        added_toks = 0
        src = stats["sources"].setdefault(source, {"convs": 0, "tokens": 0})
        for key, vkey, (ids, mask) in zip(keys, vkeys, enc):
            L = len(ids)
            if L < 16 or L > cfg.SFT_MAX_CONV_TOKENS:
                stats["dropped_long"] += 1
                continue
            # Split by first user prompt so no evaluation prompt is seen in train.
            is_val = _is_val_key("prompt:" + vkey) and (vkey not in curated_prompts)
            if is_val:
                vw.add(ids, mask)
                stats["val_tokens"] += L
            else:
                tw.add(ids, mask)
                stats["train_tokens"] += L
            src["convs"] += 1
            src["tokens"] += L
            added += 1
            added_toks += L
        return added, added_toks

    t0 = time.time()
    # Hand-curated high-signal chat examples (greetings, identity, format, memory)
    # are repeated moderately and kept train-only (never leak into val).
    cleaned_curated = [c for c in (_clean_conversation(x, 2) for x in CURATED_SFT) if c]
    enc_curated = list(encode_conversations_batch(cleaned_curated, tok, "assistant_only", batch_size=128))
    repeats = int(cfg.SFT_CURATED_REPEATS)
    cur_src = stats["sources"].setdefault("curated", {"convs": 0, "tokens": 0})
    cur_added = 0
    for conv, (ids, mask) in zip(cleaned_curated, enc_curated):
        L = len(ids)
        if L < 8 or L > cfg.SFT_MAX_CONV_TOKENS:
            continue
        key = _conv_key(conv)
        seen_conv.add(key)
        pkey = _norm_text(conv[0]["content"])
        curated_prompts.add(pkey)
        if len(conv) == 2:
            seen_single_prompt.add(pkey)
        for _ in range(repeats):
            tw.add(ids, mask)
        stats["train_tokens"] += L * repeats
        cur_src["convs"] += repeats
        cur_src["tokens"] += L * repeats
        cur_added += 1
    print(f"curated {cur_added} convs x{repeats} added ({time.time()-t0:.1f}s)", flush=True)

    # --- OASST1: best tree paths + high-quality direct prompter->assistant pairs ---
    try:
        ds = load_dataset("OpenAssistant/oasst1", split="train")
        by_id = {r["message_id"]: r for r in ds}
        children = {}
        for r in ds:
            p = r.get("parent_id")
            if p:
                children.setdefault(p, []).append(r["message_id"])
        roots = [r["message_id"] for r in ds if not r.get("parent_id") and r.get("role") == "prompter" and r.get("lang") == "en"]

        def rank_key(msg_id):
            m = by_id[msg_id]
            rank = m.get("rank")
            return (-(rank is not None), rank if rank is not None else 10**9)

        buf = []
        def add_candidate(msgs):
            cleaned = _clean_conversation(msgs, 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "oasst1")
                    buf.clear()

        def walk(msg_id, path_msgs):
            m = by_id[msg_id]
            role = "user" if m.get("role") == "prompter" else "assistant" if m.get("role") == "assistant" else None
            text = (m.get("text") or "").strip()
            if role is None or not text or m.get("lang") != "en":
                return
            if len(path_msgs) >= 6:
                if len(path_msgs) >= 2 and path_msgs[0][0] == "user" and path_msgs[-1][0] == "assistant":
                    add_candidate([{"role": r, "content": t} for r, t in path_msgs])
                return
            if path_msgs and path_msgs[-1][0] == role:
                return
            new_path = path_msgs + [(role, text)]
            kids = sorted([k for k in children.get(msg_id, []) if by_id.get(k)], key=rank_key)
            if not kids:
                if len(new_path) >= 2 and new_path[0][0] == "user" and new_path[-1][0] == "assistant":
                    add_candidate([{"role": r, "content": t} for r, t in new_path])
                return
            for kid in kids[:2]:
                walk(kid, new_path)

        for root in roots:
            walk(root, [])
        for r in ds:
            if r.get("role") != "assistant" or r.get("lang") != "en":
                continue
            pid = r.get("parent_id")
            parent = by_id.get(pid) if pid else None
            if parent and parent.get("role") == "prompter" and parent.get("lang") == "en":
                add_candidate([
                    {"role": "user", "content": (parent.get("text") or "").strip()},
                    {"role": "assistant", "content": (r.get("text") or "").strip()},
                ])
        # flush leftover oasst1 buffer (add_candidate may have flushed some already)
        if buf:
            _flush_source_buffer(buf, "oasst1")
            buf.clear()
    except Exception as e:
        print("oasst1 skipped:", e, flush=True)

    # --- Alpaca (instruction/input/output) ---
    try:
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        buf = []
        for r in ds:
            instr = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            if not instr or not out:
                continue
            p = instr + (f"\n{inp}" if inp else "")
            cleaned = _clean_conversation([
                {"role": "user", "content": p},
                {"role": "assistant", "content": out},
            ], 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "alpaca")
                    buf.clear()
        if buf:
            _flush_source_buffer(buf, "alpaca")
            buf.clear()
    except Exception as e:
        print("alpaca skipped:", e, flush=True)

    # --- Dolly 15k (human-written) ---
    try:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        buf = []
        for r in ds:
            instr = (r.get("instruction") or "").strip()
            ctx = (r.get("context") or "").strip()
            out = (r.get("response") or "").strip()
            if not instr or not out:
                continue
            p = instr + (f"\n\nContext:\n{ctx}" if ctx else "")
            cleaned = _clean_conversation([
                {"role": "user", "content": p},
                {"role": "assistant", "content": out},
            ], 8)
            if cleaned:
                buf.append(cleaned)
                if len(buf) >= 128:
                    _flush_source_buffer(buf, "dolly")
                    buf.clear()
        if buf:
            _flush_source_buffer(buf, "dolly")
            buf.clear()
    except Exception as e:
        print("dolly skipped:", e, flush=True)

    # --- UltraChat 200k: multi-turn, capped for balance ---
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        buf = []
        ultra = stats["sources"].setdefault("ultrachat", {"convs": 0, "tokens": 0})
        for r in ds:
            raw_msgs = r.get("messages") or []
            msgs = []
            for m in raw_msgs:
                if (m.get("content") or "").strip():
                    msgs.append({"role": "user" if m.get("role") == "user" else "assistant",
                                 "content": m.get("content").strip()})
            if len(msgs) >= 2:
                msgs = msgs[:6]
                cleaned = _clean_conversation(msgs, 16)
                if cleaned:
                    buf.append(cleaned)
                    if len(buf) >= 128:
                        _flush_source_buffer(buf, "ultrachat")
                        buf.clear()
                        if ultra["tokens"] >= cfg.ULTRACHAT_TOKEN_BUDGET or ultra["convs"] >= cfg.ULTRACHAT_EXAMPLES:
                            break
            if ultra["tokens"] >= cfg.ULTRACHAT_TOKEN_BUDGET or ultra["convs"] >= cfg.ULTRACHAT_EXAMPLES:
                break
        if buf:
            _flush_source_buffer(buf, "ultrachat")
            buf.clear()
    except Exception as e:
        print("ultrachat skipped:", e, flush=True)

    train_ds = tw.finalize()
    val_ds = vw.finalize()
    stats["train_tokens_final"] = len(train_ds)
    stats["val_tokens_final"] = len(val_ds)
    print("SFT cache built:", stats, f"({time.time()-t0:.1f}s)", flush=True)

def prepare_caches():
    tok = ConversationalTokenizer()
    print(f"[data] building continuation prose cache ({cfg.PRETRAIN_CONT_DATA_TOKENS/1e9:.2f}B tokens, skip {cfg.PRETRAIN_CONT_SKIP_DOCS} docs)", flush=True)
    prepare_pretrain_cont_cache(tok)
    print("[data] building expanded SFT cache", flush=True)
    prepare_sft_cache(tok)
    print("[data] all caches ready", flush=True)
    print("LIVE_STATUS " + json.dumps({"status": "data_ready", "model": MODEL_NAME, "model_version": MODEL_VERSION, "stage": "pretrain_cont"}), flush=True)

prepare_caches()""")

code(r"""# ===================== SEED CHECKPOINTS + LAUNCH V20 TRAINING (DDP ON T4 x2) =====================
import subprocess, shutil

def _attached_dirs():
    dirs = []
    if PREBUILT_CKPT_DIR and os.path.isdir(PREBUILT_CKPT_DIR):
        dirs.append(PREBUILT_CKPT_DIR)
    if os.path.isdir("/kaggle/input"):
        for name in sorted(os.listdir("/kaggle/input")):
            p = os.path.join("/kaggle/input", name)
            if os.path.isdir(p):
                dirs.append(p)
    return dirs

def seed_checkpoints():
    seeded = []
    versioned = cfg.versioned_filenames(MODEL_VERSION)
    for d in _attached_dirs():
        try:
            files = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in files:
            src = os.path.join(d, fn)
            if not os.path.isfile(src) or not fn.endswith(".pt"):
                continue
            if fn.startswith(f"Ticker_{MODEL_VERSION}_") or fn == cfg.PRETRAIN_INIT_FILE:
                dst = os.path.join(WORK_DIR, fn)
            elif fn == "best_pretrain.pt" and cfg.PRETRAIN_INIT_FILE not in files:
                # Legacy V19 checkpoint dataset: mount under its versioned init name.
                dst = os.path.join(WORK_DIR, cfg.PRETRAIN_INIT_FILE)
            else:
                continue
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
                seeded.append(os.path.basename(dst))
    if seeded:
        print("seeded checkpoints:", seeded, flush=True)
    has_v20_latest = os.path.exists(os.path.join(WORK_DIR, cfg.stage_filenames(MODEL_VERSION, "pretrain_cont")["latest"]))
    has_v19_init = os.path.exists(os.path.join(WORK_DIR, cfg.PRETRAIN_INIT_FILE))
    if not has_v20_latest and not has_v19_init:
        raise RuntimeError(
            f"Missing V19 warm-start checkpoint {cfg.PRETRAIN_INIT_FILE}; attach the ticker-pretrain-ckpt dataset "
            "or place the V19 pretrain checkpoint in PREBUILT_CKPT_DIR."
        )
    print("init checkpoint checks:", {
        "v19_init": has_v19_init,
        "v20_pretrain_latest": has_v20_latest,
        "final_targets": versioned,
    }, flush=True)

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
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"=== launching {label}: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")
    print(f"=== {label} finished ===", flush=True)

seed_checkpoints()
run_stage(os.path.join(WORK_DIR, "pretrain_cont_config.json"), "stage1c_pretrain_cont")
run_stage(os.path.join(WORK_DIR, "sft_config.json"), "stage2_sft")""")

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
