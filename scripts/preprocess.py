import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from script_utils import ensure_repo_on_path, load_jsonl  # noqa: E402
ensure_repo_on_path()

import config as cfg  # noqa: E402
from tokenizer import ConversationalTokenizer  # noqa: E402
from data_cache import build_cache, build_text_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Build train/val sharded uint16 token caches.")
    ap.add_argument("--input", required=True, help="JSONL file (conversations list or {'text': ...})")
    ap.add_argument("--mode", default="conversations", choices=["conversations", "text"])
    ap.add_argument("--cache-dir", default=cfg.CACHE_DIR)
    ap.add_argument("--dataset-id", default=cfg.DATASET_ID)
    ap.add_argument("--loss-mode", default=cfg.LOSS_MODE, choices=["all_tokens", "assistant_only"])
    ap.add_argument("--val-fraction", type=float, default=cfg.VAL_FRACTION)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    args = ap.parse_args()

    tok = ConversationalTokenizer()
    items = load_jsonl(args.input)
    random.Random(args.seed).shuffle(items)

    n_val = max(1, int(len(items) * args.val_fraction)) if len(items) > 1 else 0
    val_items = items[:n_val]
    train_items = items[n_val:] if n_val > 0 else items
    cache_cfg = {"block_size": cfg.BLOCK_SIZE, "mode": args.mode, "val_fraction": args.val_fraction, "seed": args.seed}

    if args.mode == "conversations":
        train_ds = build_cache(train_items, tok, args.loss_mode, os.path.join(args.cache_dir, "train"), f"{args.dataset_id}_train", cache_cfg)
        print("train cached tokens:", len(train_ds), "fingerprint:", train_ds.fingerprint)
        if val_items:
            val_ds = build_cache(val_items, tok, args.loss_mode, os.path.join(args.cache_dir, "val"), f"{args.dataset_id}_val", cache_cfg)
            print("val cached tokens:", len(val_ds), "fingerprint:", val_ds.fingerprint)
    else:
        train_texts = [x["text"] if isinstance(x, dict) else str(x) for x in train_items]
        train_ds = build_text_cache(train_texts, tok, os.path.join(args.cache_dir, "train"), f"{args.dataset_id}_train", cache_cfg)
        print("train cached tokens:", len(train_ds), "fingerprint:", train_ds.fingerprint)
        if val_items:
            val_texts = [x["text"] if isinstance(x, dict) else str(x) for x in val_items]
            val_ds = build_text_cache(val_texts, tok, os.path.join(args.cache_dir, "val"), f"{args.dataset_id}_val", cache_cfg)
            print("val cached tokens:", len(val_ds), "fingerprint:", val_ds.fingerprint)


if __name__ == "__main__":
    main()
