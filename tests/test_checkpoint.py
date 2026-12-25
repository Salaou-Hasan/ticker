import json
import os
import numpy as np
import torch

import kaggle_trainer
from model import GPT


def test_checkpoint_version_mismatch(tmp_path):
    m = GPT(vocab_size=32, max_seq=8, n_layer=1, n_head=2, n_kv_head=1, dim=8, mlp_mult=2, dropout=0.0)
    p = str(tmp_path / "ckpt.pt")
    kaggle_trainer.atomic_torch_save(
        {"model_state": m.state_dict(), "config": {"vocab_size": 32}, "tokenizer_version": "1.0.0"},
        p,
    )
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck.get("tokenizer_version") == "1.0.0"
    assert ck.get("tokenizer_version") != "1.1.0"
    assert not os.path.exists(p + ".tmp")


def test_kaggle_trainer_two_stage_and_resume_cpu(tmp_path, monkeypatch):
    from data_cache import build_cache, build_text_cache
    from tokenizer import ConversationalTokenizer

    work_dir = tmp_path / "work"
    cache_dir = tmp_path / "cache"
    work_dir.mkdir()
    cache_dir.mkdir()

    tok = ConversationalTokenizer()
    pt_train = cache_dir / "pt_train"
    pt_val = cache_dir / "pt_val"
    sft_train = cache_dir / "sft_train"
    sft_val = cache_dir / "sft_val"
    build_text_cache(["hello world pretraining document text."] * 10, tok, str(pt_train), "pt_t", {"b": 8})
    build_text_cache(["hello world validation document text."] * 6, tok, str(pt_val), "pt_v", {"b": 8})
    convs = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there friend"}]] * 8
    build_cache(convs, tok, "assistant_only", str(sft_train), "sft_t", {"b": 8})
    build_cache(convs[:4], tok, "assistant_only", str(sft_val), "sft_v", {"b": 8})

    model_cfg = {
        "vocab_size": 50304, "max_seq": 16, "n_layer": 1,
        "n_head": 2, "n_kv_head": 1, "dim": 8,
        "mlp_hidden": 16, "dropout": 0.0, "qk_norm": True,
    }
    pt_cfg = {
        "model_name": "TickerTest", "stage": "pretrain", "model": model_cfg,
        "batch_size": 2, "grad_accum": 1, "lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 1,
        "max_steps": 2, "eval_interval": 1, "eval_batches": 1, "save_interval": 1,
        "grad_clip": 1.0, "weight_decay": 0.1, "seed": 0, "compile": False,
        "use_doc_mask": True, "doc_boundary_id": 50260,
        "eval_samples": False,
        "work_dir": str(work_dir),
        "train_cache_dir": str(pt_train), "val_cache_dir": str(pt_val),
        "val_cache_dirs": {"prose": str(pt_val), "chat": str(sft_val)},
        "latest_file": "latest_pt.pt", "best_file": "best_pt.pt", "final_file": "final_pt.pt",
        "tokenizer_version": "1.1.0", "loss_mode": "all_tokens", "checkpoint_version": "3.0.0",
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(pt_cfg), encoding="utf-8")
    monkeypatch.setenv("TRAIN_CONFIG", str(cfg_path))
    monkeypatch.setenv("TRAIN_DEVICE", "cpu")
    kaggle_trainer.main()

    assert (work_dir / "best_pt.pt").exists()
    best_ck = torch.load(work_dir / "best_pt.pt", map_location="cpu", weights_only=False)
    assert "optimizer_state" not in best_ck
    assert best_ck["stage"] == "pretrain"
    assert best_ck["dataset_fingerprint"] is not None

    # Resume Stage 1 to step 4
    pt_cfg["max_steps"] = 4
    cfg_path.write_text(json.dumps(pt_cfg), encoding="utf-8")
    kaggle_trainer.main()
    latest_ck = torch.load(work_dir / "latest_pt.pt", map_location="cpu", weights_only=False)
    assert latest_ck["step"] == 4
    assert len(latest_ck["history"]) == 4

    # Stage 2 SFT initialized from Stage 1 best_pt.pt with extended max_seq (curriculum handoff)
    sft_model_cfg = {**model_cfg, "max_seq": 32}
    sft_cfg = {
        **pt_cfg,
        "model": sft_model_cfg,
        "stage": "sft", "max_steps": 2, "loss_mode": "assistant_only",
        "use_doc_mask": False,
        "train_cache_dir": str(sft_train), "val_cache_dir": str(sft_val),
        "init_from": str(work_dir / "best_pt.pt"),
        "latest_file": "latest.pt", "best_file": "best.pt", "final_file": "final.pt",
    }
    cfg_path.write_text(json.dumps(sft_cfg), encoding="utf-8")
    kaggle_trainer.main()
    metrics = json.loads((work_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["stage"] == "sft"
    assert metrics["latest"]["val_loss_chat"] is not None
    assert metrics["latest"]["val_loss_prose"] is not None
