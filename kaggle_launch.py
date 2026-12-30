"""Kaggle launch helpers: GPU stage tuning, config files, checkpoint seeding, torchrun."""
import json
import math
import os
import shutil
import subprocess
import sys

import config as cfg


def tune_stage(cfg_stage, seq, device, gpu_names, n_gpu=None):
    """Scale batch/accum for larger GPUs; keep proven T4 defaults."""
    if device != "cuda":
        return cfg_stage
    if n_gpu is None:
        n_gpu = max(1, len(gpu_names))
    name = " ".join(gpu_names).lower()
    if "h100" in name or "a100" in name:
        cfg_stage["batch_size"] = 16 if seq <= 512 else 8
        cfg_stage["grad_accum"] = 8
    elif "l4" in name:
        cfg_stage["batch_size"] = 8 if seq <= 512 else 4
        cfg_stage["grad_accum"] = 8
    else:
        # T4/P100 class: 16 GB cards OOM with a seq-1024 micro-batch of 20
        # because the document attention mask materializes an fp32 score matrix.
        # Batch 16 with 4 micro-steps stays near 131k tokens and fits in memory.
        cfg_stage["batch_size"] = 32 if seq <= 512 else 16
        cfg_stage["grad_accum"] = 4
    # Global tokens/step across all GPUs.
    cfg_stage["tokens_per_step"] = cfg_stage["batch_size"] * cfg_stage["grad_accum"] * seq * n_gpu
    # Keep the token budget stable when tuning changes tokens/step.
    target_tokens = cfg_stage.get("target_tokens")
    if target_tokens:
        cfg_stage["max_steps"] = math.ceil(int(target_tokens) / max(1, cfg_stage["tokens_per_step"]))
    cfg_stage["compile"] = True
    cfg_stage["eval_max_new_tokens"] = 128
    return cfg_stage


STAGE_SEQS = {
    "pretrain_512": 512,
    "pretrain_1024": 1024,
    "pretrain_cont": 1024,
    "sft": 1024,
}


def prepare_stage_configs(work_dir, cache_root, model_name=None, device="cpu", gpu_names=(), compile=True, run_id=None):
    """Build versioned stage configs, tune them for the GPU, and write JSON files."""
    model_name = model_name or cfg.MODEL_NAME
    pretrain_512, pretrain_1024, pretrain_cont, sft = cfg.build_stage_configs(
        work_dir, cache_root, model_name=model_name, compile=compile
    )
    configs = {
        "pretrain_512": tune_stage(pretrain_512, 512, device, gpu_names),
        "pretrain_1024": tune_stage(pretrain_1024, 1024, device, gpu_names),
        "pretrain_cont": tune_stage(pretrain_cont, 1024, device, gpu_names),
        "sft": tune_stage(sft, 1024, device, gpu_names),
    }
    if run_id:
        for stage_cfg in configs.values():
            stage_cfg["run_id"] = run_id
    for name, stage_cfg in configs.items():
        path = os.path.join(work_dir, f"{name}_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stage_cfg, f, indent=2)
    return configs


def _attached_dirs(ckpt_dir="", input_dir="/kaggle/input"):
    """Return dirs that hold checkpoints, walking the full mount tree.

    Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<dataset>/ and
    /kaggle/input/<dataset>/ depending on the mount style, so a single
    top-level listdir misses the files.
    """
    dirs = []
    seen = set()
    if ckpt_dir and os.path.isdir(ckpt_dir):
        dirs.append(ckpt_dir)
        seen.add(os.path.normcase(os.path.abspath(ckpt_dir)))
    if input_dir and os.path.isdir(input_dir):
        for root, subdirs, files in os.walk(input_dir):
            subdirs.sort()
            if not any(f.endswith(".pt") for f in files):
                continue
            key = os.path.normcase(os.path.abspath(root))
            if key not in seen:
                dirs.append(root)
                seen.add(key)
    return dirs


def seed_checkpoints(work_dir, model_version=None, ckpt_dir="", input_dir="/kaggle/input"):
    """Copy attached versioned checkpoints into work_dir and verify an init exists."""
    model_version = model_version or cfg.MODEL_VERSION
    seeded = []
    versioned = cfg.versioned_filenames(model_version)
    wanted = {
        cfg.PRETRAIN_INIT_FILE,
        getattr(cfg, "SFT_INIT_FILE", ""),
        cfg.stage_filenames(model_version, "pretrain_cont")["latest"],
        cfg.stage_filenames(model_version, "pretrain_cont")["best"],
    }
    wanted.discard("")
    for d in _attached_dirs(ckpt_dir, input_dir):
        try:
            files = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in files:
            src = os.path.join(d, fn)
            if not os.path.isfile(src) or not fn.endswith(".pt"):
                continue
            if fn.startswith(f"Ticker_{model_version}_") or fn in wanted:
                dst = os.path.join(work_dir, fn)
            elif fn == "best_pretrain.pt" and cfg.PRETRAIN_INIT_FILE not in files:
                # Legacy V19 checkpoint dataset: mount under its versioned init name.
                dst = os.path.join(work_dir, cfg.PRETRAIN_INIT_FILE)
            else:
                continue
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
                seeded.append(os.path.basename(dst))
    if seeded:
        print("seeded checkpoints:", seeded, flush=True)
    checks = {
        "pretrain_init": os.path.exists(os.path.join(work_dir, cfg.PRETRAIN_INIT_FILE)),
        "sft_init": os.path.exists(os.path.join(work_dir, getattr(cfg, "SFT_INIT_FILE", ""))),
        "model_pretrain_latest": os.path.exists(
            os.path.join(work_dir, cfg.stage_filenames(model_version, "pretrain_cont")["latest"])
        ),
        "model_pretrain_best": os.path.exists(
            os.path.join(work_dir, cfg.stage_filenames(model_version, "pretrain_cont")["best"])
        ),
        "final_targets": versioned,
    }
    if not (checks["sft_init"] or checks["model_pretrain_latest"] or checks["model_pretrain_best"] or checks["pretrain_init"]):
        raise RuntimeError(
            "Missing init checkpoint. Attach a dataset containing "
            f"{getattr(cfg, 'SFT_INIT_FILE', cfg.PRETRAIN_INIT_FILE)} (preferred for SFT-only) "
            f"or {cfg.PRETRAIN_INIT_FILE} / versioned pretrain checkpoints."
        )
    print("init checkpoint checks:", checks, flush=True)


def run_stage(cfg_path, label, work_dir, n_gpu=None, python=None):
    """Run one stage with torchrun when GPUs are present, streaming its output."""
    python = python or sys.executable
    trainer = os.path.join(work_dir, "kaggle_trainer.py")
    if n_gpu is None:
        import torch
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu > 0:
        cmd = [python, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={n_gpu}", trainer]
    else:
        cmd = [python, trainer]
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
