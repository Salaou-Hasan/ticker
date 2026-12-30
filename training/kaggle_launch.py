"""Kaggle launch helpers: GPU stage tuning, config files, checkpoint seeding, torchrun."""
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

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
        work_dir,
        cache_root,
        model_name=model_name,
        compile=compile,
        version=cfg.MODEL_VERSION,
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


CONT_CACHE_SUBDIRS = ("pretrain_cont_train", "pretrain_cont_val")


def cache_root_ready(cache_root, subdirs=CONT_CACHE_SUBDIRS):
    """True when cache_root holds metadata.json for every cache subdir."""
    if not cache_root:
        return False
    return all(os.path.isfile(os.path.join(cache_root, s, "metadata.json")) for s in subdirs)


def _find_ready_cache_dir(base, subdirs=CONT_CACHE_SUBDIRS):
    if not base or not os.path.exists(base) or os.path.isfile(base):
        return ""
    if cache_root_ready(base, subdirs):
        return base
    nested = os.path.join(base, "token_cache")
    if cache_root_ready(nested, subdirs):
        return nested
    for root, dirs, _files in os.walk(base):
        dirs.sort()
        if cache_root_ready(root, subdirs):
            return root
    return ""


def _archive_has_cache(archive_path, subdirs=CONT_CACHE_SUBDIRS):
    try:
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path) as zf:
                names = zf.namelist()
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tf:
                names = tf.getnames()
        else:
            return False
    except Exception:
        return False
    found = {s: False for s in subdirs}
    for name in names:
        parts = name.replace("\\", "/").rstrip("/").split("/")
        if len(parts) >= 2 and parts[-1] == "metadata.json" and parts[-2] in found:
            found[parts[-2]] = True
    return all(found.values())


def _safe_extract(archive_path, dest):
    base = os.path.realpath(dest)

    def ok(name):
        full = os.path.realpath(os.path.join(base, name.replace("\\", "/")))
        return full == base or full.startswith(base + os.sep)

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            members = [n for n in zf.namelist() if ok(n)]
            zf.extractall(dest, members=members)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            members = [m for m in tf.getmembers() if (m.isfile() or m.isdir()) and ok(m.name)]
            try:
                tf.extractall(dest, members=members, filter="data")
            except TypeError:
                tf.extractall(dest, members=members)


def _extract_cache_archive(archive_path, work_dir, subdirs=CONT_CACHE_SUBDIRS):
    if not _archive_has_cache(archive_path, subdirs):
        return ""
    dest = os.path.join(work_dir, "prebuilt_cache", "token_cache")
    ready = _find_ready_cache_dir(dest, subdirs)
    if ready:
        return ready
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest, exist_ok=True)
    print(f"[cache] extracting prebuilt token cache archive: {archive_path}", flush=True)
    _safe_extract(archive_path, dest)
    return _find_ready_cache_dir(dest, subdirs)


def find_prebuilt_cache(prebuilt_dir="", input_dir="/kaggle/input", work_dir="",
                        subdirs=CONT_CACHE_SUBDIRS):
    """Find a complete pre-tokenized cache from PREBUILT_CACHE_DIR or attached datasets.

    Accepts a cache root, a dataset folder that holds token_cache/, or a dataset
    archive (token_cache.tar / .zip). Archives are extracted under work_dir.
    Returns "" when no complete cache exists.
    """
    bases = []
    if prebuilt_dir:
        bases.append(prebuilt_dir)
    if input_dir and os.path.isdir(input_dir):
        if not (prebuilt_dir and os.path.abspath(prebuilt_dir).startswith(os.path.abspath(input_dir))):
            bases.append(input_dir)
    for base in bases:
        hit = _find_ready_cache_dir(base, subdirs)
        if hit:
            return hit
    archives = []
    for base in bases:
        if os.path.isfile(base):
            archives.append(base)
            continue
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs.sort()
            for fn in sorted(files):
                if fn.lower().endswith((".tar", ".tar.gz", ".tgz", ".zip")):
                    archives.append(os.path.join(root, fn))
    for archive in archives:
        hit = _extract_cache_archive(archive, work_dir or "/kaggle/working", subdirs)
        if hit:
            return hit
    return ""


def write_dataset_metadata(dataset_dir, dataset_id, title=None):
    """Write Kaggle dataset metadata so dataset_dir can be uploaded as a dataset."""
    os.makedirs(dataset_dir, exist_ok=True)
    title = title or dataset_id.split("/")[-1].replace("-", " ").title()
    meta = {"title": title[:50], "id": dataset_id, "licenses": [{"name": "CC0-1.0"}]}
    path = os.path.join(dataset_dir, "dataset-metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def _kaggle_credentials_available():
    if os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    for path in (os.path.expanduser("~/.kaggle/access_token"), os.path.expanduser("~/.kaggle/kaggle.json")):
        if os.path.isfile(path):
            return True
    return False


def save_cache_dataset(dataset_dir, dataset_id, publish=True, message="Ticker token cache"):
    """Mark the cache folder as a Kaggle dataset and upload it when credentials exist.

    Returns True when the dataset was created or updated. Never raises: on
    missing credentials or upload errors it prints how to publish manually.
    """
    try:
        write_dataset_metadata(dataset_dir, dataset_id)
    except Exception as e:
        print(f"[cache] could not write dataset metadata: {e}", flush=True)
        return False
    if not publish:
        return False
    if not _kaggle_credentials_available():
        print(f"[cache] no Kaggle API credentials; cache stays in {dataset_dir}. "
              "Download it or save it as a dataset named " f"{dataset_id}, then attach it and set PREBUILT_CACHE_DIR.", flush=True)
        return False
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as e:
        print(f"[cache] Kaggle authenticate failed: {e}", flush=True)
        return False
    try:
        resp = api.dataset_create_new(dataset_dir, public=False, quiet=True, convert_to_csv=False, dir_mode="tar")
        if getattr(resp, "error", None):
            resp = api.dataset_create_version(dataset_dir, version_notes=message, quiet=True,
                                              convert_to_csv=False, dir_mode="tar")
        print(f"[cache] published token cache dataset: {dataset_id}", flush=True)
        return True
    except Exception as e:
        try:
            api.dataset_create_version(dataset_dir, version_notes=message, quiet=True,
                                       convert_to_csv=False, dir_mode="tar")
            print(f"[cache] published new version of token cache dataset: {dataset_id}", flush=True)
            return True
        except Exception as e2:
            print(f"[cache] dataset upload failed ({e}; {e2}). Cache stays in {dataset_dir}.", flush=True)
            return False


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


def push_kernel(kernel_dir, kaggle_executable="kaggle"):
    """Push a Kaggle kernel directory using the same CLI contract as launch scripts."""
    kernel_dir = os.path.abspath(os.fspath(kernel_dir))
    cmd = [kaggle_executable, "kernels", "push", "-p", kernel_dir]
    print(f"=== pushing Kaggle kernel: {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), check=True)


def run_stage(cfg_path, label, work_dir, n_gpu=None, python=None):
    """Run one stage with torchrun when GPUs are present, streaming its output."""
    python = python or sys.executable
    trainer = os.path.join(work_dir, "kaggle_trainer.py")
    if not os.path.exists(trainer):
        # Kernels that clone the repo instead of %%writefile-ing modules into
        # work_dir still need to launch the trainer from the repo checkout.
        candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_trainer.py")
        if os.path.exists(candidate):
            trainer = candidate
    trainer_dir = os.path.dirname(os.path.abspath(trainer))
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
    pythonpath = [work_dir, trainer_dir]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath))
    print(f"=== launching {label}: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")
    print(f"=== {label} finished ===", flush=True)
