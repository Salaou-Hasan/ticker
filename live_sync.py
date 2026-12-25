"""Bridge live Kaggle training logs to a local metrics.json.

The Kaggle notebook cannot write to this machine. It prints `LIVE_META`,
`LIVE_METRIC` and `LIVE_DONE` lines. This script reads the live Kaggle log
stream (`kaggle kernels logs -f`) and rebuilds the same metrics.json that the
dashboard polls on http://localhost:8000/metrics.

Run:  python live_sync.py
Env:  KAGGLE_KERNEL (default witherunin/chatbot-from-scratch-kaggle)
      LIVE_METRICS_FILE (default metrics.json)
"""
import json
import os
import shutil
import subprocess
import sys
import time

KERNEL = os.environ.get("KAGGLE_KERNEL", "witherunin/chatbot-from-scratch-kaggle")
OUT = os.environ.get("LIVE_METRICS_FILE", "metrics.json")


def write_payload(payload):
    tmp = OUT + ".tmp"
    data = json.dumps(payload, separators=(",", ":"))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
    # Windows denies os.replace while the API is reading the file.
    for _ in range(100):
        try:
            os.replace(tmp, OUT)
            return
        except PermissionError:
            time.sleep(0.01)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(data)
    try:
        os.remove(tmp)
    except OSError:
        pass


state = {"meta": {}, "history": [], "best_val": None, "samples": None}


def kaggle_cmd():
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    return [sys.executable, "-m", "kaggle"]


def run_once():
    meta = state["meta"]
    history = state["history"]
    best_val = state["best_val"]
    samples = state["samples"]
    last_step = history[-1].get("step", 0) if history else 0
    last_stage = meta.get("stage")
    cmd = kaggle_cmd() + ["kernels", "logs", "-f", KERNEL]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        for raw in proc.stdout:
            line = raw.strip()
            if line.startswith("LIVE_META "):
                try:
                    new_meta = json.loads(line[len("LIVE_META "):])
                    if new_meta.get("stage") and last_stage and new_meta.get("stage") != last_stage:
                        # Transitioned from pretrain -> sft; start fresh chart series.
                        history = []
                        last_step = 0
                        best_val = None
                        samples = None
                    meta = new_meta
                    last_stage = meta.get("stage")
                    state["meta"] = meta
                except Exception:
                    pass
                continue
            if not (line.startswith("LIVE_METRIC ") or line.startswith("LIVE_DONE ")):
                continue
            status = "done" if line.startswith("LIVE_DONE ") else "training"
            try:
                m = json.loads(line.split(" ", 1)[1])
            except Exception:
                continue
            if not isinstance(m, dict):
                continue
            bv = m.pop("best_val", None)
            if bv is not None:
                best_val = bv
            new_samples = m.pop("samples", None)
            if new_samples is not None:
                samples = new_samples
            try:
                step = int(m.get("step", 0))
            except (TypeError, ValueError):
                continue
            state["meta"] = meta
            state["best_val"] = best_val
            state["samples"] = samples
            if step < last_step:
                continue
            if history and history[-1].get("step") == step:
                history[-1] = m
            else:
                history.append(m)
                last_step = step
            payload = {
                "status": status,
                "model": meta.get("model", "Ticker"),
                "stage": meta.get("stage"),
                "latest": m,
                "history": history,
                "best_val": best_val,
                "n_params": meta.get("n_params"),
                "step": step,
                "total_steps": meta.get("total_steps"),
                "n_tokens": meta.get("n_tokens"),
                "train_tokens": meta.get("train_tokens"),
                "val_tokens": meta.get("val_tokens"),
                "tokens_seen": m.get("tokens_seen"),
                "tokens_total": meta.get("tokens_total"),
                "tokens_remaining": m.get("tokens_remaining"),
                "grad_clip": meta.get("grad_clip"),
                "git_sha": meta.get("git_sha"),
                "dataset_fingerprint": meta.get("dataset_fingerprint"),
                "tokenizer_fingerprint": meta.get("tokenizer_fingerprint"),
                "samples": samples,
                "gpu": meta.get("gpu"),
                "gpu_count": meta.get("gpu_count"),
            }
            write_payload(payload)
            if status == "done":
                stage_name = str(meta.get("stage") or "")
                print(f"live_sync: done [{stage_name}] at step {step}", flush=True)
                if stage_name.startswith("pretrain"):
                    # Stay connected to pick up pretrain_1024 / Stage 2 SFT automatically.
                    continue
                return True
            if step % 25 == 0:
                tl = m.get("train_loss")
                msg = f"live_sync: step {step}/{meta.get('total_steps')}"
                if tl is not None:
                    msg += f" train_loss {tl:.4f}"
                print(msg, flush=True)
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
    return False


def main():
    while True:
        try:
            if run_once():
                return
        except Exception as e:
            print("live_sync error:", e, flush=True)
        print("live_sync: log stream closed, reconnecting...", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
