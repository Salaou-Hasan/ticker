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
STAGE_ORDER = {"pretrain_512": 0, "pretrain_1024": 1, "sft": 2}


def kaggle_cmd():
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    return [sys.executable, "-m", "kaggle"]


def kernel_status():
    try:
        p = subprocess.run(
            kaggle_cmd() + ["kernels", "status", KERNEL],
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (p.stdout or "") + (p.stderr or "")
        for token in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            if token in out.upper():
                return token
    except Exception:
        pass
    return None


def run_once():
    meta = state["meta"]
    history = state["history"]
    best_val = state["best_val"]
    samples = state["samples"]
    last_step = history[-1].get("step", 0) if history else 0
    last_stage = meta.get("stage")
    skip_stage = None  # ignore replayed earlier-stage lines after a log-stream reconnect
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
                    new_stage = new_meta.get("stage")
                    if new_stage and last_stage and new_stage != last_stage:
                        new_rank = STAGE_ORDER.get(new_stage, 999)
                        last_rank = STAGE_ORDER.get(last_stage, 999)
                        if new_rank > last_rank:
                            # Forward stage transition (e.g. pretrain_512 -> pretrain_1024).
                            history = []
                            last_step = 0
                            best_val = None
                            samples = None
                            meta = new_meta
                            last_stage = new_stage
                            skip_stage = None
                            state["meta"] = meta
                            state["history"] = history
                            state["best_val"] = best_val
                            state["samples"] = samples
                        else:
                            # Replayed earlier stage from a restarted log stream; skip it.
                            skip_stage = new_stage
                    else:
                        meta = new_meta
                        last_stage = new_stage or last_stage
                        if new_stage == last_stage:
                            skip_stage = None
                        state["meta"] = meta
                except Exception:
                    pass
                continue
            if not (line.startswith("LIVE_METRIC ") or line.startswith("LIVE_DONE ")):
                continue
            if skip_stage is not None:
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

        ks = kernel_status()
        if ks and ks not in ("RUNNING", "QUEUED"):
            # Kernel is no longer running; don't keep replaying the log stream.
            payload = {
                "status": "error" if ks == "ERROR" else "done",
                "model": state["meta"].get("model", "Ticker"),
                "stage": state["meta"].get("stage"),
                "latest": state["history"][-1] if state["history"] else None,
                "history": state["history"],
                "best_val": state["best_val"],
                "n_params": state["meta"].get("n_params"),
                "step": (state["history"][-1].get("step") if state["history"] else state["meta"].get("step")),
                "total_steps": state["meta"].get("total_steps"),
                "n_tokens": state["meta"].get("n_tokens"),
                "train_tokens": state["meta"].get("train_tokens"),
                "val_tokens": state["meta"].get("val_tokens"),
                "tokens_seen": (state["history"][-1].get("tokens_seen") if state["history"] else None),
                "tokens_total": state["meta"].get("tokens_total"),
                "tokens_remaining": (state["history"][-1].get("tokens_remaining") if state["history"] else None),
                "grad_clip": state["meta"].get("grad_clip"),
                "git_sha": state["meta"].get("git_sha"),
                "dataset_fingerprint": state["meta"].get("dataset_fingerprint"),
                "tokenizer_fingerprint": state["meta"].get("tokenizer_fingerprint"),
                "samples": state["samples"],
                "gpu": state["meta"].get("gpu"),
                "gpu_count": state["meta"].get("gpu_count"),
            }
            write_payload(payload)
            print(f"live_sync: kernel status {ks}; marked {payload['status']}", flush=True)
            return

        print("live_sync: log stream closed, reconnecting...", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
