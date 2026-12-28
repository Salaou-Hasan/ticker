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

from history_store import archive_run

KERNEL = os.environ.get("KAGGLE_KERNEL", "witherunin/chatbot-from-scratch-kaggle")
OUT = os.environ.get("LIVE_METRICS_FILE", "metrics.json")
HISTORY_OUT = os.environ.get("LIVE_HISTORY_FILE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dashboard", "public", "history.json"
)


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


state = {"meta": {}, "history": [], "best_val": None, "samples": None, "last_completed": None}
STAGE_ORDER = {"pretrain_512": 0, "pretrain_1024": 1, "pretrain_cont": 2, "sft": 3}


def kaggle_cmd():
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    return [sys.executable, "-m", "kaggle"]


def archive_current(meta, history, best_val, samples):
    try:
        if history:
            archive_run(HISTORY_OUT, meta, list(history), best_val, samples)
    except Exception as e:
        print("live_sync: history archive failed:", e, flush=True)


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
            if line.startswith("LIVE_STATUS "):
                try:
                    s = json.loads(line[len("LIVE_STATUS "):])
                except Exception:
                    continue
                if not isinstance(s, dict) or history:
                    continue
                new_stage = s.get("stage")
                if new_stage and last_stage and new_stage != last_stage:
                    continue
                if s.get("model"):
                    meta = dict(meta)
                    meta["model"] = s.get("model")
                if s.get("model_version"):
                    meta = dict(meta)
                    meta["model_version"] = s.get("model_version")
                if new_stage:
                    meta = dict(meta)
                    meta["stage"] = new_stage
                    last_stage = new_stage
                state["meta"] = meta
                payload = {
                    "status": s.get("status", "preparing"),
                    "model": meta.get("model", "Ticker"),
                    "model_version": meta.get("model_version"),
                    "stage": meta.get("stage"),
                    "latest": None,
                    "history": [],
                    "best_val": None,
                    "samples": None,
                }
                write_payload(payload)
                continue
            if line.startswith("LIVE_META "):
                try:
                    new_meta = json.loads(line[len("LIVE_META "):])
                    new_stage = new_meta.get("stage")
                    if new_stage and last_stage and new_stage != last_stage:
                        new_rank = STAGE_ORDER.get(new_stage, 999)
                        last_rank = STAGE_ORDER.get(last_stage, 999)
                        if new_rank > last_rank:
                            # Forward stage transition (e.g. pretrain_512 -> pretrain_1024).
                            if history:
                                state["last_completed"] = {
                                    "meta": dict(meta),
                                    "history": list(history),
                                    "best_val": best_val,
                                    "samples": samples,
                                }
                                archive_current(meta, history, best_val, samples)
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
                "model_version": meta.get("model_version"),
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
                archive_current(meta, history, best_val, samples)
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
            # If the current stage is incomplete but a previous stage completed,
            # show the last completed stage metrics (end-of-session result).
            use = state
            status = "error" if ks == "ERROR" else "done"
            cur_hist = state["history"]
            cur_meta = state["meta"]
            cur_step = cur_hist[-1].get("step") if cur_hist else None
            cur_total = cur_meta.get("total_steps")
            incomplete = cur_step is not None and cur_total is not None and cur_step < cur_total
            if incomplete and state.get("last_completed"):
                use = state["last_completed"]
                # keep status as error to signal the run ended abnormally
            payload = {
                "status": "done" if (use is state.get("last_completed") and ks == "ERROR") else status,
                "model": use["meta"].get("model", "Ticker"),
                "model_version": use["meta"].get("model_version"),
                "stage": use["meta"].get("stage"),
                "latest": use["history"][-1] if use["history"] else None,
                "history": use["history"],
                "best_val": use["best_val"],
                "n_params": use["meta"].get("n_params"),
                "step": (use["history"][-1].get("step") if use["history"] else use["meta"].get("step")),
                "total_steps": use["meta"].get("total_steps"),
                "n_tokens": use["meta"].get("n_tokens"),
                "train_tokens": use["meta"].get("train_tokens"),
                "val_tokens": use["meta"].get("val_tokens"),
                "tokens_seen": (use["history"][-1].get("tokens_seen") if use["history"] else None),
                "tokens_total": use["meta"].get("tokens_total"),
                "tokens_remaining": (use["history"][-1].get("tokens_remaining") if use["history"] else None),
                "grad_clip": use["meta"].get("grad_clip"),
                "git_sha": use["meta"].get("git_sha"),
                "dataset_fingerprint": use["meta"].get("dataset_fingerprint"),
                "tokenizer_fingerprint": use["meta"].get("tokenizer_fingerprint"),
                "samples": use["samples"],
                "gpu": use["meta"].get("gpu"),
                "gpu_count": use["meta"].get("gpu_count"),
            }
            write_payload(payload)
            print(f"live_sync: kernel status {ks}; marked {payload['status']} (stage={payload['stage']} step={payload['step']})", flush=True)
            return

        print("live_sync: log stream closed, reconnecting...", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
