"""Bridge live Kaggle training logs to a local metrics.json.

The Kaggle notebook cannot write to this machine. It prints `LIVE_STATUS`,
`LIVE_RUN`, `LIVE_META`, `LIVE_METRIC` and `LIVE_DONE` lines. This script reads
the live Kaggle log stream (`kaggle kernels logs -f`) and rebuilds the same
metrics.json that the dashboard polls on http://localhost:8000/metrics.

Restarts resume from the existing metrics.json: steps already stored are not
replayed, so the dashboard jumps straight to the latest log step instead of
counting up from step 1. Completed stages are archived to history.json once.

Run:  python live_sync.py
Env:  KAGGLE_KERNEL (default hasansalaou/ticker-v0-pretrain)
      LIVE_METRICS_FILE (default metrics.json)
      LIVE_HISTORY_FILE (default dashboard/public/history.json)
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "core"))
from script_utils import DASHBOARD_DIR, ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

from history_store import archive_run, load_archive  # noqa: E402
from telemetry import build_run_payload, sanitize_json, write_json_atomic  # noqa: E402


def _load_local_kaggle_token():
    """Load KAGGLE_API_TOKEN from the git-ignored root .env when unset."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    env_path = os.path.join(_ROOT, ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("KAGGLE_API_TOKEN="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:
                        os.environ["KAGGLE_API_TOKEN"] = value
                    return
    except OSError:
        pass


_load_local_kaggle_token()
KERNEL = os.environ.get("KAGGLE_KERNEL", "hasansalaou/ticker-v0-pretrain")
OUT = os.environ.get("LIVE_METRICS_FILE", "metrics.json")
HISTORY_OUT = os.environ.get("LIVE_HISTORY_FILE") or str(
    DASHBOARD_DIR / "public" / "history.json"
)

STAGE_ORDER = {
    "tokenizer": 0,
    "corpus": 1,
    "pretrain": 2,
    "eval": 3,
    "sft": 4,
    "rl": 5,
    # Legacy stages are retained so old archived live feeds still render.
    "pretrain_512": 2,
    "pretrain_1024": 2,
    "pretrain_cont": 2,
}
FINAL_STAGE_RANK = max(STAGE_ORDER.values())

META_FIELDS = (
    "model",
    "model_version",
    "run_id",
    "stage",
    "n_params",
    "total_steps",
    "n_tokens",
    "train_tokens",
    "val_tokens",
    "tokens_total",
    "grad_clip",
    "git_sha",
    "dataset_fingerprint",
    "tokenizer_fingerprint",
    "gpu",
    "gpu_count",
    "ce_backend",
)

# Flush coalescing: while catching up on an old log, wait for a short quiet
# period or at most MAX_WRITE_DELAY seconds before writing the whole batch.
QUIET_FLUSH_S = 0.25
MAX_WRITE_DELAY_S = 1.0

state = {
    "meta": {},
    "history": [],
    "latest": None,
    "best_val": None,
    "samples": None,
    "status": None,
    "run_id": None,
    "last_completed": None,
}

state_lock = threading.Lock()
write_lock = threading.Lock()
_sync = {
    "dirty": False,
    "first_dirty": 0.0,
    "last_change": 0.0,
    "stop": False,
}


def write_payload(payload):
    write_json_atomic(OUT, payload)


def _reset_live_state(meta=None, status=None):
    state["meta"] = dict(meta or {})
    state["history"] = []
    state["latest"] = None
    state["best_val"] = None
    state["samples"] = None
    state["status"] = status


def load_existing_state():
    """Resume live state from metrics.json so a restart does not replay steps."""
    try:
        with open(OUT, encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return
    if not isinstance(payload, dict):
        return
    raw_history = payload.get("history")
    history = []
    if isinstance(raw_history, list):
        by_step = {}
        for item in raw_history:
            if not isinstance(item, dict):
                continue
            try:
                step = int(item.get("step"))
            except (TypeError, ValueError):
                continue
            # Keep the last record for a step: eval updates replace the train
            # point in the live writer, but older files may contain both.
            by_step[step] = item
        history = [by_step[step] for step in sorted(by_step)]
    meta = {k: payload.get(k) for k in META_FIELDS if payload.get(k) is not None}
    if not meta.get("stage") and not history and not isinstance(payload.get("latest"), dict):
        return
    with state_lock:
        state["meta"] = meta
        state["history"] = history
        state["latest"] = history[-1] if history else payload.get("latest")
        state["best_val"] = payload.get("best_val")
        state["samples"] = payload.get("samples")
        state["status"] = payload.get("status")
        state["run_id"] = payload.get("run_id")
        state["last_completed"] = None


def build_state_payload(status=None):
    meta = state["meta"] or {}
    history = list(state["history"])
    latest = state.get("latest")
    if history:
        latest = history[-1]
        step = latest.get("step")
    else:
        latest = None
        step = meta.get("step")
    if status is None:
        status = state.get("status") or ("training" if history else "preparing")
    return build_run_payload(
        meta, history, state["best_val"], state["samples"],
        latest=latest, status=status, step=step,
    )


def mark_dirty(immediate=False):
    now = time.monotonic()
    with state_lock:
        if not _sync["dirty"]:
            _sync["first_dirty"] = now
        _sync["dirty"] = True
        _sync["last_change"] = now
        if immediate:
            _sync["first_dirty"] = now - 10.0
            _sync["last_change"] = now - 10.0


def _write_snapshot(status=None):
    with write_lock:
        with state_lock:
            payload = build_state_payload(status=status)
        write_payload(payload)
        with state_lock:
            _sync["dirty"] = False


def _writer_loop():
    while True:
        time.sleep(0.1)
        now = time.monotonic()
        with state_lock:
            if _sync["stop"]:
                return
            if not _sync["dirty"]:
                continue
            quiet_enough = (now - _sync["last_change"]) >= QUIET_FLUSH_S
            max_wait = (now - _sync["first_dirty"]) >= MAX_WRITE_DELAY_S
            if not (quiet_enough or max_wait):
                continue
        try:
            _write_snapshot()
        except Exception as e:
            print("live_sync: metrics write failed:", e, flush=True)
            time.sleep(0.5)


def _start_writer():
    with state_lock:
        _sync.update(dirty=False, first_dirty=0.0, last_change=0.0, stop=False)
    t = threading.Thread(target=_writer_loop, daemon=True)
    t.start()
    return t


def _stop_writer(thread):
    with state_lock:
        _sync["stop"] = True
    if thread is not None:
        thread.join(timeout=2.0)
    with state_lock:
        dirty = _sync["dirty"]
    if dirty:
        try:
            _write_snapshot()
        except Exception as e:
            print("live_sync: metrics write failed:", e, flush=True)


def kaggle_cmd():
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    return [sys.executable, "-m", "kaggle"]


def _snapshot_unlocked():
    return {
        "meta": dict(state["meta"]),
        "history": list(state["history"]),
        "latest": state.get("latest"),
        "best_val": state.get("best_val"),
        "samples": state.get("samples"),
    }


def _snapshot_state():
    with state_lock:
        return _snapshot_unlocked()


def archive_current():
    with state_lock:
        meta = dict(state["meta"])
        history = list(state["history"])
        best_val = state["best_val"]
        samples = state["samples"]
    try:
        if history:
            archive_run(HISTORY_OUT, meta, history, best_val, samples)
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


def _stage_rank(stage):
    return STAGE_ORDER.get(stage, 999)


def _is_terminal_stage(stage):
    return _stage_rank(stage) >= FINAL_STAGE_RANK


def _history_group(stage):
    """Stages whose metrics describe one continuous chart.

    Final evaluation is part of the pretraining run rather than a new chart;
    legacy pretraining phase names also belong to the same curve.
    """
    if stage in ("pretrain", "eval", "pretrain_512", "pretrain_1024", "pretrain_cont"):
        return "pretrain"
    return stage or "unknown"


def _is_older_stage(line_stage, current_stage):
    return bool(
        line_stage
        and current_stage
        and _stage_rank(line_stage) < _stage_rank(current_stage)
    )


def _generation_key(model_version=None, run_id=None):
    """Identify a model generation across its pipeline stage run IDs.

    The V0 pipeline uses distinct stage run IDs (``ticker-v0-tokenizer``,
    ``ticker-v0-pretrain-1p2b``), but all share model version ``ticker-v0``.
    Older runs may only have a timestamp-style run id, so use model version
    when available and fall back to the ``ticker-vN`` run-id prefix.
    """
    version = str(model_version or "").strip().lower()
    if version:
        return version
    rid = str(run_id or "").strip().lower()
    if rid.startswith("ticker-v"):
        parts = rid.split("-")
        return "-".join(parts[:2]) if len(parts) >= 2 else rid
    # Arbitrary stage-specific or timestamp run ids are not generation keys;
    # model_version is the authoritative signal when present.
    return "unknown"


def _generation_changed(model_version, run_id):
    current = _generation_key(
        state["meta"].get("model_version"),
        state.get("run_id") or state["meta"].get("run_id"),
    )
    incoming = _generation_key(model_version, run_id)
    return bool(current and incoming and current != incoming)


def _handle_live_run(line):
    try:
        obj = json.loads(line[len("LIVE_RUN "):])
    except Exception:
        return
    if not isinstance(obj, dict):
        return
    rid = obj.get("run_id") or obj.get("id")
    if not rid:
        return
    reset_state = False
    archive_before_reset = False
    with state_lock:
        cur_rid = state.get("run_id") or state["meta"].get("run_id")
        cur_stage = state["meta"].get("stage")
        line_stage = obj.get("stage")
        generation_changed = _generation_changed(obj.get("model_version"), rid)
        if _is_older_stage(line_stage, cur_stage) and not generation_changed:
            # Replayed log prefix from an earlier stage in this same model
            # generation; never let it wipe/downgrade the current curve.
            return
        group_changed = bool(
            line_stage
            and cur_stage
            and _history_group(line_stage) != _history_group(cur_stage)
        )
        rid_changed = bool(cur_rid and rid != cur_rid)
        same_stage = bool(line_stage and line_stage == cur_stage)
        has_history = bool(state["history"])
        completed = state.get("status") == "done" and has_history
        # A new model generation or chart group starts fresh. A new run id for
        # the *same* stage also starts fresh only when there is no partial
        # curve to preserve or the prior run was completed. Resumed Kaggle
        # sessions keep the same run id; this additionally protects against a
        # changed notebook/session id during an interrupted run.
        reset_state = generation_changed or group_changed or (
            rid_changed and same_stage and (not has_history or completed)
        )
        archive_before_reset = reset_state and (completed or (generation_changed and has_history))
    if archive_before_reset:
        archive_current()
    with state_lock:
        if reset_state:
            _reset_live_state({}, status="preparing")
        state["run_id"] = rid
        meta = dict(state["meta"])
        for k in ("model", "model_version", "git_sha", "dataset_fingerprint"):
            if obj.get(k) is not None:
                meta[k] = obj[k]
        line_stage = obj.get("stage")
        cur_stage = meta.get("stage")
        if line_stage and (
            reset_state
            or not cur_stage
            or _stage_rank(line_stage) >= _stage_rank(cur_stage)
        ):
            meta["stage"] = line_stage
        meta["run_id"] = rid
        meta.setdefault("model", obj.get("model") or "Ticker")
        state["meta"] = meta
    mark_dirty(immediate=True)


def _handle_live_status(s):
    if not isinstance(s, dict):
        return
    reset_state = False
    archive_before_reset = False
    with state_lock:
        cur_stage = state["meta"].get("stage")
        s_stage = s.get("stage")
        incoming_rid = s.get("run_id")
        generation_changed = _generation_changed(s.get("model_version"), incoming_rid)
        if _is_older_stage(s_stage, cur_stage) and not generation_changed:
            return  # replayed earlier stage in the same model generation
        cur_rid = state.get("run_id") or state["meta"].get("run_id")
        group_changed = bool(
            s_stage
            and cur_stage
            and _history_group(s_stage) != _history_group(cur_stage)
        )
        rid_changed = bool(incoming_rid and incoming_rid != cur_rid)
        same_stage = bool(s_stage and s_stage == cur_stage)
        has_history = bool(state["history"])
        completed = state.get("status") == "done" and has_history
        reset_state = generation_changed or group_changed or (
            rid_changed and same_stage and (not has_history or completed)
        )
        archive_before_reset = reset_state and (completed or (generation_changed and has_history))
    if archive_before_reset:
        archive_current()
    with state_lock:
        incoming_rid = s.get("run_id")
        if reset_state:
            _reset_live_state({}, status=s.get("status", "preparing"))
        if incoming_rid:
            state["run_id"] = incoming_rid
        meta = dict(state["meta"])
        if s.get("model"):
            meta["model"] = s["model"]
        if s.get("model_version"):
            meta["model_version"] = s["model_version"]
        if state.get("run_id"):
            meta["run_id"] = state["run_id"]
        cur_stage = meta.get("stage")
        if s_stage and (
            reset_state
            or not cur_stage
            or _stage_rank(s_stage) >= _stage_rank(cur_stage)
        ):
            meta["stage"] = s_stage
        meta.setdefault("model", "Ticker")
        state["meta"] = meta

        incoming_status = s.get("status", "preparing")
        current_status = state.get("status")
        # A replayed "preparing" line must not downgrade an in-progress or
        # completed curve. Explicit training/error/done statuses are allowed to
        # update even when history exists (for example final evaluation).
        if (
            incoming_status == "preparing"
            and state["history"]
            and current_status in ("training", "done", "error", "data_ready")
        ):
            pass
        else:
            state["status"] = incoming_status
    mark_dirty(immediate=True)


def _handle_live_meta(new_meta):
    if not isinstance(new_meta, dict):
        return False
    rid = new_meta.get("run_id")
    new_meta = dict(new_meta)
    reset_state = False
    archive_before_reset = False
    with state_lock:
        cur_rid = state.get("run_id") or state["meta"].get("run_id")
        cur_stage = state["meta"].get("stage")
        new_stage = new_meta.get("stage")
        generation_changed = _generation_changed(new_meta.get("model_version"), rid)
        if _is_older_stage(new_stage, cur_stage) and not generation_changed:
            # Replayed earlier stage from the same model generation; caller
            # skips its metrics.
            return False
        group_changed = bool(
            new_stage
            and cur_stage
            and _history_group(new_stage) != _history_group(cur_stage)
        )
        rid_changed = bool(rid and cur_rid and rid != cur_rid)
        same_stage = bool(new_stage and new_stage == cur_stage)
        has_history = bool(state["history"])
        completed = state.get("status") == "done" and has_history
        reset_state = generation_changed or group_changed or (
            rid_changed and same_stage and (not has_history or completed)
        )
        archive_before_reset = reset_state and (completed or (generation_changed and has_history))
        if reset_state and has_history:
            state["last_completed"] = _snapshot_state_locked()
    if archive_before_reset:
        archive_current()
    if rid:
        new_meta["run_id"] = rid
    with state_lock:
        if reset_state:
            _reset_live_state(dict(new_meta), status="preparing")
            if rid:
                state["run_id"] = rid
        else:
            if rid:
                state["run_id"] = rid
            merged = dict(state["meta"])
            merged.update({k: v for k, v in new_meta.items() if v is not None})
            if rid:
                merged["run_id"] = rid
            # Never let a replayed/older metadata object move the stage
            # backwards; same-rank companion stages may update metadata.
            cur_stage = merged.get("stage")
            if new_stage and (
                not cur_stage
                or _stage_rank(new_stage) >= _stage_rank(cur_stage)
            ):
                merged["stage"] = new_stage
            state["meta"] = merged
    mark_dirty(immediate=True)
    return True


def _snapshot_state_locked():
    return _snapshot_unlocked()


def _handle_metric(line, is_done, skip_stage, allow_rewind=False):
    if skip_stage is not None:
        return False
    try:
        m = json.loads(line.split(" ", 1)[1])
    except Exception:
        return False
    if not isinstance(m, dict):
        return False
    m = sanitize_json(m)
    bv = m.pop("best_val", None)
    new_samples = m.pop("samples", None)
    try:
        step = int(m.get("step", 0))
    except (TypeError, ValueError):
        return False
    status = "done" if is_done else "training"

    with state_lock:
        stage = state["meta"].get("stage")
        history = state["history"]
        last_step = int(history[-1].get("step", 0)) if history else 0
        if step < last_step:
            if not allow_rewind:
                return False
            # A resumed kernel replays from its checkpoint step, which can be
            # behind steps stored by the previous session. Drop the replaced
            # tail and rebuild forward from this stream instead of stalling.
            history[:] = [
                h for h in history if int(h.get("step", 0)) < step
            ]
            state["latest"] = history[-1] if history else None
            state["best_val"] = None
            last_step = int(history[-1].get("step", 0)) if history else 0
        if bv is not None:
            state["best_val"] = bv
        if new_samples is not None:
            state["samples"] = new_samples
        replay_done = False
        if step == last_step and history:
            same = history[-1] == m
            was_done = state.get("status") == "done"
            replay_done = same and was_done
            history[-1] = m
            state["latest"] = m
            if is_done:
                state["status"] = "done"
                dirty = not replay_done
            else:
                dirty = False
            new_done = is_done
        else:
            history.append(m)
            state["latest"] = m
            state["status"] = status
            dirty = True
            new_done = is_done
        terminal = _is_terminal_stage(stage)
    if new_done:
        archive_current()
        _write_snapshot(status="done")
        if not replay_done:
            print(f"live_sync: done [{stage}] at step {step}", flush=True)
        return terminal
    if dirty:
        mark_dirty(immediate=False)
        if step % 25 == 0:
            tl = m.get("train_loss")
            msg = f"live_sync: step {step}/{state['meta'].get('total_steps')}"
            if tl is not None:
                msg += f" train_loss {tl:.4f}"
            print(msg, flush=True)
    return False


def run_once():
    thread = _start_writer()
    skip_stage = None
    rewind_pending = True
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
            if line.startswith("LIVE_RUN "):
                _handle_live_run(line)
                continue
            if line.startswith("LIVE_STATUS "):
                try:
                    s = json.loads(line[len("LIVE_STATUS "):])
                except Exception:
                    continue
                _handle_live_status(s)
                continue
            if line.startswith("LIVE_META "):
                try:
                    new_meta = json.loads(line[len("LIVE_META "):])
                except Exception:
                    continue
                if _handle_live_meta(new_meta):
                    skip_stage = None
                else:
                    skip_stage = (new_meta or {}).get("stage") if isinstance(new_meta, dict) else None
                continue
            if not (line.startswith("LIVE_METRIC ") or line.startswith("LIVE_DONE ")):
                continue
            is_done = line.startswith("LIVE_DONE ")
            handled = _handle_metric(
                line, is_done, skip_stage, allow_rewind=rewind_pending
            )
            if skip_stage is None:
                rewind_pending = False
            if handled:
                return True
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
        _stop_writer(thread)
    return False


def _last_archived_earlier_stage(cur_stage):
    try:
        archive = load_archive(HISTORY_OUT)
    except Exception:
        return None
    cur_rank = _stage_rank(cur_stage)
    best = None
    for run in archive.get("runs", []):
        if not isinstance(run, dict):
            continue
        if _stage_rank(run.get("stage")) < cur_rank:
            if best is None or (run.get("archived_at") or "") >= (best.get("archived_at") or ""):
                best = run
    if not best:
        return None
    meta = {k: best.get(k) for k in META_FIELDS if best.get(k) is not None}
    history = best.get("history") or []
    return {
        "meta": meta,
        "history": list(history),
        "latest": best.get("latest"),
        "best_val": best.get("best_val"),
        "samples": best.get("samples"),
    }


def finalize_for_kernel(ks):
    status = "error" if ks == "ERROR" else "done"
    with state_lock:
        cur_hist = list(state["history"])
        cur_meta = dict(state["meta"])
        cur_step = cur_hist[-1].get("step") if cur_hist else None
        cur_total = cur_meta.get("total_steps")
        incomplete = cur_step is not None and cur_total is not None and cur_step < cur_total
        last_completed = state.get("last_completed")
        use = {
            "meta": cur_meta,
            "history": cur_hist,
            "latest": state.get("latest"),
            "best_val": state.get("best_val"),
            "samples": state.get("samples"),
        }
        cur_is_complete = bool(cur_hist) and not incomplete
    if status == "done" and cur_is_complete:
        archive_current()
    if incomplete and not cur_hist:
        # Only fall back to an earlier completed stage when the current
        # stage produced no metrics at all. A partial run keeps its own
        # history so a resumed kernel can continue from it.
        if last_completed:
            use = last_completed
        else:
            prev = _last_archived_earlier_stage(cur_meta.get("stage"))
            if prev:
                use = prev
    use_history = use["history"]
    latest = use_history[-1] if use_history else use.get("latest")
    payload_status = status
    if use is not None and use["meta"] != cur_meta and ks == "ERROR":
        # Showing the last completed stage instead of an incomplete one.
        payload_status = "done"
    payload = build_run_payload(
        use["meta"], use_history, use["best_val"], use["samples"],
        latest=latest, status=payload_status,
        step=(latest.get("step") if isinstance(latest, dict) else use["meta"].get("step")),
    )
    with write_lock:
        write_payload(payload)
    print(
        f"live_sync: kernel status {ks}; marked {payload['status']} "
        f"(stage={payload['stage']} step={payload['step']})",
        flush=True,
    )


def wait_for_new_run(poll_interval=30.0):
    """Stay alive after the final stage so systemd does not restart and replay."""
    print("live_sync: final state saved; waiting for a new Kaggle run", flush=True)
    while True:
        time.sleep(poll_interval)
        ks = kernel_status()
        if ks in ("RUNNING", "QUEUED"):
            print(f"live_sync: kernel status {ks}; resuming log stream", flush=True)
            return


def main():
    load_existing_state()
    while True:
        try:
            if run_once():
                wait_for_new_run()
                continue
        except Exception as e:
            print("live_sync error:", e, flush=True)

        ks = kernel_status()
        if ks and ks not in ("RUNNING", "QUEUED"):
            finalize_for_kernel(ks)
            wait_for_new_run()
            continue

        if ks is None:
            print("live_sync: kernel status unavailable, reconnecting...", flush=True)
        else:
            print("live_sync: log stream closed, reconnecting...", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
