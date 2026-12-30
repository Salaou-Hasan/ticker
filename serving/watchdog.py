"""Watchdog for the Ticker metrics API and Kaggle live log sync.

Run on the server as a systemd user service (scripts/ticker-watchdog.service):
    python3 watchdog.py

It checks the local API health and the live sync service, and restarts a
service when it is down, returns errors, or stops making progress while
training status is "training".
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
try:
    from script_utils import ensure_repo_on_path
    ensure_repo_on_path()
except Exception:
    # Watchdog remains usable for process/HTTP checks even if optional path
    # helpers are unavailable.
    pass

API_HOST = os.environ.get("WATCHDOG_API_HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
API_UNIT = os.environ.get("WATCHDOG_API_UNIT", "ticker-api.service")
SYNC_UNIT = os.environ.get("WATCHDOG_SYNC_UNIT", "ticker-live-sync.service")
ALLOWED_UNITS = {"ticker-api.service", "ticker-live-sync.service"}
METRICS_FILE = os.environ.get("LIVE_METRICS_FILE", os.path.join(ROOT, "metrics.json"))


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " watchdog: " + msg, flush=True)


def systemctl(*args):
    for a in args:
        if isinstance(a, str) and a.endswith(".service") and a not in ALLOWED_UNITS:
            log(f"refusing unexpected unit: {a}")
            return None
    try:
        return subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as e:
        log(f"systemctl {' '.join(args)} failed: {e}")
        return None


def is_active(unit):
    proc = systemctl("is-active", "--quiet", unit)
    return bool(proc and proc.returncode == 0)


def restart_unit(unit):
    log(f"restarting {unit}")
    systemctl("restart", unit)


def start_unit(unit):
    log(f"starting {unit}")
    systemctl("start", unit)


def http_json(path, timeout=3.0):
    url = f"http://{API_HOST}:{PORT}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from {path}")
        return json.loads(resp.read().decode("utf-8"))


def check_api():
    try:
        health = http_json("/health")
        if not isinstance(health, dict) or not health.get("ok"):
            return False
        metrics = http_json("/metrics?since=999999999")
        if not isinstance(metrics, dict) or "status" not in metrics:
            return False
        history = http_json("/history")
        if not isinstance(history, dict) or not isinstance(history.get("runs"), list):
            return False
        return True
    except Exception:
        return False


def metrics_progress():
    """Return (age_seconds, status, stage) or (None, None, None)."""
    try:
        st = os.stat(METRICS_FILE)
        age = max(0.0, time.time() - st.st_mtime)
        with open(METRICS_FILE, encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return None, None, None
        return age, payload.get("status"), payload.get("stage")
    except Exception:
        return None, None, None


def run(once=False, interval=15.0, stale_training=900.0, fail_threshold=2):
    api_failures = 0
    last_sync_restart = 0.0
    missing_since = None

    while True:
        if check_api():
            api_failures = 0
        else:
            api_failures += 1
            log(f"api health check failed ({api_failures}/{fail_threshold})")
            if api_failures >= fail_threshold:
                restart_unit(API_UNIT)
                api_failures = 0
                if once:
                    time.sleep(2)

        if not is_active(SYNC_UNIT):
            start_unit(SYNC_UNIT)
            last_sync_restart = time.time()
        else:
            age, status, stage = metrics_progress()
            now = time.time()
            if age is None:
                if missing_since is None:
                    missing_since = now
                elif now - missing_since > 120 and now - last_sync_restart > 120:
                    log("metrics.json missing or unreadable; restarting live sync")
                    restart_unit(SYNC_UNIT)
                    last_sync_restart = now
            else:
                missing_since = None
                if (
                    status == "training"
                    and age > stale_training
                    and now - last_sync_restart > stale_training
                ):
                    log(f"live sync stalled at {stage} for {age:.0f}s; restarting it")
                    restart_unit(SYNC_UNIT)
                    last_sync_restart = now

        if once:
            return 0
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--stale-training", type=float, default=900.0)
    ap.add_argument("--fail-threshold", type=int, default=2)
    args = ap.parse_args()
    try:
        return run(
            once=args.once,
            interval=args.interval,
            stale_training=args.stale_training,
            fail_threshold=args.fail_threshold,
        )
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
