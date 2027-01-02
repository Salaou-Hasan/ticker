"""Build and push a Kaggle kernel, optionally wait for completion and fetch outputs."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_bundle import build_kernel


def _load_env_token() -> None:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("KAGGLE_API_TOKEN="):
            os.environ["KAGGLE_API_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return


def _run(cmd: list[str], check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, check=check, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--cmd", nargs=argparse.REMAINDER, required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--kernel-source", action="append", default=[])
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--timeout-min", type=int, default=20)
    args = ap.parse_args()
    _load_env_token()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    stage = build_kernel(
        args.name, args.title, cmd, enable_gpu=not args.cpu,
        dataset_sources=args.dataset, kernel_sources=args.kernel_source,
    )
    print("STAGED", stage)
    _run(["kaggle", "kernels", "push", "-p", str(stage)])
    if args.wait:
        deadline = time.time() + args.timeout_min * 60
        while time.time() < deadline:
            time.sleep(20)
            status = subprocess.run(
                ["kaggle", "kernels", "status", args.name], capture_output=True, text=True
            )
            out = (status.stdout + status.stderr).strip()
            print(out, flush=True)
            if "complete" in out.lower() or "error" in out.lower() or "cancel" in out.lower():
                logs = subprocess.run(["kaggle", "kernels", "output", args.name], text=True, capture_output=True)
                print(logs.stdout[-8000:])
                if logs.stderr:
                    print(logs.stderr[-2000:])
                return 0 if "complete" in out.lower() else 1
        print("TIMEOUT waiting for kernel")
        return 124
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
