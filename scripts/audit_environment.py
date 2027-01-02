"""Stage 1 environment / hardware audit. Safe on CPU and on Kaggle T4 x2."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover - diagnostic
        return f"unavailable: {exc}"


def _library_versions() -> dict:
    versions = {}
    for name in ("torch", "tokenizers", "datasets", "numpy", "safetensors", "yaml", "langdetect"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            versions[name] = f"missing: {exc}"
    return versions


def _ddp_check(backend: str, timeout_s: int = 120) -> dict:
    """Run a tiny 2-rank all_reduce via a helper script if >=2 GPUs are visible."""
    helper = r"""
import json, os, socket, sys, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
dev = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
x = torch.ones(4, device=dev) * (rank + 1)
dist.all_reduce(x)
if rank == 0:
    print("ALL_REDUCE", x.tolist())
    print("WORLD", world)
dist.destroy_process_group()
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ddp_check.py"
        p.write_text(helper, encoding="utf-8")
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node=2", str(p),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            ok = proc.returncode == 0 and "ALL_REDUCE [6.0, 6.0, 6.0, 6.0]" in proc.stdout
            return {"ok": ok, "returncode": proc.returncode,
                    "stdout_tail": proc.stdout[-1000:], "stderr_tail": proc.stderr[-1000:]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "audit"))
    ap.add_argument("--expect-gpus", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader"]),
        "nvcc": _run(["nvcc", "--version"]),
        "libraries": _library_versions(),
        "devices": [],
        "cuda_tensor_test": False,
        "ddp": {"ok": False},
    }
    try:
        import torch
        report["torch_cuda_version"] = torch.version.cuda
        report["torch_cudnn_version"] = torch.backends.cudnn.version()
        report["nccl_available"] = torch.distributed.is_nccl_available()
        report["cuda_available"] = torch.cuda.is_available()
        report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        for i in range(report["device_count"]):
            p = torch.cuda.get_device_properties(i)
            report["devices"].append({
                "index": i, "name": p.name, "major": p.major, "minor": p.minor,
                "total_memory_bytes": p.total_memory,
                "total_memory_gib": round(p.total_memory / 1024**3, 2),
                "multi_processor_count": p.multi_processor_count,
            })
        if report["device_count"]:
            a = torch.ones(4, device="cuda:0", dtype=torch.float16)
            report["cuda_tensor_test"] = bool((a * 2).sum().item() == 8.0)
        if report["device_count"] >= 2:
            report["ddp"] = _ddp_check("nccl")
        else:
            report["ddp"] = {"ok": False, "skipped": f"only {report['device_count']} visible GPU(s)"}
    except Exception as exc:
        report["torch_error"] = repr(exc)

    path = out_dir / "environment_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"WROTE {path}")
    if args.expect_gpus and report.get("device_count", 0) < args.expect_gpus:
        print(f"ERROR: expected {args.expect_gpus} GPUs, found {report.get('device_count', 0)}")
        return 2
    if args.expect_gpus and not report.get("ddp", {}).get("ok"):
        print("ERROR: two-rank DDP check failed")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
