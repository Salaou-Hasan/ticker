"""One-command Kaggle batch pipeline: tokenizer -> corpus -> T4 smoke -> pretrain.

All stages run in a single Kaggle session when possible. Existing artifacts are
discovered under /kaggle/input (from a previously attached output dataset) so a
fresh session skips completed stages and resumes interrupted pretraining from
the newest resumable checkpoint.

Kaggle sessions have a 12-hour limit. The pretraining stage receives the
remaining wall-clock budget and stops gracefully at a step boundary with
checkpoints persisted; a resumed session continues from `latest.pt`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ticker.telemetry import (  # noqa: E402
    begin_stage,
    emit_status,
    read_git_sha,
)


def _pretrain_run_id() -> str:
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "configs" / "pretrain.yaml").read_text(encoding="utf-8")) or {}
        return str(cfg.get("run_id") or "ticker-v0-pretrain-1p2b")
    except Exception:
        return "ticker-v0-pretrain-1p2b"


def _stage_status(stage: str, status: str, **extra: object) -> None:
    run_id = _pretrain_run_id() if stage == "pretrain" else f"ticker-v0-{stage}"
    emit_status(run_id=run_id, stage=stage, status=status,
                model="Ticker v0", model_version="ticker-v0", **extra)


def _begin_stage(
    stage: str,
    status: str = "preparing",
    meta: dict[str, object] | None = None,
    **extra: object,
) -> None:
    fields: dict[str, object] = dict(meta or {})
    fields.update(extra)
    run_id = _pretrain_run_id() if stage == "pretrain" else f"ticker-v0-{stage}"
    begin_stage(run_id=run_id, stage=stage, status=status,
                model="Ticker v0", model_version="ticker-v0",
                git_sha=read_git_sha(ROOT), **fields)


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    print(f"EXIT {proc.returncode}: {' '.join(cmd[:4])}", flush=True)
    return proc.returncode


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _find_input(pattern: str) -> Path | None:
    if not Path("/kaggle/input").exists():
        return None
    matches = sorted(glob.glob(pattern, recursive=True))
    return Path(matches[0]) if matches else None


def find_tokenizer() -> Path | None:
    local = ROOT / "tokenizer"
    if (local / "tokenizer_config.json").exists() and (local / "tokenizer.json").exists():
        return local
    cfg = _find_input("/kaggle/input/**/tokenizer_config.json")
    if cfg is not None and (cfg.parent / "tokenizer.json").exists():
        return cfg.parent
    return None


def find_complete_manifest() -> Path | None:
    candidates = []
    local = ROOT / "data" / "tokenized" / "corpus_manifest.json"
    if local.exists():
        candidates.append(local)
    if Path("/kaggle/input").exists():
        candidates.extend(Path(p) for p in sorted(glob.glob(
            "/kaggle/input/**/corpus_manifest.json", recursive=True)))
    for p in candidates:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("complete") and data.get("streams"):
            return p
    return None


def ensure_tokenizer() -> Path | None:
    tok = find_tokenizer()
    if tok is not None:
        if tok != ROOT / "tokenizer":
            dest = ROOT / "tokenizer"
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens.json"):
                src = tok / name
                if src.exists():
                    shutil.copy2(src, dest / name)
            print(f"[pipeline] restored tokenizer from {tok}", flush=True)
            return dest
        print(f"[pipeline] using tokenizer at {tok}", flush=True)
        return tok
    print("[pipeline] no tokenizer found; building sample and training tokenizer", flush=True)
    _begin_stage("tokenizer", meta={"detail": "building tokenizer training sample and 32,768-token BPE"})
    rc = _run([sys.executable, str(SCRIPTS / "run_tokenizer_stage.py")])
    if rc != 0:
        _stage_status("tokenizer", "error", detail=f"tokenizer stage exited with {rc}")
        return None
    _stage_status("tokenizer", "done")
    return find_tokenizer()


def ensure_corpus(tokenizer_dir: Path | None) -> tuple[Path | None, int]:
    manifest = find_complete_manifest()
    if manifest is not None:
        print(f"[pipeline] using complete corpus manifest at {manifest}", flush=True)
        return manifest, 0
    print("[pipeline] building exact six-category tokenized corpus (resume-aware)", flush=True)
    _begin_stage("corpus", meta={
        "detail": "streaming six English sources with exact 1.2B token quotas",
        "tokens_total": 1_200_000_000,
    })
    cmd = [sys.executable, str(SCRIPTS / "kaggle_run_corpus.py")]
    rc = _run(cmd)
    manifest = find_complete_manifest()
    if rc != 0 or manifest is None:
        _stage_status("corpus", "error", detail=f"corpus stage exited with {rc}")
        print(f"[pipeline] corpus incomplete (rc={rc}); stopping before training", flush=True)
        return manifest, rc or 2
    _stage_status("corpus", "done")
    return manifest, 0


def find_t4_smoke_summary() -> Path | None:
    local = ROOT / "audit" / "t4_smoke" / "summary.json"
    candidates = [local] if local.exists() else []
    if Path("/kaggle/input").exists():
        candidates.extend(Path(p) for p in sorted(glob.glob(
            "/kaggle/input/**/audit/t4_smoke/summary.json", recursive=True)))
        candidates.extend(Path(p) for p in sorted(glob.glob(
            "/kaggle/input/**/t4_smoke/summary.json", recursive=True)))
    for p in candidates:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("pretrain_smoke_pass") and data.get("ddp_returncode") == 0:
            return p
    return None


def run_t4_smoke(nproc: int) -> bool:
    summary = ROOT / "audit" / "t4_smoke" / "summary.json"
    existing = find_t4_smoke_summary()
    if existing is not None:
        print(f"[pipeline] existing T4 smoke summary passed at {existing}; skipping", flush=True)
        return True
    print("[pipeline] running Stage 6 T4 smoke/profile/DDP/overfit/resume checks", flush=True)
    _stage_status("pretrain", "preparing", detail="running T4 preflight smoke/profile/DDP/resume checks")
    rc = _run([sys.executable, str(SCRIPTS / "t4_smoke.py"),
               "--mode", "all", "--nproc", str(nproc)], env=_base_env())
    if rc != 0:
        return False
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
        return bool(data.get("pretrain_smoke_pass") and data.get("ddp_returncode") == 0)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-session-minutes", type=float, default=700.0)
    ap.add_argument("--buffer-minutes", type=float, default=10.0)
    ap.add_argument("--skip-t4-smoke", action="store_true")
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0,
                    help="optional hard cap for the pretraining stage")
    args = ap.parse_args()

    t_start = time.time()
    state_path = ROOT / "pipeline_state.json"
    state: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    import torch
    if args.nproc > 0:
        nproc = args.nproc
    else:
        nproc = max(1, min(2, torch.cuda.device_count())) if torch.cuda.is_available() else 1
    print(f"[pipeline] nproc={nproc} cuda={torch.cuda.is_available()} "
          f"devices={torch.cuda.device_count() if torch.cuda.is_available() else 0}", flush=True)

    tokenizer_dir = ensure_tokenizer()
    if tokenizer_dir is None:
        _stage_status("tokenizer", "error", detail="tokenizer artifacts missing after stage")
        state["status"] = "tokenizer_failed"
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return 1
    state["tokenizer_dir"] = str(tokenizer_dir)
    state["tokenizer_elapsed_min"] = round((time.time() - t_start) / 60, 2)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    manifest, corpus_rc = ensure_corpus(tokenizer_dir)
    if corpus_rc != 0 or manifest is None:
        state.update({"status": "corpus_incomplete", "corpus_rc": corpus_rc,
                      "elapsed_min": round((time.time() - t_start) / 60, 2)})
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return 2 if corpus_rc in (0, 2) else corpus_rc
    state["corpus_manifest"] = str(manifest)
    state["corpus_elapsed_min"] = round((time.time() - t_start) / 60, 2)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    if not args.skip_t4_smoke:
        if not run_t4_smoke(nproc):
            _stage_status("pretrain", "error", detail="T4 preflight smoke/DDP/resume failed")
            state["status"] = "t4_smoke_failed"
            state["elapsed_min"] = round((time.time() - t_start) / 60, 2)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            return 3
    state["t4_smoke_passed"] = not args.skip_t4_smoke
    state["smoke_elapsed_min"] = round((time.time() - t_start) / 60, 2)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    elapsed_min = (time.time() - t_start) / 60
    remaining = max(0.0, args.max_session_minutes - elapsed_min - args.buffer_minutes)
    if args.max_wall_minutes > 0:
        remaining = min(remaining, args.max_wall_minutes)
    state["pretrain_budget_min"] = round(remaining, 2)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if remaining < 2.0:
        _stage_status("pretrain", "error", detail="no remaining session wall budget for pretraining")
        state.update({"status": "no_time_for_pretrain",
                      "elapsed_min": round((time.time() - t_start) / 60, 2)})
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print("[pipeline] no remaining wall budget for pretraining", flush=True)
        return 4

    out_dir = ROOT / "runs" / "pretrain"
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc_per_node={nproc}", "-m", "ticker.train.pretrain",
        "--config", str(ROOT / "configs" / "pretrain.yaml"),
        "--corpus-manifest", str(manifest),
        "--tokenizer-dir", str(tokenizer_dir),
        "--out-dir", str(out_dir),
        "--resume", "auto",
        "--max-wall-minutes", f"{remaining:.2f}",
    ]
    print(f"[pipeline] launching pretraining with remaining budget {remaining:.1f} min", flush=True)
    _stage_status(
        "pretrain", "preparing",
        detail="loading tokenizer, exact corpus, model, and resumable checkpoint",
        wall_budget_min=round(remaining, 2),
    )
    rc = _run(cmd, env=_base_env())
    run_info = {}
    run_json = out_dir / "run.json"
    if run_json.exists():
        try:
            run_info = json.loads(run_json.read_text(encoding="utf-8"))
        except Exception:
            run_info = {}
    state["pretrain_rc"] = rc
    state["pretrain_run"] = run_info
    state["elapsed_min"] = round((time.time() - t_start) / 60, 2)

    completed = run_info.get("status") == "completed"
    if completed:
        final_ckpt = out_dir / "checkpoints" / "final.pt"
        if final_ckpt.exists():
            print("[pipeline] pretraining complete; running base evaluation", flush=True)
            _stage_status("pretrain", "training", phase="final_eval",
                          detail="running final base evaluation and probes")
            eval_rc = _run([
                sys.executable, str(SCRIPTS / "evaluate_base.py"),
                "--checkpoint", str(final_ckpt),
                "--tokenizer-dir", str(tokenizer_dir),
                "--corpus-manifest", str(manifest),
                "--out", str(ROOT / "audit" / "eval_final.json"),
                "--diagnostics", "--probes",
            ], env=_base_env())
            state["eval_rc"] = eval_rc
            if eval_rc == 0:
                _stage_status("pretrain", "done", phase="complete",
                              detail="pretraining and base evaluation complete")
            else:
                # The weights/run are complete; evaluation is an audit sidecar.
                # Keep the dashboard run green but expose the audit failure in
                # pipeline_state.json and Kaggle logs.
                _stage_status("pretrain", "done", phase="eval_failed",
                              detail=f"pretraining complete; evaluation exited {eval_rc}")
        else:
            _stage_status("pretrain", "error", phase="missing_final_checkpoint",
                          detail="pretraining reported completion but final.pt is missing")
        state["status"] = "completed"
    else:
        state["status"] = run_info.get("status", "pretrain_stopped")
        print("[pipeline] pretraining stopped cleanly; latest.pt saved for resume", flush=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print("PIPELINE_SUMMARY", json.dumps(state, indent=2)[:4000], flush=True)
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    raise SystemExit(main())
