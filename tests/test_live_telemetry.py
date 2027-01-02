import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ticker.telemetry import (
    apply_eval_to_live_metric,
    iter_live_records_from_text,
    live_metric_from_train_record,
    sanitize_json,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def live_sync(tmp_path):
    module = _load_module("live_sync_under_test", "serving/live_sync.py")
    module.OUT = str(tmp_path / "metrics.json")
    module.HISTORY_OUT = str(tmp_path / "history.json")
    with module.state_lock:
        module.state.update({
            "meta": {},
            "history": [],
            "latest": None,
            "best_val": None,
            "samples": None,
            "status": None,
            "run_id": None,
            "last_completed": None,
        })
    return module


def _live_line(kind: str, payload: dict) -> str:
    return f"{kind} {json.dumps(payload)}"


def _metric(step: int, **overrides) -> dict:
    metric = {
        "step": step,
        "total_steps": 100,
        "stage": "pretrain",
        "train_loss": 2.0 + step * 0.001,
        "lr": 0.0003,
        "tokens_seen": step * 1_000_000,
    }
    metric.update(overrides)
    return metric


def test_train_record_maps_to_dashboard_metric():
    record = {
        "step": 12,
        "tokens_applied": 12_000_000,
        "total_tokens": 1_200_000_000,
        "loss": 2.345,
        "lr": 0.00029,
        "grad_norm": 0.87,
        "step_time_sec": 4.25,
        "tokens_per_sec": 18500.0,
        "peak_mem_gib": 13.2,
        "gpu_mem_gb_all": [13.1, 13.2],
    }
    metric = live_metric_from_train_record(record, total_steps=1200)
    assert metric["step"] == 12
    assert metric["total_steps"] == 1200
    assert metric["stage"] == "pretrain"
    assert metric["train_loss"] == 2.345
    assert metric["tokens_seen"] == 12_000_000
    assert metric["tokens_remaining"] == 1_188_000_000
    assert metric["gpu_mem_gb"] == 13.2
    assert metric["gpu_mem_gb_all"] == [13.1, 13.2]


def test_eval_record_maps_legacy_chat_prose_lanes():
    metric = _metric(50, train_loss=1.9)
    eval_record = {
        "step": 50,
        "tokens_applied": 50_000_000,
        "val_loss": 1.75,
        "val_loss/general_web": 1.8,
        "val_tokens/general_web": 300,
        "val_loss/educational_web": 1.6,
        "val_tokens/educational_web": 100,
        "val_loss/synthetic_education": 1.5,
        "val_tokens/synthetic_education": 100,
        "val_loss/code_education": 1.2,
        "val_tokens/code_education": 50,
    }
    merged = apply_eval_to_live_metric(metric, eval_record)
    assert merged["val_loss"] == 1.75
    assert merged["val_loss_general_web"] == 1.8
    # (1.8*300 + 1.6*100) / 400 = 1.75 for prose.
    assert merged["val_loss_prose"] == pytest.approx(1.75)
    # Chat-like lane weights synthetic + educational: (1.5*100+1.6*100)/200.
    assert merged["val_loss_chat"] == pytest.approx(1.55)
    assert merged["val_loss_code_education"] == 1.2
    assert merged["train_loss"] == 1.9


def test_sanitize_json_handles_nan_and_paths(tmp_path):
    p = tmp_path / "x"
    out = sanitize_json({"nan": float("nan"), "inf": float("inf"), "path": p, "ok": [1, 2]})
    assert out["nan"] is None and out["inf"] is None
    assert out["path"] == str(p) and out["ok"] == [1, 2]


def test_parse_live_protocol_lines():
    text = "\n".join([
        "noise",
        _live_line("LIVE_RUN", {"run_id": "r", "stage": "pretrain"}),
        _live_line("LIVE_METRIC", _metric(1)),
        _live_line("LIVE_DONE", _metric(2)),
    ])
    records = list(iter_live_records_from_text(text))
    assert [kind for kind, _ in records] == ["LIVE_RUN", "LIVE_METRIC", "LIVE_DONE"]


def test_older_replayed_stage_does_not_wipe_pretrain(live_sync):
    ls = live_sync
    with ls.state_lock:
        ls.state["run_id"] = "pretrain-run"
        ls.state["meta"] = {"run_id": "pretrain-run", "stage": "pretrain"}
        ls.state["history"] = [_metric(100)]
        ls.state["latest"] = _metric(100)
        ls.state["status"] = "training"

    ls._handle_live_run(_live_line("LIVE_RUN", {
        "run_id": "tokenizer-run", "stage": "tokenizer",
    }))
    ls._handle_live_status({
        "run_id": "tokenizer-run", "stage": "tokenizer", "status": "preparing",
    })
    assert ls._handle_live_meta({
        "run_id": "tokenizer-run", "stage": "tokenizer",
    }) is False

    with ls.state_lock:
        assert ls.state["run_id"] == "pretrain-run"
        assert ls.state["meta"]["stage"] == "pretrain"
        assert len(ls.state["history"]) == 1
        assert ls.state["status"] == "training"


def test_new_model_generation_replaces_old_higher_stage(live_sync):
    ls = live_sync
    old_metric = _metric(800, stage="sft")
    with ls.state_lock:
        ls.state["run_id"] = "20270101T131740Z-old"
        ls.state["meta"] = {
            "run_id": "20270101T131740Z-old",
            "model": "Ticker_V25",
            "model_version": "V25",
            "stage": "sft",
        }
        ls.state["history"] = [old_metric]
        ls.state["latest"] = old_metric
        ls.state["status"] = "done"

    ls._handle_live_run(_live_line("LIVE_RUN", {
        "run_id": "ticker-v0-tokenizer",
        "stage": "tokenizer",
        "model": "Ticker v0",
        "model_version": "ticker-v0",
    }))

    with ls.state_lock:
        assert ls.state["meta"]["model_version"] == "ticker-v0"
        assert ls.state["meta"]["stage"] == "tokenizer"
        assert ls.state["run_id"] == "ticker-v0-tokenizer"
        assert ls.state["history"] == []
    archive = json.loads(Path(ls.HISTORY_OUT).read_text(encoding="utf-8"))
    assert any(run.get("model_version") == "V25" for run in archive["runs"])

    # The new generation's later pretrain stage must not be treated as an
    # older SFT stage once the tokenizer event has reset state.
    ls._handle_live_run(_live_line("LIVE_RUN", {
        "run_id": "ticker-v0-pretrain-1p2b",
        "stage": "pretrain",
        "model": "Ticker v0",
        "model_version": "ticker-v0",
    }))
    with ls.state_lock:
        assert ls.state["meta"]["stage"] == "pretrain"
        assert ls.state["run_id"] == "ticker-v0-pretrain-1p2b"


def test_resumed_lower_step_rewinds_only_replaced_tail(live_sync):
    ls = live_sync
    with ls.state_lock:
        ls.state["meta"] = {"stage": "pretrain", "total_steps": 100}
        ls.state["history"] = [_metric(90), _metric(100)]
        ls.state["latest"] = _metric(100)

    accepted = ls._handle_metric(
        _live_line("LIVE_METRIC", _metric(95)),
        False,
        None,
        allow_rewind=True,
    )
    assert accepted is False
    with ls.state_lock:
        steps = [int(m["step"]) for m in ls.state["history"]]
    assert steps == [90, 95]


def test_same_step_eval_replaces_train_point(live_sync):
    ls = live_sync
    ls._handle_metric(
        _live_line("LIVE_METRIC", _metric(50, train_loss=2.0)),
        False, None, allow_rewind=False,
    )
    eval_metric = _metric(
        50, train_loss=2.0, val_loss=1.5, val_loss_prose=1.6, val_loss_chat=1.4,
    )
    ls._handle_metric(
        _live_line("LIVE_METRIC", eval_metric),
        False, None, allow_rewind=False,
    )
    with ls.state_lock:
        assert len(ls.state["history"]) == 1
        assert ls.state["history"][0]["val_loss"] == 1.5
        assert ls.state["latest"]["val_loss_chat"] == 1.4


def test_same_stage_new_run_id_preserves_partial_curve(live_sync):
    ls = live_sync
    with ls.state_lock:
        ls.state["run_id"] = "old-run"
        ls.state["meta"] = {"run_id": "old-run", "stage": "pretrain"}
        ls.state["history"] = [_metric(42)]
        ls.state["status"] = "training"

    ls._handle_live_run(_live_line("LIVE_RUN", {
        "run_id": "new-run", "stage": "pretrain",
    }))
    with ls.state_lock:
        assert ls.state["run_id"] == "new-run"
        assert len(ls.state["history"]) == 1
        assert ls.state["history"][0]["step"] == 42


def test_completed_same_stage_new_run_archives_and_resets(live_sync):
    ls = live_sync
    with ls.state_lock:
        ls.state["run_id"] = "old-run"
        ls.state["meta"] = {"run_id": "old-run", "stage": "pretrain", "model": "Ticker v0"}
        ls.state["history"] = [_metric(10, total_steps=10)]
        ls.state["latest"] = _metric(10, total_steps=10)
        ls.state["status"] = "done"

    ls._handle_live_run(_live_line("LIVE_RUN", {
        "run_id": "new-run", "stage": "pretrain",
    }))
    assert Path(ls.HISTORY_OUT).exists()
    archive = json.loads(Path(ls.HISTORY_OUT).read_text(encoding="utf-8"))
    assert any(run.get("run_id") == "old-run" for run in archive["runs"])
    with ls.state_lock:
        assert ls.state["run_id"] == "new-run"
        assert ls.state["history"] == []


def test_preparing_status_does_not_downgrade_history(live_sync):
    ls = live_sync
    with ls.state_lock:
        ls.state["run_id"] = "r"
        ls.state["meta"] = {"run_id": "r", "stage": "pretrain"}
        ls.state["history"] = [_metric(3)]
        ls.state["status"] = "training"

    ls._handle_live_status({
        "run_id": "r", "stage": "pretrain", "status": "preparing",
    })
    with ls.state_lock:
        assert ls.state["status"] == "training"

    ls._handle_live_status({
        "run_id": "r", "stage": "pretrain", "status": "error",
    })
    with ls.state_lock:
        assert ls.state["status"] == "error"


def test_pipeline_emits_pretrain_identity(capsys):
    pipeline = _load_module("run_pipeline_under_test", "scripts/run_pipeline.py")
    pipeline._stage_status("pretrain", "preparing", detail="unit test")
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if line.startswith("LIVE_STATUS "))
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["stage"] == "pretrain"
    assert payload["run_id"] == "ticker-v0-pretrain-1p2b"
    assert payload["status"] == "preparing"


def test_pipeline_begin_stage_flattens_metadata(capsys):
    pipeline = _load_module("run_pipeline_begin_under_test", "scripts/run_pipeline.py")
    pipeline._begin_stage(
        "corpus",
        meta={"detail": "building corpus", "tokens_total": 1_200_000_000},
    )
    out = capsys.readouterr().out
    meta_line = next(line for line in out.splitlines() if line.startswith("LIVE_META "))
    payload = json.loads(meta_line.split(" ", 1)[1])
    assert payload["stage"] == "corpus"
    assert payload["run_id"] == "ticker-v0-corpus"
    assert payload["detail"] == "building corpus"
    assert payload["tokens_total"] == 1_200_000_000
    assert "meta" not in payload
