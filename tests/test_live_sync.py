import json

import live_sync
from history_store import load_archive


class _FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)

    def terminate(self):
        pass


def _run(tmp_path, monkeypatch, lines):
    monkeypatch.setattr(live_sync, "OUT", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(live_sync, "HISTORY_OUT", str(tmp_path / "history.json"))
    monkeypatch.setattr(live_sync.subprocess, "Popen", lambda *a, **k: _FakeProc(lines))
    with live_sync.state_lock:
        live_sync._reset_live_state({}, status=None)
        live_sync.state.update(run_id=None, last_completed=None)
    return live_sync.run_once()


def _meta(stage, total, run_id="run-A"):
    return {"model": "Ticker", "model_version": "V20", "run_id": run_id, "stage": stage, "total_steps": total}


def _metric(step, done=False):
    line = json.dumps({"step": step, "train_loss": 3.0 - step * 0.01})
    return ("LIVE_DONE " if done else "LIVE_METRIC ") + line


def _snapshot():
    with live_sync.state_lock:
        return {
            "stage": live_sync.state["meta"].get("stage"),
            "steps": [h["step"] for h in live_sync.state["history"]],
            "status": live_sync.state["status"],
        }


def test_replay_resumes_and_stage_transition_archives(tmp_path, monkeypatch):
    pc = _meta("pretrain_cont", 100)
    sft = _meta("sft", 50)
    monkeypatch.setattr(live_sync, "OUT", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(live_sync, "HISTORY_OUT", str(tmp_path / "history.json"))
    with live_sync.state_lock:
        live_sync._reset_live_state(pc, status="training")
        live_sync.state.update(
            run_id="run-A",
            history=[{"step": i, "train_loss": 3.0 - i * 0.01} for i in range(1, 26)],
            latest={"step": 25},
            last_completed=None,
        )
    live_sync.load_existing_state()
    log = (
        ["LIVE_RUN " + json.dumps({"run_id": "run-A", "stage": "pretrain_cont"})]
        + ["LIVE_META " + json.dumps(pc)]
        + [_metric(i) for i in range(1, 31)]
        + [_metric(100, done=True)]
        + ["LIVE_META " + json.dumps(sft)]
        + [_metric(i) for i in range(1, 6)]
    )
    monkeypatch.setattr(live_sync.subprocess, "Popen", lambda *a, **k: _FakeProc(log))
    assert live_sync.run_once() is False
    snap = _snapshot()
    assert snap["stage"] == "sft"
    assert snap["steps"] == [1, 2, 3, 4, 5]
    archive = load_archive(tmp_path / "history.json")
    assert any(r["stage"] == "pretrain_cont" and r["step"] == 100 for r in archive["runs"])


def test_final_done_archives_and_restart_does_not_loop(tmp_path, monkeypatch):
    sft = _meta("sft", 50)
    log = (
        ["LIVE_META " + json.dumps(sft)]
        + [_metric(i) for i in range(1, 51)]
        + [_metric(50, done=True)]
    )
    assert _run(tmp_path, monkeypatch, log) is True
    snap = _snapshot()
    assert snap["status"] == "done" and snap["steps"][-1] == 50
    archive = load_archive(tmp_path / "history.json")
    assert any(r["stage"] == "sft" and r["step"] == 50 for r in archive["runs"])

    # Restarting the bridge replays the same Kaggle log; it must keep the
    # finished run intact instead of resetting and recounting from step 1.
    live_sync.OUT = str(tmp_path / "metrics.json")
    live_sync.HISTORY_OUT = str(tmp_path / "history.json")
    live_sync.load_existing_state()
    before = _snapshot()
    monkeypatch.setattr(live_sync.subprocess, "Popen", lambda *a, **k: _FakeProc(log))
    assert live_sync.run_once() is True
    assert _snapshot() == before


def test_new_run_id_starts_fresh_live_session(tmp_path, monkeypatch):
    pc_a = _meta("pretrain_cont", 100, "run-A")
    log_a = ["LIVE_META " + json.dumps(pc_a)] + [_metric(i, done=True) for i in range(1, 4)]
    _run(tmp_path, monkeypatch, log_a)

    pc_b = _meta("pretrain_cont", 100, "run-B")
    log_b = (
        ["LIVE_RUN " + json.dumps({"run_id": "run-B", "stage": "pretrain_cont"})]
        + ["LIVE_META " + json.dumps(pc_b)]
        + [_metric(i) for i in range(1, 3)]
    )
    _run(tmp_path, monkeypatch, log_b)
    snap = _snapshot()
    assert snap["stage"] == "pretrain_cont" and snap["steps"] == [1, 2]


def test_resume_from_earlier_step_rewinds_and_continues(tmp_path, monkeypatch):
    pc = _meta("pretrain_cont", 100)
    with live_sync.state_lock:
        live_sync._reset_live_state(pc, status="training")
        live_sync.state.update(
            run_id="run-A",
            history=[{"step": i, "train_loss": 3.0 - i * 0.01} for i in range(1, 11)],
            latest={"step": 10},
            last_completed=None,
        )
    live_sync.OUT = str(tmp_path / "metrics.json")
    live_sync.HISTORY_OUT = str(tmp_path / "history.json")
    live_sync.load_existing_state()
    log = (
        ["LIVE_META " + json.dumps(pc)]
        + [_metric(i) for i in range(6, 13)]
    )
    monkeypatch.setattr(live_sync.subprocess, "Popen", lambda *a, **k: _FakeProc(log))
    assert live_sync.run_once() is False
    snap = _snapshot()
    assert snap["steps"] == list(range(1, 13))
    assert snap["status"] == "training"


def test_error_keeps_partial_current_stage_history(tmp_path, monkeypatch):
    pc = _meta("pretrain_cont", 100)
    monkeypatch.setattr(live_sync, "OUT", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(live_sync, "HISTORY_OUT", str(tmp_path / "history.json"))
    archive = {
        "version": 1,
        "updated_at": "2026-12-27T21:59:12Z",
        "runs": [{
            **_meta("pretrain_1024", 1000),
            "id": "pretrain_1024-1000",
            "status": "done",
            "history": [{"step": i, "train_loss": 3.9} for i in range(1, 6)],
            "latest": {"step": 5, "train_loss": 3.9},
            "step": 5,
        }],
    }
    (tmp_path / "history.json").write_text(json.dumps(archive), encoding="utf-8")
    with live_sync.state_lock:
        live_sync._reset_live_state(pc, status="training")
        live_sync.state.update(
            run_id="run-A",
            history=[{"step": i, "train_loss": 3.1} for i in range(1, 11)],
            latest={"step": 10, "train_loss": 3.1},
            last_completed=None,
        )
    live_sync.finalize_for_kernel("ERROR")
    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert payload["stage"] == "pretrain_cont"
    assert payload["status"] == "error"
    assert [h["step"] for h in payload["history"]] == list(range(1, 11))


def test_nonfinite_metric_is_sanitized_in_live_state(tmp_path, monkeypatch):
    pc = _meta("pretrain_cont", 100)
    monkeypatch.setattr(live_sync, "OUT", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(live_sync, "HISTORY_OUT", str(tmp_path / "history.json"))
    line = 'LIVE_METRIC {"step":1,"train_loss":3.0,"grad_norm":Infinity,"val_loss":NaN}'
    log = ["LIVE_META " + json.dumps(pc), line]
    with live_sync.state_lock:
        live_sync._reset_live_state({}, status=None)
        live_sync.state.update(run_id=None, last_completed=None)
    monkeypatch.setattr(live_sync.subprocess, "Popen", lambda *a, **k: _FakeProc(log))
    assert live_sync.run_once() is False
    with live_sync.state_lock:
        assert live_sync.state["history"][0]["grad_norm"] is None
        assert live_sync.state["history"][0]["val_loss"] is None
    text = (tmp_path / "metrics.json").read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    payload = json.loads(
        text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
    )
    assert payload["history"][0]["grad_norm"] is None


def test_stage_advance_clears_previous_stage_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(live_sync, "OUT", str(tmp_path / "metrics.json"))
    monkeypatch.setattr(live_sync, "HISTORY_OUT", str(tmp_path / "history.json"))
    old = _meta("pretrain_1024", 100)
    new = _meta("pretrain_cont", 100)
    with live_sync.state_lock:
        live_sync._reset_live_state(old, status="done")
        live_sync.state.update(
            run_id="run-A",
            history=[{"step": 1, "train_loss": 3.0}],
            latest={"step": 1},
            samples=[{"prompt": "Hello!", "response": "stale"}],
            last_completed=None,
        )
    live_sync._handle_live_run(
        "LIVE_RUN " + json.dumps({"run_id": "run-A", "stage": "pretrain_cont"})
    )
    with live_sync.state_lock:
        assert live_sync.state["samples"] is None
        assert live_sync.state["history"] == []
        assert live_sync.state["meta"]["stage"] == "pretrain_cont"
