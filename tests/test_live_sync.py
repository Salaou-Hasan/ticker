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
