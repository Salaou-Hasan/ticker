import json
from pathlib import Path

from history_store import archive_run, load_archive

ROOT = Path(__file__).resolve().parents[1]


def _meta(stage, steps=100):
    return {
        "model": "Ticker",
        "stage": stage,
        "n_params": 1000,
        "total_steps": steps,
        "tokens_total": 10000,
        "grad_clip": 1.0,
    }


def _history(steps=10, loss=2.0):
    return [
        {
            "step": i,
            "train_loss": loss - i * 0.01,
            "lr": 1e-4,
            "grad_norm": 0.5,
            "step_time": 1.0,
            "tokens_per_sec": 1000.0,
            "gpu_mem_gb": 1.0,
            "val_loss": None,
        }
        for i in range(1, steps + 1)
    ]


def test_archive_run_upserts_reconnect_and_appends_stage(tmp_path):
    path = tmp_path / "history.json"
    hist = _history()
    archive_run(path, _meta("pretrain_512"), hist, 2.1, None)
    # Replaying the same completed stage must not duplicate the run.
    archive_run(path, _meta("pretrain_512"), hist, 2.1, None)
    data = load_archive(path)
    assert len(data["runs"]) == 1
    assert data["runs"][0]["stage"] == "pretrain_512"
    assert data["runs"][0]["step"] == 10
    assert data["runs"][0]["history"][-1]["step"] == 10

    archive_run(path, _meta("sft"), _history(steps=5, loss=1.5), 1.4, None)
    data = load_archive(path)
    assert [r["stage"] for r in data["runs"]] == ["pretrain_512", "sft"]
    assert data["runs"][1]["label"] == "SFT"
    assert data["runs"][1]["status"] == "done"


def test_archive_run_preserves_existing_manual_runs(tmp_path):
    path = tmp_path / "history.json"
    manual = {
        "version": 1,
        "updated_at": "2026-01-01T00:00:00Z",
        "runs": [{"id": "pretrain_512", "stage": "pretrain_512", "source": "log archive", "step": 10, "latest": {"train_loss": 1.9}, "history": []}],
    }
    path.write_text(json.dumps(manual), encoding="utf-8")
    archive_run(path, _meta("pretrain_512"), _history(), 2.1, None)
    data = load_archive(path)
    assert [r["id"] for r in data["runs"]][0] == "pretrain_512"
    assert len(data["runs"]) == 2


def test_committed_history_snapshot_has_completed_runs():
    path = ROOT / "dashboard" / "public" / "history.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = {r["stage"]: r for r in data["runs"]}
    assert {"pretrain_512", "pretrain_1024", "sft"} <= set(runs)
    p512 = runs["pretrain_512"]
    p1024 = runs["pretrain_1024"]
    sft = runs["sft"]
    assert len(p512["history"]) == 4000
    assert p512["history"][0]["step"] == 1
    assert p512["history"][-1]["step"] == 4000
    assert p512["best_val"] is not None
    assert len(p1024["history"]) == 1000
    assert [h["step"] for h in p1024["history"]] == list(range(1, 1001))
    assert p1024["best_val"] is not None
    assert len(sft["history"]) == 1200
    assert [h["step"] for h in sft["history"]] == list(range(1, 1201))
    assert sft["best_val"] is not None
    assert len(sft["samples"] or []) == 4
