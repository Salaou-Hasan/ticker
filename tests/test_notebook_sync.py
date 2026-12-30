import json
import sys
from pathlib import Path

from data_prep import _clean_conversation, _is_val_key, _pretrain_ok
from kaggle_launch import prepare_stage_configs, seed_checkpoints, tune_stage

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_match_repo_sources():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_kaggle_notebook as gen

    expected = gen.build_notebook()
    for rel in gen.NOTEBOOK_OUTPUTS:
        committed = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert committed == expected, f"{rel} is stale; run python scripts/make_kaggle_notebook.py"
    written = [
        "".join(c["source"]).splitlines()[0]
        for c in expected["cells"]
        if "".join(c["source"]).startswith("%%writefile")
    ]
    assert "%%writefile /kaggle/working/kaggle_trainer.py" in written
    assert "%%writefile /kaggle/working/data_prep.py" in written


def test_data_prep_filters_run_without_gpu():
    assert _clean_conversation([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
    ])
    assert _clean_conversation([
        {"role": "assistant", "content": "hello there"},
        {"role": "user", "content": "hi"},
    ]) is None
    varied = " ".join(f"word{i} explains idea{i} clearly and simply." for i in range(60))
    assert _pretrain_ok(varied)
    assert not _pretrain_ok("short")
    assert 0.0 <= float(_is_val_key("some document")) <= 1.0


def test_seed_checkpoints_finds_nested_kaggle_mount(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    mount = tmp_path / "input"
    dataset_dir = mount / "datasets" / "owner" / "ticker-pretrain-init"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "best_pretrain.pt").write_bytes(b"legacy")
    seed_checkpoints(str(work), model_version="V20", input_dir=str(mount))
    assert (work / "Ticker_V19_best_pretrain.pt").read_bytes() == b"legacy"


def test_stage_tuning_and_configs_write(tmp_path):
    cfg_t4 = {"batch_size": 1, "grad_accum": 1}
    tuned = tune_stage(dict(cfg_t4, target_tokens=1_000_000), 1024, "cuda", ["Tesla T4", "Tesla T4"], n_gpu=2)
    assert tuned["batch_size"] == 16
    assert tuned["grad_accum"] == 4
    assert tuned["tokens_per_step"] == 16 * 4 * 1024 * 2
    assert tuned["max_steps"] == -(-1_000_000 // tuned["tokens_per_step"])
    configs = prepare_stage_configs(str(tmp_path), str(tmp_path / "cache"), device="cpu")
    assert set(configs) == {"pretrain_512", "pretrain_1024", "pretrain_cont", "sft"}
    assert (tmp_path / "sft_config.json").exists()
