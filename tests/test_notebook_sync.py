import json
import shutil
import sys
from pathlib import Path

from data_prep import _clean_conversation, _is_val_key, _pretrain_ok
from kaggle_launch import (
    cache_root_ready,
    find_prebuilt_cache,
    prepare_stage_configs,
    save_cache_dataset,
    seed_checkpoints,
    tune_stage,
    write_dataset_metadata,
)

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


def test_v22b_kernel_metadata_is_isolated_from_v22():
    meta = json.loads((ROOT / "kaggle" / "v22b_sft" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "hasansalaou/ticker-v22b-sft"
    assert meta["title"] == "Ticker V22b SFT"
    assert meta["code_file"] == "kaggle_train.ipynb"
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "hasansalaou/ticker-v20-pretrain" in meta["dataset_sources"]
    assert (ROOT / "kaggle" / "v22b_sft" / "kaggle_train.ipynb").is_file()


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


def _make_fake_cache(root):
    for sub in ("pretrain_cont_train", "pretrain_cont_val"):
        d = Path(root) / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "metadata.json").write_text("{}", encoding="utf-8")
        (d / "shard_0000.bin").write_bytes(b"tokens")


def test_find_prebuilt_cache_from_nested_mount(tmp_path):
    mount = tmp_path / "input"
    cache_root = mount / "datasets" / "owner" / "ticker-pretrain-cache" / "token_cache"
    _make_fake_cache(cache_root)
    found = find_prebuilt_cache(input_dir=str(mount), work_dir=str(tmp_path / "work"))
    assert Path(found) == cache_root
    assert cache_root_ready(found)
    # Explicit PREBUILT_CACHE_DIR wins, including a dataset root holding token_cache/.
    explicit = find_prebuilt_cache(prebuilt_dir=str(cache_root.parent), input_dir="")
    assert Path(explicit) == cache_root


def test_find_prebuilt_cache_extracts_dataset_archive(tmp_path):
    src = tmp_path / "src" / "token_cache"
    _make_fake_cache(src)
    archive = Path(shutil.make_archive(str(tmp_path / "token_cache"), "tar", str(src)))
    mount = tmp_path / "input" / "datasets" / "owner" / "ticker-pretrain-cache"
    mount.mkdir(parents=True)
    shutil.move(str(archive), str(mount / "token_cache.tar"))
    work = tmp_path / "work"
    found = find_prebuilt_cache(input_dir=str(tmp_path / "input"), work_dir=str(work))
    assert found and cache_root_ready(found)
    assert (Path(found) / "pretrain_cont_train" / "shard_0000.bin").read_bytes() == b"tokens"
    # A second lookup reuses the extracted copy without reading the archive again.
    assert find_prebuilt_cache(input_dir=str(tmp_path / "input"), work_dir=str(work)) == found


def test_save_cache_dataset_writes_metadata(tmp_path):
    dataset_dir = tmp_path / "ticker-pretrain-cache"
    _make_fake_cache(dataset_dir / "token_cache")
    meta_path = write_dataset_metadata(str(dataset_dir), "owner/ticker-pretrain-cache")
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    assert meta["id"] == "owner/ticker-pretrain-cache"
    assert meta["licenses"] == [{"name": "CC0-1.0"}]
    assert save_cache_dataset(str(dataset_dir), "owner/ticker-pretrain-cache", publish=False) is False
    assert (dataset_dir / "dataset-metadata.json").exists()


def test_continuation_notebook_reuses_and_saves_cache():
    nb = json.loads((ROOT / "kaggle" / "v20_pretrain_cont" / "kaggle_pretrain_cont.ipynb").read_text(encoding="utf-8"))
    source = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = []
        for ln in "".join(cell["source"]).splitlines():
            indent = ln[:len(ln) - len(ln.lstrip())]
            lines.append(indent + "pass" if ln.lstrip().startswith("!") else ln)
        compile("\n".join(lines), cell["id"], "exec")
    assert "PREBUILT_CACHE_DIR" in source
    assert "find_prebuilt_cache" in source
    assert "save_cache_dataset" in source
    # The kernel clones the repo; modules must also land in /kaggle/working so
    # run_stage/torchrun can launch /kaggle/working/kaggle_trainer.py.
    assert "shutil.copyfile" in source
    assert "kaggle_trainer.py" in source


def test_stage_configs_honor_overridden_model_version(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "MODEL_VERSION", "V20")
    monkeypatch.setattr(config, "MODEL_NAME", "Ticker_V20")
    configs = prepare_stage_configs(
        str(tmp_path), str(tmp_path / "cache"), model_name=config.MODEL_NAME, device="cpu"
    )
    pcont = configs["pretrain_cont"]
    assert pcont["model_version"] == "V20"
    assert pcont["best_file"] == "Ticker_V20_pretrain_best.pt"
    assert pcont["latest_file"] == "Ticker_V20_pretrain_latest.pt"
    assert pcont["init_from"].endswith("Ticker_V19_best_pretrain.pt")


def test_speed_bench_notebook_matches_sources():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_speed_bench_notebook as gen

    expected = gen.build_notebook()
    committed = json.loads((ROOT / "kaggle" / "speed_bench" / "kaggle_speed_bench.ipynb").read_text(encoding="utf-8"))
    assert committed == expected, "regenerate kaggle_speed_bench notebook"
    code_cells = [
        "".join(c["source"]) for c in committed["cells"] if c["cell_type"] == "code"
    ]
    for src in code_cells:
        if src.startswith("%%writefile"):
            continue
        lines = []
        for ln in src.splitlines():
            indent = ln[:len(ln) - len(ln.lstrip())]
            lines.append(indent + "pass" if ln.lstrip().startswith("!") else ln)
        compile("\n".join(lines), "<speed_bench_cell>", "exec")
    embedded = [src.splitlines()[0] for src in code_cells if src.startswith("%%writefile")]
    for mod in gen.EMBED_MODULES:
        assert f"%%writefile /kaggle/working/{mod}" in embedded
    meta = json.loads((ROOT / "kaggle" / "speed_bench" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "kaggle_speed_bench.ipynb"
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == []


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
