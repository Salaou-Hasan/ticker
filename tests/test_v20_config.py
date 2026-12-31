import config
from history_store import STAGE_LABELS
from live_sync import STAGE_ORDER


def test_versioned_and_stage_filenames():
    assert config.versioned_filenames("V20") == {
        "latest": "Ticker_V20_latest.pt",
        "best": "Ticker_V20_best.pt",
        "final": "Ticker_V20_final.pt",
    }
    assert config.versioned_filenames("V21") == {
        "latest": "Ticker_V21_latest.pt",
        "best": "Ticker_V21_best.pt",
        "final": "Ticker_V21_final.pt",
    }
    assert config.versioned_filenames("V22") == {
        "latest": "Ticker_V22_latest.pt",
        "best": "Ticker_V22_best.pt",
        "final": "Ticker_V22_final.pt",
    }
    assert config.stage_filenames("V20", "sft")["best"] == "Ticker_V20_best.pt"
    assert config.stage_filenames("V21", "sft")["best"] == "Ticker_V21_best.pt"
    assert config.stage_filenames("V22", "sft")["best"] == "Ticker_V22_best.pt"
    assert config.versioned_filenames("V22b") == {
        "latest": "Ticker_V22b_latest.pt",
        "best": "Ticker_V22b_best.pt",
        "final": "Ticker_V22b_final.pt",
    }
    assert config.stage_filenames("V20", "pretrain_cont")["best"] == "Ticker_V20_pretrain_best.pt"
    assert config.stage_filenames("V19", "pretrain_cont")["best"] != "Ticker_V20_pretrain_best.pt"


def test_v22b_sft_config_preserves_v22_and_uses_targeted_mix():
    _p512, _p1024, pcont, sft = config.build_stage_configs("/work", "/cache", compile=False)
    assert config.MODEL_VERSION == "V22b"
    assert config.SFT_INIT_FILE == "Ticker_V20_pretrain_best.pt"
    assert pcont["stage"] == "pretrain_cont"
    assert pcont["model"]["max_seq"] == config.BLOCK_SIZE == 1024
    assert pcont["init_from"].endswith(config.PRETRAIN_INIT_FILE)

    assert sft["stage"] == "sft"
    assert sft["loss_mode"] == "assistant_only"
    assert sft["max_steps"] == config.SFT_MAX_STEPS == 3600
    assert sft["target_tokens"] == config.SFT_TARGET_TOKENS == 471_859_200
    assert sft["init_from"].endswith("Ticker_V20_pretrain_best.pt")
    assert sft["prose_replay_every"] == config.SFT_PROSE_REPLAY_EVERY == 10
    assert sft["prose_replay_train_cache_dir"].endswith("pretrain_cont_train")
    assert sft["val_cache_dirs"]["prose"].endswith("pretrain_cont_val")
    assert sft["best_file"] == "Ticker_V22b_best.pt"
    assert sft["latest_file"] == "Ticker_V22b_latest.pt"
    assert sft["final_file"] == "Ticker_V22b_final.pt"
    assert sft["model"]["max_seq"] == 1024


def test_new_stage_is_registered_in_dashboard_order_and_labels():
    assert STAGE_ORDER["pretrain_cont"] < STAGE_ORDER["sft"]
    assert "pretrain_cont" in STAGE_LABELS
