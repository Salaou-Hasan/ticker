import config
from history_store import STAGE_LABELS
from live_sync import STAGE_ORDER


def test_versioned_and_stage_filenames():
    assert config.versioned_filenames("V20") == {
        "latest": "Ticker_V20_latest.pt",
        "best": "Ticker_V20_best.pt",
        "final": "Ticker_V20_final.pt",
    }
    assert config.stage_filenames("V20", "sft")["best"] == "Ticker_V20_best.pt"
    assert config.stage_filenames("V20", "pretrain_cont")["best"] == "Ticker_V20_pretrain_best.pt"
    assert config.stage_filenames("V19", "pretrain_cont")["best"] != "Ticker_V20_pretrain_best.pt"


def test_v20_stage_configs_wired_for_continuation_and_replay():
    p512, p1024, pcont, sft = config.build_stage_configs("/work", "/cache", compile=False)
    assert pcont["stage"] == "pretrain_cont"
    assert pcont["model"]["max_seq"] == config.BLOCK_SIZE == 1024
    assert pcont["target_tokens"] == config.PRETRAIN_CONT_TOKENS
    assert pcont["init_from"].endswith(config.PRETRAIN_INIT_FILE)
    assert pcont["train_cache_dir"].endswith("pretrain_cont_train")
    assert pcont["val_cache_dirs"]["prose"].endswith("pretrain_cont_val")
    assert pcont["best_file"] == "Ticker_V20_pretrain_best.pt"

    assert sft["stage"] == "sft"
    assert sft["loss_mode"] == "assistant_only"
    assert sft["max_steps"] == config.SFT_MAX_STEPS == 2 * 1200
    assert sft["target_tokens"] == 2 * config.SFT_BASE_TOKENS
    assert sft["init_from"].endswith("Ticker_V20_pretrain_best.pt")
    assert sft["prose_replay_every"] == config.SFT_PROSE_REPLAY_EVERY > 0
    assert sft["prose_replay_train_cache_dir"].endswith("pretrain_cont_train")
    assert sft["val_cache_dirs"]["prose"].endswith("pretrain_cont_val")
    assert sft["best_file"] == "Ticker_V20_best.pt"
    assert sft["model"]["max_seq"] == 1024
    assert p512["target_tokens"] > 0 and p1024["target_tokens"] > 0


def test_new_stage_is_registered_in_dashboard_order_and_labels():
    assert STAGE_ORDER["pretrain_cont"] < STAGE_ORDER["sft"]
    assert "pretrain_cont" in STAGE_LABELS
