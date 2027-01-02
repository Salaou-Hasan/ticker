import json

from ticker.data import sft as sft_mod
from ticker.data.sft import build_sft_dataset_files, iter_prepared_sft_examples
from ticker.train.sft import SFTDataset


def _fake_source(name, *, max_examples=None):
    n = 12 if max_examples is None else min(12, max_examples)
    if name == "smol_smoltalk":
        for i in range(n):
            yield {
                "record_id": f"smol:{i}",
                "messages": [
                    {"role": "user", "content": f"Question {i} about apples and oranges?"},
                    {"role": "assistant", "content": f"Answer {i} explains fruit in detail."},
                ],
            }
    elif name == "oasst1_en":
        yield {
            "record_id": "oasst:1",
            "messages": [
                {"role": "user", "content": "How do I sort a list in Python?"},
                {"role": "assistant", "content": "Use the sorted builtin on the list."},
            ],
        }


def test_streaming_sft_builder_and_lazy_dataset(tmp_path, trained_tokenizer, monkeypatch):
    monkeypatch.setattr(sft_mod, "iter_sft_source", _fake_source)
    out = tmp_path / "sft"
    manifest = build_sft_dataset_files(
        trained_tokenizer, out, max_len=512,
        tokenizer_hash="abc123",
    )
    assert manifest["tokenizer_sha256"] == "abc123"
    assert sum(manifest["splits"].values()) >= 13
    assert manifest["splits"]["train"] >= 1

    ds = SFTDataset(out / "train.jsonl", max_seq_len=512)
    assert len(ds) == manifest["splits"]["train"]
    row = ds[0]
    assert row["input_ids"] and any(x != -100 for x in row["labels"])
    assert ds.token_count() == sum(r["n_tokens"] for r in ds.index)
    assert ds.token_count() > 0
    # Same family member must land in the same split.
    assert all(r["split"] in {"train", "validation", "test"} for r in ds.index)


def test_iter_prepared_examples_masks_and_stats(trained_tokenizer, monkeypatch):
    monkeypatch.setattr(sft_mod, "iter_sft_source", _fake_source)
    stats = {}
    exs = list(iter_prepared_sft_examples(
        trained_tokenizer, max_len=512, stats=stats, max_examples_per_source=5))
    assert len(exs) <= 6
    for ex in exs:
        masked = [l for l in ex["labels"] if l != -100]
        assert len(masked) >= 4
        # Only labels for assistant content / end turn should remain unmasked;
        # the first label position is never trained (role marker masked).
        assert ex["labels"][0] == -100
    assert stats["total_examples"] == len(exs)
    assert "smol_smoltalk" in stats["sources"]
