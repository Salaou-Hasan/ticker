import json

import numpy as np
import pytest
import torch

from ticker.config import ConfigError, ModelConfig, load_data_config
from ticker.data.dedup import DedupStore, minhash
from ticker.data.filters import clean_text, language_check, quality_check
from ticker.data.tokenized import PackedTokenDataset, TokenStreamWriter
from ticker.inference.generate import generate
from ticker.tokenizer import ASSISTANT_ID, END_TURN_ID, EOS_ID
from ticker.tokenizer.chat import encode_chat_example, render_chat
from ticker.train.checkpoint import load_checkpoint, save_checkpoint
from ticker.train.data_loader import ShuffledBlockSampler, collate_blocks
from ticker.train.optim import lr_at_tokens


def _tiny_manifest(tmp_path, tokens=10000, category="general_web"):
    stream = tmp_path / "train" / f"{category}.bin"
    stream.parent.mkdir(parents=True, exist_ok=True)
    arr = np.arange(1, tokens + 1, dtype="<u2")
    arr.tofile(stream)
    manifest = {
        "sequence_length": 4096,
        "streams": {
            f"{category}/train": {
                "path": str(stream), "target_tokens": tokens, "docs": 1, "sha256": "x",
            }
        },
    }
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    return mp


def test_data_config_mixture_exact():
    cfg, cats = load_data_config("configs/data.yaml")
    assert cfg.target_tokens == 1_200_000_000
    assert [c["name"] for c in cats] == [
        "general_web", "educational_web", "math_stem",
        "code_education", "technical_reference", "synthetic_education",
    ]
    assert sum(c["target_tokens"] for c in cats) == 1_200_000_000


def test_packed_dataset_windows_and_exact_targets(tmp_path):
    mp = _tiny_manifest(tmp_path, tokens=10000)
    ds = PackedTokenDataset(mp)
    # 10000 stored tokens -> 9999 target positions, final block padded.
    assert ds.count_target_tokens() == 9999
    assert len(ds) == 3
    inp, lab = ds.get_block(0)
    assert inp.shape == (4096,) and lab.shape == (4096,)
    assert int(inp[0]) == 1 and int(lab[0]) == 2
    assert int(lab[-1]) == 4097
    inp2, lab2 = ds.get_block(2)
    valid = int((lab2 != -100).sum())
    assert valid == 9999 - 2 * 4096
    assert int(lab2[valid]) == -100


def test_sampler_one_epoch_and_dummy_padding():
    sampler = ShuffledBlockSampler(10, seed=7, world=2, micro_batch=1, grad_accum=2)
    seen = []
    for step in range(sampler.global_steps()):
        for rank in range(2):
            for idx in sampler.step_blocks(step, rank):
                if idx >= 0:
                    seen.append(idx)
    assert sorted(seen) == list(range(10))


def test_collate_dummy_block(tmp_path):
    mp = _tiny_manifest(tmp_path, tokens=100)
    ds = PackedTokenDataset(mp)
    inp, lab = collate_blocks(ds, [-1])
    assert inp.shape == (1, 4096)
    assert (lab == -100).all()


def test_lr_schedule_warmup_peak_decay():
    assert lr_at_tokens(0, 1000, 3e-4, 0.02, 0.1) == 0.0
    assert pytest.approx(lr_at_tokens(10, 1000, 3e-4, 0.02, 0.1)) == 1.5e-4
    assert pytest.approx(lr_at_tokens(20, 1000, 3e-4, 0.02, 0.1)) == 3e-4
    assert pytest.approx(lr_at_tokens(1000, 1000, 3e-4, 0.02, 0.1)) == 3e-5


def test_checkpoint_roundtrip_and_resume_state(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(3, 4)
    model(x).sum().backward()
    opt.step()
    rng_before = torch.get_rng_state().clone()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path, model=model, optimizer=opt, scaler=None,
        tokens_applied=1234, global_step=7, attempted_tokens=2000,
        model_cfg={"a": 1}, train_cfg={"b": 2}, sampler_state={"cursor": 9},
        rank=0, world=1, extra={"tokenizer_sha256": "abc"},
    )
    assert path.exists()
    model2 = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    payload = load_checkpoint(path, model=model2, optimizer=opt2, scaler=None, rank=0, world=1)
    assert payload["tokens_applied"] == 1234 and payload["global_step"] == 7
    assert payload["sampler_state"]["cursor"] == 9
    assert payload["extra"]["tokenizer_sha256"] == "abc"
    for a, b in zip(model.parameters(), model2.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_chat_template_and_assistant_only_masks(trained_tokenizer):
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    rendered = render_chat(messages)
    assert "<|system|>You are helpful.<|end_turn|>" in rendered
    assert "<|user|>Hi<|end_turn|>" in rendered
    assert "<|assistant|>Hello!<|end_turn|>" in rendered
    ex = encode_chat_example(trained_tokenizer, messages)
    ids, labels = ex["input_ids"], ex["labels"]
    assert len(ids) == len(labels)
    # Find assistant start and check all prior labels are masked.
    a_pos = ids.index(ASSISTANT_ID)
    assert all(x == -100 for x in labels[:a_pos])
    # Role markers are never targets; assistant content and end-turn are targets.
    assert ASSISTANT_ID not in labels
    trained = [x for x in labels if x != -100]
    assert trained[-1] == END_TURN_ID
    assert END_TURN_ID in labels
    assert sum(x != -100 for x in labels) >= 5
    # Next-token alignment: label at position t must equal ids[t+1] when trained.
    for t, lab in enumerate(labels):
        if lab != -100:
            assert lab == ids[t + 1]


def test_filters_clean_language_quality():
    cleaned, flags = clean_text("<html><body><p>Hello&nbsp;world</p><script>x()</script></body></html>", "general_web")
    assert "script" not in cleaned and "Hello world" in cleaned
    assert "html_stripped" in flags
    en_ok = language_check("This is a clear and well-written English paragraph about science and history.", "general_web")
    assert en_ok[0] == "en" and en_ok[2]
    fr = language_check("Ceci est un paragraphe en français qui parle de science et d'histoire avec beaucoup de mots.", "general_web")
    assert not fr[2]
    # Pure-ASCII French code comments must still be rejected by the ASCII route.
    fr_code = "# Ceci est un commentaire en francais qui explique ce que fait la fonction avec beaucoup de mots simples\ndef f():\n    return 1\n"
    assert not language_check(fr_code, "code_education")[2]
    assert quality_check("short", min_chars=64).accepted is False
    assert quality_check(("line\n" * 20), min_chars=10).accepted is False
    assert quality_check("password = 'supersecretvalue12345' " + "word " * 50, min_chars=10).accepted is False


def test_dedup_exact_and_near_duplicate(tmp_path):
    store = DedupStore(tmp_path / "dedup.sqlite")
    words = [f"topic{i} detail{i * 7 % 101}" for i in range(400)]
    text = " ".join(words)
    ok, reason = store.check_and_add("doc1", text, "train")
    assert ok and reason == "accepted"
    ok2, reason2 = store.check_and_add("doc2", text, "train")
    assert not ok2 and reason2.startswith("exact_duplicate")
    near = text + " One extra sentence changes the wording slightly in this near duplicate copy."
    ok3, reason3 = store.check_and_add("doc3", near, "train")
    assert not ok3 and reason3.startswith("near_duplicate")
    store.close()


def test_token_stream_writer_cap(tmp_path):
    p = tmp_path / "tok.bin"
    w = TokenStreamWriter(p, target_tokens=5)
    w.append_doc([1, 2, 3], eos=True)
    assert not w.full()
    w.append_doc([4, 5, 6], eos=True)
    assert w.full()
    meta = w.close()
    assert meta["tokens"] == 6  # target + 1 context token
    arr = np.fromfile(p, dtype="<u2")
    assert len(arr) == 6


def test_generate_greedy_and_stop():
    class FakeCfg:
        max_seq_len = 8

    class FakeModel(torch.nn.Module):
        cfg = FakeCfg()

        def forward(self, x):
            b, t = x.shape
            logits = torch.zeros(b, t, 16)
            # Always prefer token 5, then token 6 after seeing 5.
            next_id = torch.where(x[:, -1] == 5, torch.tensor(6), torch.tensor(5))
            logits[torch.arange(b), -1, next_id] = 10.0
            return {"logits": logits}

    m = FakeModel()
    out = generate(m, [1, 2], max_new_tokens=5, temperature=0.0, stop_token_ids={6})
    assert out == [1, 2, 5, 6]
    out2 = generate(m, [1, 2], max_new_tokens=5, temperature=0.0, stop_token_ids=set())
    assert out2[:3] == [1, 2, 5]
