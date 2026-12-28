import torch

from tokenizer import ConversationalTokenizer
from data_cache import build_cache, unpack_tokens
from model import GPT


def test_small_training_step(tmp_path):
    tok = ConversationalTokenizer()
    convs = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}] for _ in range(5)]
    cache = build_cache(convs, tok, "all_tokens", str(tmp_path), "ds", {"block_size": 8})
    x, y, m = cache.get_batch(2, 4)
    x, y = unpack_tokens(x), unpack_tokens(y)
    model = GPT(vocab_size=tok.n_vocab, max_seq=8, n_layer=1, n_head=2, n_kv_head=1, dim=8, mlp_mult=2, dropout=0.0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad()
    logits, loss, _ = model(x, y)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    # generation
    model.eval()
    idx = torch.tensor([[tok.encode("<|assistant|>\n")[0]]])
    out = model.generate(idx, max_new_tokens=3, top_k=5)
    assert out.shape[1] >= idx.shape[1]
