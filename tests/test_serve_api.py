import json
import threading
import urllib.error
import urllib.request

import serve_api


def _start_server(tmp_path, monkeypatch):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({
            "status": "training",
            "latest": {"step": 2, "train_loss": 1.5},
            "history": [{"step": 1, "train_loss": 2.0}, {"step": 2, "train_loss": 1.5}],
            "best_val": 1.5,
            "n_params": 1000,
            "gpu": None,
            "n_tokens": 100,
            "total_steps": 10,
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(serve_api, "METRICS_FILE", str(metrics_path))
    monkeypatch.setattr(serve_api, "CKPT", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(serve_api, "_model", None)

    srv = serve_api.ApiServer(("127.0.0.1", 0), serve_api.Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def test_metrics_since(tmp_path, monkeypatch):
    srv, port = _start_server(tmp_path, monkeypatch)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics?since=1") as resp:
            data = json.loads(resp.read().decode())
        assert data["partial"] is True
        assert [h["step"] for h in data["history"]] == [2]
        assert data["history_steps"] == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_metrics_payload_drops_nulls_and_compacts_floats(tmp_path, monkeypatch):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({
        "status": "training",
        "latest": {
            "step": 2,
            "train_loss": 1.23456789,
            "lr": 4.392999e-05,
            "val_loss": None,
        },
        "history": [
            {"step": 1, "train_loss": 2.123456789, "lr": 4.392999e-05, "val_loss": None},
            {"step": 2, "train_loss": 1.23456789, "lr": 4.392999e-05, "val_loss": 1.2},
        ],
        "best_val": 1.2,
        "total_steps": 10,
    }), encoding="utf-8")
    monkeypatch.setattr(serve_api, "METRICS_FILE", str(metrics_path))
    monkeypatch.setattr(serve_api, "CKPT", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(serve_api, "_model", None)
    srv = serve_api.ApiServer(("127.0.0.1", 0), serve_api.Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
            data = json.loads(resp.read().decode())
        first = data["history"][0]
        assert "val_loss" not in first
        assert first["train_loss"] == 2.12346
        assert first["lr"] == 4.393e-05
        assert data["latest"]["train_loss"] == 1.23457
        assert "val_loss" not in data["latest"]
    finally:
        srv.shutdown()
        srv.server_close()


def _reject_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


def test_metrics_payload_sanitizes_nonfinite_floats_for_strict_json(tmp_path, monkeypatch):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps({
        "status": "training",
        "latest": {
            "step": 2,
            "train_loss": 1.25,
            "grad_norm": float("inf"),
        },
        "history": [
            {"step": 1, "train_loss": 2.0, "grad_norm": float("inf")},
            {"step": 2, "train_loss": 1.25, "grad_norm": 0.5, "gpu_mem_gb_all": [1.0, float("nan")]},
        ],
        "best_val": float("inf"),
        "total_steps": 10,
    }), encoding="utf-8")
    monkeypatch.setattr(serve_api, "METRICS_FILE", str(metrics_path))
    monkeypatch.setattr(serve_api, "CKPT", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(serve_api, "_model", None)
    srv = serve_api.ApiServer(("127.0.0.1", 0), serve_api.Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
            raw = resp.read().decode()
        data = json.loads(raw, parse_constant=_reject_constant)
        assert "Infinity" not in raw
        assert "NaN" not in raw
        assert "grad_norm" not in data["history"][0]
        assert "grad_norm" not in data["latest"]
        assert data["history"][1]["grad_norm"] == 0.5
        assert data["history"][1]["gpu_mem_gb_all"] == [1.0, None]
        assert data["best_val"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_generate_blocks_non_localhost_host(tmp_path, monkeypatch):
    srv, port = _start_server(tmp_path, monkeypatch)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=b"{}",
            headers={"Host": "evil.trycloudflare.com", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            assert False, "expected HTTP 403"
        except urllib.error.HTTPError as e:
            assert e.code == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_generate_returns_404_without_checkpoint(tmp_path, monkeypatch):
    srv, port = _start_server(tmp_path, monkeypatch)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=json.dumps({"prompt": "hi"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            assert False, "expected HTTP 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_generate_multiturn_and_sse_stream(tmp_path, monkeypatch):
    import torch
    from model import GPT
    from tokenizer import ConversationalTokenizer

    tok = ConversationalTokenizer()
    m = GPT(vocab_size=50304, max_seq=64, n_layer=1, n_head=2, n_kv_head=1, dim=8, mlp_hidden=16, dropout=0.0, qk_norm=True)
    m.eval()
    ckpt_path = tmp_path / "tiny.pt"
    torch.save({
        "model_state": m.state_dict(),
        "config": {"vocab_size": 50304, "max_seq": 64, "n_layer": 1, "n_head": 2, "n_kv_head": 1, "dim": 8, "mlp_hidden": 16, "dropout": 0.0, "qk_norm": True},
    }, ckpt_path)

    srv, port = _start_server(tmp_path, monkeypatch)
    monkeypatch.setattr(serve_api, "CKPT", str(ckpt_path))
    monkeypatch.setattr(serve_api, "_model", None)
    try:
        payload = {
            "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "How are you?"}],
            "max_new_tokens": 3,
            "stream": True,
            "repetition_penalty": 1.1,
            "min_p": 0.05,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            body = resp.read().decode()
        assert "data: [DONE]" in body
        assert '"token"' in body
    finally:
        srv.shutdown()
        srv.server_close()
