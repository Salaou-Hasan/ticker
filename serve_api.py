import http.server
import json
import os
import socketserver
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(__file__))

METRICS_FILE = os.environ.get("METRICS_FILE", "metrics.json")


def _resolve_ckpt(path):
    candidates = [path, os.path.join("models", path), "eval_artifacts/kaggle_output/best.pt", "models/best_pretrain.pt"]
    for c in candidates:
        if c and os.path.exists(c) and os.path.getsize(c) > 0:
            return c
    return path


CKPT = _resolve_ckpt(os.environ.get("CKPT", "best.pt"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

_model = None
_tok = None
_device = None
_conv = False
_end_turn_id = None
_end_conv_id = None
_assistant_marker = None
_end_turn_str = None
_padded_vocab_max = None
_model_lock = threading.Lock()


def load_model():
    global _model, _tok, _device, _conv, _end_turn_id, _end_conv_id, _assistant_marker, _end_turn_str, _padded_vocab_max
    if _model is not None:
        return
    with _model_lock:
        if _model is not None:
            return
        if not os.path.exists(CKPT):
            return
        # Imported lazily so a metrics-only host can serve /metrics without
        # installing torch or loading the model weights.
        import torch
        from model import GPT

        ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state"].items()}
        m = GPT(**cfg)
        m.load_state_dict(state)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        m = m.to(torch.float16 if _device == "cuda" else torch.float32).to(_device).eval()
        vocab = cfg.get("vocab_size", 50257)
        if vocab >= 50261:
            from tokenizer import ConversationalTokenizer
            from conversations import ASSISTANT_TOKEN, END_TURN, END_CONVERSATION
            _tok = ConversationalTokenizer()
            _conv = True
            _assistant_marker = ASSISTANT_TOKEN + "\n"
            _end_turn_str = END_TURN
            _end_turn_id = _tok.special_tokens[END_TURN]
            _end_conv_id = _tok.special_tokens[END_CONVERSATION]
            _padded_vocab_max = len(_tok.special_tokens) + 50257
        else:
            import tiktoken
            _tok = tiktoken.get_encoding("gpt2")
            _conv = False
        _model = m


def _read_metrics_file(path):
    last_err = None
    for _ in range(5):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (PermissionError, json.JSONDecodeError) as e:
            last_err = e
            time.sleep(0.01)
    raise last_err


def _build_prompt_text(messages, prompt):
    if _conv:
        from evaluation import build_prompt
        if messages is not None:
            if not isinstance(messages, list):
                raise ValueError("messages must be a list")
            conv = []
            for item in messages:
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    raise ValueError("each message must have role 'user' or 'assistant'")
                conv.append({"role": item["role"], "content": str(item.get("content", ""))})
            if not conv or conv[-1]["role"] != "user":
                raise ValueError("messages must end with a user turn")
        else:
            conv = [{"role": "user", "content": prompt}]
        stop = {i for i in (_end_turn_id, _end_conv_id) if i is not None}
        return build_prompt(conv), stop
    if messages is not None:
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        lines = []
        for item in messages:
            if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                raise ValueError("each message must have role 'user' or 'assistant'")
            role_label = "User" if item["role"] == "user" else "Assistant"
            lines.append(f"{role_label}: {str(item.get('content', '')).strip()}")
        lines.append("Assistant:")
        return "\n".join(lines), set()
    return f"User: {prompt}\nAssistant:", set()


def _is_local_request(handler):
    """Only allow /generate from loopback clients with a loopback Host header.

    Checking both the peer address and Host header keeps direct LAN clients out
    (server binds 127.0.0.1 by default) and tunneled requests out (the tunnel
    forwards a public Host header).
    """
    host = (handler.headers.get("Host") or "").lower()
    host_ok = (
        host.startswith("localhost")
        or host.startswith("127.0.0.1")
        or host.startswith("[::1]")
    )
    client = str(handler.client_address[0]).lower()
    client_ok = (
        client == "127.0.0.1"
        or client == "::1"
        or client.startswith("::ffff:127.")
    )
    return host_ok and client_ok


class Handler(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self._cors()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/metrics":
            if not os.path.exists(METRICS_FILE):
                payload = {
                    "status": "no_data",
                    "latest": None,
                    "history": [],
                    "best_val": None,
                    "n_params": None,
                    "gpu": None,
                    "n_tokens": None,
                    "total_steps": None,
                }
            else:
                try:
                    payload = _read_metrics_file(METRICS_FILE)
                except Exception:
                    self._send_json(503, {"error": "metrics temporarily unavailable"})
                    return
            qs = parse_qs(urlparse(self.path).query)
            since_raw = (qs.get("since") or [None])[0]
            if since_raw is not None and isinstance(payload.get("history"), list):
                try:
                    since = int(since_raw)
                except ValueError:
                    since = None
                if since is not None:
                    hist = payload["history"]
                    payload = dict(payload)
                    payload["history"] = [h for h in hist if int(h.get("step", 0)) > since]
                    payload["history_steps"] = len(hist)
                    payload["partial"] = True
            self._send_json(200, payload, extra_headers={"Cache-Control": "no-store"})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path.split("?")[0] == "/generate":
            # Metrics are shared through a public tunnel; keep generation local only.
            if not _is_local_request(self):
                self._send_json(403, {"error": "generate is local only"})
                return
            load_model()
            if _model is None:
                self._send_json(404, {"error": "no checkpoint loaded"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 0 or length > 1_000_000:
                    raise ValueError("invalid Content-Length")
                raw = self.rfile.read(length) if length else b"{}"
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
                messages = req.get("messages")
                prompt = str(req.get("prompt", ""))
                max_new = max(1, min(512, int(req.get("max_new_tokens", 128))))
                temp = max(1e-5, float(req.get("temperature", 0.8)))
                top_k = max(0, int(req.get("top_k", 50)))
                top_p = min(1.0, max(0.0, float(req.get("top_p", 0.95))))
                min_p = min(1.0, max(0.0, float(req.get("min_p", 0.05))))
                rep_pen = max(1.0, float(req.get("repetition_penalty", 1.1)))
                stream = bool(req.get("stream", False))
                prompt_text, stop_ids = _build_prompt_text(messages, prompt)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._send_json(400, {"error": f"invalid request: {e}"})
                return

            try:
                import torch
                from tokenizer import StreamingDecoder

                toks = _tok.encode(prompt_text)
                idx = torch.tensor([toks], dtype=torch.long, device=_device)
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self._cors()
                    self.end_headers()
                    decoder = StreamingDecoder(_tok)

                    def send_piece(piece):
                        if not piece:
                            return
                        self.wfile.write(f"data: {json.dumps({'token': piece})}\n\n".encode())
                        self.wfile.flush()

                    for tok_t in _model.generate_stream(
                        idx,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        repetition_penalty=rep_pen,
                        stop_token_ids=stop_ids,
                        vocab_mask_max=_padded_vocab_max,
                    ):
                        send_piece(decoder.decode_token(tok_t.item()))
                    send_piece(decoder.flush())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                out = _model.generate(
                    idx,
                    max_new_tokens=max_new,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=rep_pen,
                    stop_token_ids=stop_ids,
                    vocab_mask_max=_padded_vocab_max,
                )
                gen_ids = out[0, idx.size(1):].tolist()
                response = _tok.decode(gen_ids)
                if _conv:
                    for stop_s in (_end_turn_str, "<|end_conversation|>"):
                        if stop_s and stop_s in response:
                            response = response.split(stop_s, 1)[0]
                response = response.strip() if _conv else response
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return
            except Exception as e:
                self._send_json(500, {"error": f"generation failed: {e}"})
                return
            self._send_json(200, {"response": response})
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


class ApiServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with ApiServer((HOST, PORT), Handler) as httpd:
        display_host = "localhost" if HOST in ("127.0.0.1", "::1", "") else HOST
        print(f"serve_api running on http://{display_host}:{PORT}")
        httpd.serve_forever()
