import gzip
import http.server
import json
import math
import os
import socketserver
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
from script_utils import BENCHMARKS_DIR, DASHBOARD_DIR, ensure_repo_on_path  # noqa: E402
ensure_repo_on_path()

from chat_inference import resolve_checkpoint  # noqa: E402

METRICS_FILE = os.environ.get("METRICS_FILE", "metrics.json")
HISTORY_FILE = os.environ.get(
    "HISTORY_FILE",
    str(DASHBOARD_DIR / "public" / "history.json"),
)
BENCHMARK_DIR = os.environ.get("BENCHMARK_DIR", str(BENCHMARKS_DIR))
BENCHMARK_FILE = os.environ.get(
    "BENCHMARK_FILE",
    os.path.join(BENCHMARK_DIR, "evaluation_summary.json"),
)
BENCHMARK_RESULTS_FILE = os.path.join(BENCHMARK_DIR, "results.jsonl")
BENCHMARK_QUESTIONS_FILE = os.path.join(BENCHMARK_DIR, "benchmark.jsonl")

CKPT = resolve_checkpoint(os.environ.get("CKPT", "best.pt"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
# Optional token for non-public read endpoints when exposed via a tunnel.
API_AUTH_TOKEN = os.environ.get("API_AUTH_TOKEN", "")

_model = None
_session = None
_model_lock = threading.Lock()

_file_cache_lock = threading.Lock()
# path -> {"stamp": (mtime_ns, size, ino), "payload": dict}
_file_cache = {}


def load_model():
    global _model, _session
    if _model is not None:
        return
    with _model_lock:
        if _model is not None:
            return
        if not os.path.exists(CKPT):
            return
        # Imported lazily so a metrics-only host can serve /metrics without
        # installing torch or loading the model weights.
        from chat_inference import ChatSession

        session = ChatSession.from_checkpoint(CKPT)
        _session = session
        _model = session.model


def _read_json_file(path):
    """Read JSON with a stat cache and retries for Windows atomic replaces.

    If the file is momentarily unreadable (mid-replace or locked), serve the
    last valid payload instead of failing the request.
    """
    try:
        st = os.stat(path)
        stamp = (st.st_mtime_ns, st.st_size, getattr(st, "st_ino", 0))
    except OSError:
        return None
    with _file_cache_lock:
        cached = _file_cache.get(path)
        if cached and cached.get("stamp") == stamp:
            return cached.get("payload")
    last_err = None
    for _ in range(25):
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            with _file_cache_lock:
                _file_cache[path] = {"stamp": stamp, "payload": payload}
            return payload
        except (PermissionError, json.JSONDecodeError, OSError) as e:
            last_err = e
            time.sleep(0.02)
    with _file_cache_lock:
        cached = _file_cache.get(path)
        if cached:
            return cached.get("payload")
    raise last_err if last_err else OSError(f"could not read {path}")


def _read_metrics_file(path):
    payload = _read_json_file(path)
    if payload is None:
        raise FileNotFoundError(path)
    return payload


def _sanitize_json_value(value):
    """Replace non-finite floats with null so strict JSON parsers accept it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


def _compact_metric(metric):
    """Drop null-only fields and shorten floats for dashboard transport.

    Recharts/ECharts only need modest precision, and Vercel serverless
    responses cap around 4.5 MB. Keeping full precision on disk while
    omitting null fields and rounding to 6 significant digits keeps long
    runs well below that limit.
    """
    if not isinstance(metric, dict):
        return metric
    out = {}
    for key, value in metric.items():
        if value is None:
            continue
        if isinstance(value, float):
            if math.isfinite(value):
                out[key] = float(f"{value:.6g}")
        elif isinstance(value, list):
            out[key] = [
                (float(f"{item:.6g}") if math.isfinite(item) else None)
                if isinstance(item, float) else item
                for item in value
            ]
        else:
            out[key] = value
    return out


def _compact_history_payload(payload):
    payload = dict(payload)
    history = payload.get("history")
    if isinstance(history, list):
        payload["history"] = [_compact_metric(item) for item in history]
    latest = payload.get("latest")
    if isinstance(latest, dict):
        payload["latest"] = _compact_metric(latest)
    for key, value in list(payload.items()):
        if key not in ("history", "latest"):
            payload[key] = _sanitize_json_value(value)
    return payload


def _compact_archive_run(run):
    if not isinstance(run, dict):
        return run
    out = dict(run)
    history = out.get("history")
    if isinstance(history, list):
        out["history"] = [_compact_metric(item) for item in history]
    latest = out.get("latest")
    if isinstance(latest, dict):
        out["latest"] = _compact_metric(latest)
    return _sanitize_json_value(out)


def _read_jsonl_file(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_authorized_request(handler):
    """Optional bearer/query token for endpoints exposed through a tunnel."""
    token = (API_AUTH_TOKEN or "").strip()
    if not token:
        return True
    auth = (handler.headers.get("Authorization") or "").strip()
    if auth == f"Bearer {token}":
        return True
    qs = parse_qs(urlparse(handler.path).query)
    return (qs.get("token") or [None])[0] == token


def _is_local_request(handler):
    """Only allow /generate from direct loopback clients.

    The Host header is matched by hostname (port stripped) against an exact
    allowlist, and common tunnel/proxy forwarding headers are rejected so a
    public tunnel cannot reach the generation endpoint.
    """
    host_header = (handler.headers.get("Host") or "").strip().lower()
    # Strip port/brackets for exact hostname match.
    if host_header.startswith("["):
        host = host_header.split("]", 1)[0][1:]
    else:
        host = host_header.rsplit(":", 1)[0] if ":" in host_header else host_header
    host_ok = host in ("localhost", "127.0.0.1", "::1")
    client = str(handler.client_address[0]).lower()
    client_ok = (
        client == "127.0.0.1"
        or client == "::1"
        or client.startswith("::ffff:127.")
    )
    # Reject requests that arrived via a reverse tunnel/proxy.
    forwarded = any(
        handler.headers.get(h)
        for h in ("Cf-Ray", "CF-Connecting-IP", "X-Forwarded-For", "Forwarded", "X-Real-Ip")
    )
    return host_ok and client_ok and not forwarded


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status, payload, extra_headers=None):
        payload = _sanitize_json_value(payload)
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        encoding = None
        if len(body) > 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
            body = gzip.compress(body, compresslevel=5)
            encoding = "gzip"
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if encoding:
                self.send_header("Content-Encoding", encoding)
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self._cors()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def _send_empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_OPTIONS(self):
        self._send_empty(204)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/metrics", "/metrics/"):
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
                    # Include the requested step itself: an eval record can
                    # replace/augment the train record at the same step after
                    # the dashboard has already advanced its cursor.
                    payload["history"] = [h for h in hist if int(h.get("step", 0)) >= since]
                    payload["history_steps"] = len(hist)
                    payload["partial"] = True
            payload = _compact_history_payload(payload)
            self._send_json(200, payload, extra_headers={"Cache-Control": "no-store"})
        elif path in ("/history", "/history/", "/history.json"):
            if not _is_authorized_request(self):
                self._send_json(401, {"error": "unauthorized"}, extra_headers={"Cache-Control": "no-store"})
                return
            try:
                payload = _read_json_file(HISTORY_FILE)
            except Exception:
                payload = None
            if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
                payload = {"version": 1, "updated_at": None, "runs": []}
            qs = parse_qs(urlparse(self.path).query)
            run_id = (qs.get("run") or [None])[0]
            summary = (qs.get("summary") or [""])[0].lower() in ("1", "true", "yes")
            if run_id is not None:
                payload = dict(payload)
                payload["runs"] = [
                    _compact_archive_run(r)
                    for r in payload.get("runs", [])
                    if isinstance(r, dict) and r.get("id") == run_id
                ]
            elif summary:
                runs = []
                for r in payload.get("runs", []):
                    if not isinstance(r, dict):
                        continue
                    item = dict(r)
                    hist = item.get("history")
                    item["history_steps"] = len(hist) if isinstance(hist, list) else 0
                    item["history"] = []
                    runs.append(item)
                payload = dict(payload)
                payload["runs"] = runs
            self._send_json(200, payload, extra_headers={"Cache-Control": "no-store"})
        elif path in ("/benchmarks", "/benchmarks/", "/benchmarks.json"):
            qs = parse_qs(urlparse(self.path).query)
            want_results = (qs.get("results") or [""])[0].lower() in ("1", "true", "yes")
            want_questions = (qs.get("questions") or [""])[0].lower() in ("1", "true", "yes")
            if (want_results or want_questions) and not _is_authorized_request(self):
                self._send_json(401, {"error": "unauthorized"}, extra_headers={"Cache-Control": "no-store"})
                return
            try:
                payload = _read_json_file(BENCHMARK_FILE)
            except Exception:
                payload = None
            if not isinstance(payload, dict):
                payload = {"available": False, "generated_at": None}
            try:
                if want_results:
                    payload = {
                        "available": True,
                        "generated_at": payload.get("generated_at"),
                        "results": _read_jsonl_file(BENCHMARK_RESULTS_FILE),
                    }
                elif want_questions:
                    payload = {
                        "available": True,
                        "generated_at": payload.get("generated_at"),
                        "questions": _read_jsonl_file(BENCHMARK_QUESTIONS_FILE),
                    }
            except Exception:
                self._send_json(503, {"error": "benchmark data temporarily unavailable"})
                return
            self._send_json(200, payload, extra_headers={"Cache-Control": "no-store"})
        elif path in ("/benchmarks/compare", "/benchmarks/compare.json"):
            compare_file = os.path.join(os.path.dirname(BENCHMARK_FILE), "benchmarks_compare.json")
            try:
                payload = _read_json_file(compare_file)
            except Exception:
                payload = None
            if not isinstance(payload, dict):
                payload = {"available": False}
            self._send_json(200, payload, extra_headers={"Cache-Control": "no-store"})
        elif path in ("/health", "/healthz"):
            self._send_json(200, {"ok": True, "metrics": os.path.exists(METRICS_FILE)})
        else:
            self._send_empty(404)

    def do_POST(self):
        if self.path.split("?")[0] != "/generate":
            self._send_empty(404)
            return
        # Metrics are shared through a public tunnel; keep generation local only.
        if not _is_local_request(self):
            self._send_json(403, {"error": "generate is local only"})
            return
        load_model()
        if _model is None or _session is None:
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
            prompt_ids = _session.prompt_ids(messages, prompt)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            self._send_json(400, {"error": f"invalid request: {e}"})
            return

        sampling = dict(
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=rep_pen,
        )
        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self._cors()
                self.end_headers()
                self.close_connection = True

                def send_piece(piece):
                    if not piece:
                        return
                    self.wfile.write(f"data: {json.dumps({'token': piece})}\n\n".encode())
                    self.wfile.flush()

                for piece in _session.stream_text(prompt_ids=prompt_ids, **sampling):
                    send_piece(piece)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            response = _session.generate_reply(prompt_ids=prompt_ids, **sampling)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True
            return
        except Exception as e:
            self._send_json(500, {"error": f"generation failed: {e}"})
            return
        self._send_json(200, {"response": response})

    def log_message(self, *args):
        pass


class ApiServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64
    max_concurrent_requests = int(os.environ.get("API_MAX_CONCURRENT", "32"))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(self.max_concurrent_requests)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.close()
            except Exception:
                pass
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


if __name__ == "__main__":
    with ApiServer((HOST, PORT), Handler) as httpd:
        display_host = "localhost" if HOST in ("127.0.0.1", "::1", "") else HOST
        print(f"serve_api running on http://{display_host}:{PORT}")
        httpd.serve_forever()
