"""Checkpoint compatibility, resume loading and atomic saves for the trainer."""
import json
import os
import threading

import torch

from telemetry import write_text_atomic


def atomic_json(path, payload):
    write_text_atomic(path, json.dumps(payload, separators=(",", ":")))


def atomic_torch_save(payload, path):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def to_cpu(obj):
    """Snapshot tensors to CPU so a background thread can serialize safely."""
    if torch.is_tensor(obj):
        t = obj.detach()
        return t.cpu() if t.device.type != "cpu" else t.clone()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj


class AsyncCheckpointSaver:
    """Write one checkpoint at a time on a background thread."""

    def __init__(self):
        self._thread = None
        self._error = None

    def save(self, path, payload):
        self.wait()
        self._error = None
        self._thread = threading.Thread(target=self._write, args=(path, payload), daemon=True)
        self._thread.start()

    def _write(self, path, payload):
        try:
            atomic_torch_save(payload, path)
        except Exception as exc:
            self._error = exc

    def wait(self):
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()
        self._thread = None
        if self._error is not None:
            err = self._error
            self._error = None
            raise err


def stripped_state(ck):
    return {k.removeprefix("_orig_mod."): v for k, v in ck["model_state"].items()}


def safe_torch_load(path, map_location="cpu"):
    """Load a checkpoint without arbitrary pickle code execution."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Very old PyTorch without weights_only support: refuse unsafe load.
        raise RuntimeError(
            "PyTorch does not support weights_only=True; upgrade PyTorch to load checkpoints safely."
        )


def load_resume(path, model_cfg, stage, tokenizer_version, loss_mode):
    """Return (checkpoint, status) where status is missing/incompatible/ok."""
    if not os.path.exists(path):
        return None, "missing"
    ck = safe_torch_load(path, map_location="cpu")
    compatible = (
        ck.get("config") == model_cfg
        and ck.get("stage", stage) == stage
        and ck.get("tokenizer_version") == tokenizer_version
        and ck.get("loss_mode") == loss_mode
    )
    if not compatible:
        return None, "incompatible"
    return ck, "ok"


def load_init_weights(path):
    ck = safe_torch_load(path, map_location="cpu")
    return stripped_state(ck)


def build_checkpoint(model, model_cfg, **fields):
    payload = {
        "model_state": {k: to_cpu(v) for k, v in model.state_dict().items()},
        "config": model_cfg,
    }
    payload.update(fields)
    return payload
