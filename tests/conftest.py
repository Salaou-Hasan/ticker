import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pytest
from ticker.config import load_model_config
from ticker.model import TransformerLM


@pytest.fixture(scope="session")
def model_cfg():
    return load_model_config(ROOT / "configs" / "model.yaml")


@pytest.fixture(scope="session")
def full_model(model_cfg):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    return TransformerLM(model_cfg).eval()
