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


@pytest.fixture(scope="session")
def trained_tokenizer(tmp_path_factory):
    import random
    from ticker.tokenizer import TickerTokenizer

    rng = random.Random(0)
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        ".,;:!?()[]{}<>+-=*/\\\n\t'\"#@$%^&_~`|"
    )
    texts = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(20, 80))) + "\n"
        for _ in range(40000)
    ]
    d = tmp_path_factory.mktemp("tok")
    return TickerTokenizer.train(texts, d, min_frequency=1)
