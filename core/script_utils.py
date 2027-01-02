"""Repository paths and import-path helper for retained serving modules."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "dashboard"
BENCHMARKS_DIR = ROOT / "benchmarks"


def ensure_repo_on_path() -> None:
    """Make the fresh ``src/ticker`` package importable."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
