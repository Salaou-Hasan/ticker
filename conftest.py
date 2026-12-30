"""Pytest path bootstrap for the organized source folders.

The repository keeps flat module names (``import config``) because Kaggle
notebook generation assembles the same modules into one flat ``/kaggle/working``
directory. Locally, implementations are organized by concern under
``core/``, ``data/``, ``training/``, ``serving/``, and ``benchmarks/``; this file
makes those folders importable before test collection.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for folder in ("core", "data", "training", "serving", "benchmarks", "scripts"):
    path = ROOT / folder
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
