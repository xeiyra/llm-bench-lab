import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
# scripts/compat.py is stdlib-only and importable as a plain module.
sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture(autouse=True)
def clean_lbl_env(monkeypatch):
    """Keep ambient LBL_* environment variables from leaking into tests."""
    for key in list(os.environ):
        if key.startswith("LBL_"):
            monkeypatch.delenv(key, raising=False)
