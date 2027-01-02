import os
import sys
from pathlib import Path

import pytest

from lbl.core import hostos
from lbl.runner import lifecycle

REPO_ROOT = Path(__file__).resolve().parent.parent
# scripts/compat.py is stdlib-only and importable as a plain module.
sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture(autouse=True)
def clean_lbl_env(monkeypatch):
    """Keep ambient LBL_* environment variables from leaking into tests."""
    for key in list(os.environ):
        if key.startswith("LBL_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    """The stand-in servers start at once and hold no graphics memory, so the
    pauses a real one needs only cost time."""
    monkeypatch.setattr(lifecycle, "HEALTH_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(lifecycle, "BASELINE_SETTLE_S", 0.0)


@pytest.fixture
def linux_commands(monkeypatch):
    """Commands, exports and file names as on Linux, whatever runs the tests."""
    monkeypatch.setattr(hostos, "IS_WINDOWS", False)


@pytest.fixture
def windows_commands(monkeypatch):
    """The same as on Windows. Covers what is written, not how processes run."""
    monkeypatch.setattr(hostos, "IS_WINDOWS", True)


@pytest.fixture
def needs_links(tmp_path):
    """Skip where links cannot be made: Windows without administrator rights or
    developer mode."""
    try:
        (tmp_path / "link-probe").symlink_to(tmp_path)
    except OSError:
        if not hostos.IS_WINDOWS:
            raise
        pytest.skip("this Windows account may not create links")
    (tmp_path / "link-probe").unlink()
