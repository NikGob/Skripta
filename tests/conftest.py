"""Shared pytest configuration: import paths and an isolated data directory.

Repo root and ``desktop_app/backend`` are added to ``sys.path`` so tests can
import the package and the FastAPI backend directly. The ``tmp_data_dir``
fixture points ``SKRIPTA_DATA_DIR`` at a per-test temporary directory so
nothing ever reads or writes the developer's real data directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "desktop_app" / "backend"

for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture
def tmp_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``SKRIPTA_DATA_DIR`` at the per-test ``tmp_path`` directory."""
    monkeypatch.setenv("SKRIPTA_DATA_DIR", str(tmp_path))
    yield tmp_path
