"""Shared pytest fixtures.

Every test runs in its own temporary working directory so checkpoints and
experiment logs written by `Trainer.fit` never land in the repository tree.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    """Point the working directory at a temporary path for the duration of a test."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for the whole session; Qt allows only a single one."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app