from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.data import split_dataset
from neuralforge.gui.app import MainWindow
from neuralforge.gui.training_worker import TrainingWorker


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_opens(qapp) -> None:
    window = MainWindow()
    assert window.windowTitle() == "NeuralForge"
    assert window.tabs.count() == 8
    window.close()


def test_dataset_manager_loads_builtin(qapp) -> None:
    window = MainWindow()
    window.dataset_manager.load_builtin()
    assert window.dataset is not None
    assert window.dataset.sample_count == 150
    window.close()


def test_model_editor_refresh_from_dataset(qapp) -> None:
    window = MainWindow()
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 3)).astype(np.float32)
    labels = (features[:, 0] > 0).astype(np.int64)
    data = split_dataset(features, labels, task="classification", seed=1)
    window.dataset = data
    window.model_editor.refresh_from_dataset()
    assert window.model_config.input_dim == 3
    assert window.model_config.output_dim == 2
    window.close()


def test_training_worker_runs_and_completes(qapp) -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(120, 3)).astype(np.float32)
    labels = (features[:, 0] > 0).astype(np.int64)
    data = split_dataset(features, labels, task="classification", seed=1)
    results = {}

    def on_finished(payload):
        results["payload"] = payload

    def on_error(message):
        results["error"] = message

    worker = TrainingWorker(
        ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=2),
        TrainingConfig(epochs=40, batch_size=16, learning_rate=0.05, seed=1),
        data,
        device="cpu",
    )
    worker.finished.connect(on_finished)
    worker.error.connect(on_error)
    worker.run()
    assert "payload" in results
    assert results["payload"]["epochs"] == 40
    assert results["payload"]["test"]["accuracy"] > 0.8
