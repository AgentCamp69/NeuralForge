from __future__ import annotations

import datetime

import matplotlib.colors as mpl_colors
import numpy as np
import pytest
import torch
from PySide6.QtWidgets import QApplication

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.data import split_dataset
from neuralforge.gui.app import MainWindow
from neuralforge.gui.training_worker import TrainingWorker
from neuralforge.gui.widgets.charts_view import PANEL, TEXT, _ChartCanvas, _MetricCanvas
from neuralforge.storage import Checkpoint, ModelStore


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


def test_saved_models_prune_control_removes_old_checkpoints(qapp, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = ModelStore()
    for index in range(3):
        checkpoint = Checkpoint(
            model_config=ModelConfig(input_dim=4, output_dim=3),
            training_config=TrainingConfig(epochs=1, seed=index),
            state_dict={"weight": torch.zeros(2, 4)},
            checkpoint_id=f"ckpt{index:02d}",
            created_at=datetime.datetime(2026, 1, 1, 0, 0, index).isoformat(),
        )
        store.save_checkpoint(checkpoint)

    window = MainWindow()
    view = window.saved_models_view
    view.refresh()
    assert view.table.rowCount() == 3

    view.keep_spin.setValue(1)
    view.prune_old_checkpoints()

    assert view.table.rowCount() == 1
    assert "Removed 2 old checkpoint(s)" in window.statusBar().currentMessage()
    assert sorted(path.stem for path in (tmp_path / ".neuralforge" / "models").glob("*.ckpt")) == ["ckpt02"]
    window.close()


def test_saved_models_retention_control_persists_the_policy(qapp, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    window = MainWindow()
    view = window.saved_models_view

    view.retention_spin.setValue(5)

    assert ModelStore().retention == 5
    assert "newest 5 checkpoints" in view.policy_label.text()

    # A new window reads the persisted policy back.
    other = MainWindow()
    assert other.saved_models_view.retention_spin.value() == 5
    other.close()

    view.retention_spin.setValue(0)
    assert ModelStore().retention is None
    assert "off" in view.policy_label.text()
    window.close()


def test_chart_canvases_keep_a_usable_size(qapp) -> None:
    """The canvases must be legible at every supported window size."""
    window = MainWindow()
    window.resize(1200, 800)
    window.show()
    app = QApplication.instance()
    app.processEvents()

    index = window.tabs.indexOf(window.charts_view)
    window.tabs.setCurrentIndex(index)
    app.processEvents()

    for width, height in ((1200, 800), (1000, 700), (800, 560)):
        window.resize(width, height)
        app.processEvents()
        for canvas in (window.charts_view.loss_canvas, window.charts_view.metric_canvas):
            assert canvas.width() >= 300, f"canvas too narrow at {width}x{height}"
            assert canvas.height() >= 200, f"canvas too short at {width}x{height}"

    window.close()


def test_chart_canvases_render_themed_legends(qapp) -> None:
    history = {
        "epochs": [1, 2, 3],
        "train_loss": [0.9, 0.5, 0.3],
        "val_loss": [1.0, 0.7, 0.4],
        "train_metric": [0.55, 0.75, 0.85],
        "val_metric": [0.50, 0.70, 0.82],
    }

    loss_canvas = _ChartCanvas("Loss")
    loss_canvas.plot_curves(history)
    metric_canvas = _MetricCanvas()
    metric_canvas.plot_curves(history)

    loss_legend = loss_canvas.axes.get_legend()
    metric_legend = metric_canvas.axes.get_legend()
    assert loss_legend is not None
    assert metric_legend is not None
    assert [text.get_text() for text in loss_legend.get_texts()] == ["train loss", "validation loss"]
    assert [text.get_text() for text in metric_legend.get_texts()] == ["train metric", "validation metric"]
    for legend in (loss_legend, metric_legend):
        assert legend.get_frame().get_facecolor()[:3] == mpl_colors.to_rgb(PANEL)
        assert all(text.get_color() == TEXT for text in legend.get_texts())
