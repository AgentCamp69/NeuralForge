"""End-to-end GUI training flow through the real Qt worker thread."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from neuralforge.gui.app import MainWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_gui_training_thread_completes_and_updates_views(qapp, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    window = MainWindow()

    rng = np.random.default_rng(0)
    features = rng.normal(size=(120, 3)).astype(np.float32)
    labels = (features[:, 0] > 0).astype(np.int64)
    from neuralforge.data import split_dataset

    window.dataset = split_dataset(features, labels, task="classification", seed=1)
    window.model_editor.refresh_from_dataset()

    view = window.training_view
    view.epochs_spin.setValue(8)
    view.batch_spin.setValue(16)
    view.lr_spin.setValue(0.05)
    view.device_combo.setCurrentText("cpu")

    payload_box: dict = {}

    def on_finished(payload):
        payload_box["payload"] = payload

    view.train_finished.connect(on_finished)
    view.start_training()
    assert view.start_button.isEnabled() is False
    assert view.cancel_button.isEnabled() is True

    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(30_000)
    view.train_finished.connect(lambda payload: loop.quit())
    loop.exec()

    assert "payload" in payload_box
    payload = payload_box["payload"]
    assert payload["epochs"] == 8
    assert payload["cancelled"] is False
    assert view.start_button.isEnabled() is True
    assert view.cancel_button.isEnabled() is False
    assert "Test accuracy" in view.result_label.text()

    # The checkpoint is identified by id, and the path stays available as a tooltip.
    assert payload["checkpoint_id"]
    assert payload["checkpoint"].endswith(f"{payload['checkpoint_id']}.ckpt")
    assert payload["checkpoint_id"] in view.result_label.text()
    assert view.result_label.toolTip() == payload["checkpoint"]

    # The charts tab receives the history and renders it.
    assert window.charts_view.history.get("epochs")
    assert window.evaluation_view.table.rowCount() > 0

    # The evaluation tab shows the macro metrics and the confusion matrix.
    metric_names = [window.evaluation_view.table.item(row, 0).text() for row in range(window.evaluation_view.table.rowCount())]
    assert "Precision (macro)" in metric_names
    assert "Recall (macro)" in metric_names
    assert "F1 (macro)" in metric_names
    assert window.evaluation_view.confusion_table.rowCount() == 2
    assert window.evaluation_view.confusion_table.columnCount() == 2

    # The finished run is recorded in the experiment history with its checkpoint id.
    history_table = window.experiment_history_view.table
    assert history_table.rowCount() == 1
    assert history_table.item(0, 3).text() == payload["checkpoint_id"]

    # A checkpoint and an experiment record were produced.
    assert (tmp_path / ".neuralforge" / "models").exists()
    assert list((tmp_path / ".neuralforge" / "models").glob("*.ckpt"))
    window.close()


def test_gui_cancel_button_is_wired(qapp) -> None:
    window = MainWindow()
    view = window.training_view
    assert view.cancel_button.isEnabled() is False
    view.cancel_button.setEnabled(True)
    view.cancel_training()
    assert view.cancel_button.isEnabled() is False
    assert view.status_label.text() == "Cancelling…"
    window.close()
