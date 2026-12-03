"""Saved models / checkpoints tab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuralforge.storage import ModelStore, load_checkpoint

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class SavedModelsViewWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        button_layout = QHBoxLayout()
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh)
        load_button = QPushButton("Load Selected Model")
        load_button.clicked.connect(self.load_selected)
        button_layout.addWidget(refresh_button)
        button_layout.addWidget(load_button)
        button_layout.addStretch()
        layout.addLayout(button_layout)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Checkpoint ID", "Epoch", "Dataset", "Task", "Test Accuracy"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table)

        self.detail_label = QLabel("No checkpoints found")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        layout.addStretch()

    def refresh(self) -> None:
        store = ModelStore()
        checkpoints = []
        directory = store.directory
        if directory.exists():
            for path in sorted(directory.glob("*.ckpt")):
                try:
                    checkpoint = load_checkpoint(path)
                    metrics = checkpoint.metrics or {}
                    checkpoints.append(
                        {
                            "id": checkpoint.checkpoint_id,
                            "epoch": checkpoint.epoch_count,
                            "dataset": checkpoint.model_config,  # placeholder; dataset not stored
                            "task": checkpoint.model_config.task,
                            "accuracy": metrics.get("accuracy"),
                            "path": path,
                        }
                    )
                except Exception:  # noqa: BLE001 - skip unreadable checkpoints
                    continue
        self._fill_table(checkpoints)
        if checkpoints:
            self.detail_label.setText(f"{len(checkpoints)} checkpoint(s) found in {directory}")
        else:
            self.detail_label.setText("No checkpoints found")

    def _fill_table(self, checkpoints: list[dict]) -> None:
        self.table.setRowCount(0)
        for entry in checkpoints:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(entry["id"]))
            self.table.setItem(row, 1, QTableWidgetItem(str(entry["epoch"])))
            self.table.setItem(row, 2, QTableWidgetItem("—"))
            self.table.setItem(row, 3, QTableWidgetItem(entry["task"]))
            acc = entry["accuracy"]
            self.table.setItem(row, 4, QTableWidgetItem(f"{float(acc):.4f}" if acc is not None else "—"))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

    def load_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            self.window.set_status("Select a checkpoint first")
            return
        item = self.table.item(row, 0)
        if item is None:
            return
        checkpoint_id = item.text()
        try:
            checkpoint = load_checkpoint(checkpoint_id)
            from neuralforge.layers import FeedForwardNetwork

            model = FeedForwardNetwork(checkpoint.model_config)
            model.load_state_dict(checkpoint.state_dict)
            self.window.model_config = checkpoint.model_config
            self.window.model_editor.refresh_from_dataset()
            self.window.set_status(f"Loaded checkpoint {checkpoint_id}")
            self.detail_label.setText(
                f"Loaded {checkpoint_id}: {checkpoint.model_config.architecture}, "
                f"{checkpoint.epoch_count} epochs, metrics: {checkpoint.metrics}"
            )
        except Exception as exc:  # noqa: BLE001
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Load failed", str(exc))
