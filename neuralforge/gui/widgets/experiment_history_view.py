"""Experiment history tab."""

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

from neuralforge.storage import ExperimentRecord, ModelStore

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class ExperimentHistoryViewWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        button_layout = QHBoxLayout()
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh)
        button_layout.addWidget(refresh_button)
        button_layout.addStretch()
        layout.addLayout(button_layout)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Created", "Dataset", "Task", "Checkpoint", "Accuracy", "Loss"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)

        self.detail_label = QLabel("No experiments recorded yet")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        layout.addStretch()

    def refresh(self) -> None:
        store = ModelStore()
        records = store.experiment_history()
        self._fill_table(records)
        if records:
            self.detail_label.setText(f"{len(records)} experiment(s) recorded in {store.history_path}")
        else:
            self.detail_label.setText("No experiments recorded yet")

    def _fill_table(self, records: list[ExperimentRecord]) -> None:
        self.table.setRowCount(0)
        for record in records:
            row = self.table.rowCount()
            self.table.insertRow(row)
            created = record.created_at.replace("T", " ")[:16]
            metrics = record.metrics or {}
            self.table.setItem(row, 0, QTableWidgetItem(created))
            self.table.setItem(row, 1, QTableWidgetItem(record.dataset_name))
            self.table.setItem(row, 2, QTableWidgetItem(record.model_config.get("task", "—")))
            self.table.setItem(row, 3, QTableWidgetItem(record.checkpoint_id))
            acc = metrics.get("accuracy")
            self.table.setItem(row, 4, QTableWidgetItem(f"{float(acc):.4f}" if acc is not None else "—"))
            loss = metrics.get("loss")
            self.table.setItem(row, 5, QTableWidgetItem(f"{float(loss):.4f}" if loss is not None else "—"))
        header = self.table.horizontalHeader()
        for index in range(6):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
