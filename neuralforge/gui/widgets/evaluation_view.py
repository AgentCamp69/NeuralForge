"""Evaluation results tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class EvaluationViewWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        self.summary_label = QLabel("No evaluation results yet")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        table_group = QGroupBox("Metrics")
        table_layout = QVBoxLayout(table_group)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.table.horizontalHeader().setStretchLastSection(True)
        table_layout.addWidget(self.table)
        layout.addWidget(table_group)

        layout.addStretch()

    def set_result(self, result: dict) -> None:
        if not result:
            self.summary_label.setText("No evaluation results yet")
            self.table.setRowCount(0)
            return
        task = result.get("task", "unknown")
        samples = result.get("samples", 0)
        self.summary_label.setText(f"Task: {task} | Test samples: {samples}")
        rows = [
            ("Loss", result.get("loss")),
            ("Accuracy", result.get("accuracy")),
            ("Precision (macro)", result.get("precision_macro")),
            ("Recall (macro)", result.get("recall_macro")),
            ("F1 (macro)", result.get("f1_macro")),
            ("MAE", result.get("mae")),
            ("MSE", result.get("mse")),
            ("RMSE", result.get("rmse")),
            ("R²", result.get("r2")),
        ]
        self.table.setRowCount(0)
        for name, value in rows:
            if value is None:
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(name))
            self.table.setItem(row, 1, QTableWidgetItem(f"{float(value):.6f}"))
