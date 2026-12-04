"""Evaluation results tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QGroupBox,
    QHeaderView,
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
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table_layout.addWidget(self.table)
        layout.addWidget(table_group)

        confusion_group = QGroupBox("Confusion Matrix")
        confusion_layout = QVBoxLayout(confusion_group)
        self.confusion_table = QTableWidget(0, 0)
        self.confusion_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        confusion_layout.addWidget(self.confusion_table)
        layout.addWidget(confusion_group)

        layout.addStretch()

    def set_result(self, result: dict) -> None:
        if not result:
            self.summary_label.setText("No evaluation results yet")
            self.table.setRowCount(0)
            self.confusion_table.setRowCount(0)
            self.confusion_table.setColumnCount(0)
            return
        task = result.get("task", "unknown")
        samples = result.get("sample_count", 0)
        self.summary_label.setText(f"Task: {task} | Test samples: {samples}")
        rows = [
            ("Loss", result.get("loss")),
            ("Accuracy", result.get("accuracy")),
            ("Precision (macro)", result.get("precision")),
            ("Recall (macro)", result.get("recall")),
            ("F1 (macro)", result.get("f1")),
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
        self._fill_confusion(result.get("confusion"))

    def _fill_confusion(self, confusion) -> None:
        self.confusion_table.setRowCount(0)
        self.confusion_table.setColumnCount(0)
        if not confusion:
            return
        size = len(confusion)
        names = self._class_names(size)
        self.confusion_table.setColumnCount(size)
        self.confusion_table.setRowCount(size)
        self.confusion_table.setHorizontalHeaderLabels(names)
        self.confusion_table.setVerticalHeaderLabels(names)
        for row_index, row_values in enumerate(confusion):
            for column_index, value in enumerate(row_values):
                self.confusion_table.setItem(
                    row_index, column_index, QTableWidgetItem(str(int(value)))
                )

    def _class_names(self, count: int) -> list[str]:
        dataset = self.window.dataset
        names = list(dataset.class_names) if dataset is not None and dataset.class_names else []
        if len(names) == count:
            return names
        return [str(index) for index in range(count)]
