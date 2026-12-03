"""Dataset loading and splitting tab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuralforge.data import load_builtin, load_csv

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class DatasetManagerWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        builtin_group = QGroupBox("Built-in Datasets")
        builtin_form = QFormLayout(builtin_group)
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(["iris", "moons", "diabetes"])
        self.moons_spin = QSpinBox()
        self.moons_spin.setRange(20, 5000)
        self.moons_spin.setValue(500)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 10_000)
        self.seed_spin.setValue(42)
        self.normalize_box = QCheckBox("Normalize features (fit on training data)")
        self.normalize_box.setChecked(True)
        load_button = QPushButton("Load Built-in Dataset")
        load_button.setObjectName("Primary")
        load_button.clicked.connect(self.load_builtin)
        builtin_form.addRow("Dataset", self.dataset_combo)
        builtin_form.addRow("Moons samples", self.moons_spin)
        builtin_form.addRow("Seed", self.seed_spin)
        builtin_form.addRow(self.normalize_box)
        builtin_form.addRow(load_button)
        layout.addWidget(builtin_group)

        csv_group = QGroupBox("CSV Dataset")
        csv_form = QFormLayout(csv_group)
        self.csv_path_edit = QLabel("No file selected")
        csv_browse = QPushButton("Browse…")
        csv_browse.clicked.connect(self.browse_csv)
        self.target_edit = QComboBox()
        self.target_edit.setEditable(True)
        self.csv_seed_spin = QSpinBox()
        self.csv_seed_spin.setRange(0, 10_000)
        self.csv_seed_spin.setValue(42)
        csv_load_button = QPushButton("Load CSV Dataset")
        csv_load_button.setObjectName("Primary")
        csv_load_button.clicked.connect(self.load_csv)
        csv_form.addRow("File", self.csv_path_edit)
        csv_form.addRow(csv_browse)
        csv_form.addRow("Target column", self.target_edit)
        csv_form.addRow("Seed", self.csv_seed_spin)
        csv_form.addRow(csv_load_button)
        layout.addWidget(csv_group)

        split_group = QGroupBox("Split Proportions")
        split_form = QFormLayout(split_group)
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.05, 0.5)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setValue(0.2)
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setRange(0.05, 0.5)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setValue(0.2)
        split_form.addRow("Validation", self.val_spin)
        split_form.addRow("Test", self.test_spin)
        layout.addWidget(split_group)

        info_group = QGroupBox("Loaded Dataset")
        info_layout = QVBoxLayout(info_group)
        self.info_label = QLabel("No dataset loaded")
        self.info_label.setWordWrap(True)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Split", "Samples", "Features", "Classes/Outputs"])
        self.table.horizontalHeader().setStretchLastSection(True)
        info_layout.addWidget(self.info_label)
        info_layout.addWidget(self.table)
        layout.addWidget(info_group)

        layout.addStretch()

    def browse_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select CSV dataset", str(Path.home()), "CSV files (*.csv)")
        if path:
            self.csv_path_edit.setText(path)
            try:
                import csv as _csv

                with open(path, newline="", encoding="utf-8") as handle:
                    header = next(_csv.reader(handle))
                self.target_edit.clear()
                self.target_edit.addItems(header)
            except Exception as exc:  # noqa: BLE001
                self.window.set_status(f"Could not read CSV header: {exc}")

    def load_builtin(self) -> None:
        name = self.dataset_combo.currentText()
        try:
            kwargs = {
                "seed": self.seed_spin.value(),
                "normalize": self.normalize_box.isChecked(),
            }
            if name == "moons":
                kwargs["samples"] = self.moons_spin.value()
            self.window.dataset = load_builtin(name, **kwargs)
            self._refresh_info()
            self.window.set_status(f"Loaded {self.window.dataset.name} ({self.window.dataset.sample_count} samples)")
            self.window.model_editor.refresh_from_dataset()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load failed", str(exc))

    def load_csv(self) -> None:
        path = self.csv_path_edit.text()
        if not path or path == "No file selected":
            QMessageBox.warning(self, "No file", "Please select a CSV file first.")
            return
        try:
            target = self.target_edit.currentText() or -1
            self.window.dataset = load_csv(
                path,
                target,
                task="auto",
                seed=self.csv_seed_spin.value(),
                normalize=True,
            )
            self._refresh_info()
            self.window.set_status(
                f"Loaded {self.window.dataset.name} ({self.window.dataset.sample_count} samples)"
            )
            self.window.model_editor.refresh_from_dataset()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load failed", str(exc))

    def _refresh_info(self) -> None:
        data = self.window.dataset
        if data is None:
            return
        self.info_label.setText(
            f"{data.name} — {data.task}: {data.sample_count} samples, "
            f"{data.input_dim} inputs → {data.output_dim} outputs"
        )
        self.table.setRowCount(0)
        for split_name in ("train", "val", "test"):
            x, y = data.split(split_name)
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(split_name.title()))
            self.table.setItem(row, 1, QTableWidgetItem(str(len(x))))
            self.table.setItem(row, 2, QTableWidgetItem(str(x.shape[1])))
            self.table.setItem(row, 3, QTableWidgetItem(str(int(y.max()) + 1) if data.task == "classification" else "1"))
