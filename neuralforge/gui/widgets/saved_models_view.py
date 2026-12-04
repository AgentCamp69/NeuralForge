"""Saved models / checkpoints tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from neuralforge.storage import ModelStore, list_checkpoints, load_checkpoint, restore_model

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
        button_layout.addWidget(QLabel("Keep newest"))
        self.keep_spin = QSpinBox()
        self.keep_spin.setRange(1, 1000)
        self.keep_spin.setValue(50)
        self.keep_spin.setToolTip("Number of newest checkpoints to keep on disk")
        prune_button = QPushButton("Prune Old Checkpoints")
        prune_button.clicked.connect(self.prune_old_checkpoints)
        button_layout.addWidget(self.keep_spin)
        button_layout.addWidget(prune_button)
        layout.addLayout(button_layout)

        policy_layout = QHBoxLayout()
        policy_layout.addWidget(QLabel("Automatic retention"))
        self.retention_spin = QSpinBox()
        self.retention_spin.setRange(0, 1000)
        self.retention_spin.setValue(0)
        self.retention_spin.setSpecialValueText("off")
        self.retention_spin.setToolTip(
            "Delete the oldest checkpoints automatically after every training run "
            "(0 turns automatic pruning off)"
        )
        self.retention_spin.valueChanged.connect(self._apply_retention)
        policy_layout.addWidget(self.retention_spin)
        self.policy_label = QLabel("Automatic retention is off")
        policy_layout.addWidget(self.policy_label)
        policy_layout.addStretch()
        layout.addLayout(policy_layout)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Checkpoint ID", "Epoch", "Dataset", "Task", "Test Accuracy"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table)

        self.detail_label = QLabel("No checkpoints found")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        layout.addStretch()

        self._show_policy(ModelStore().retention)

    def _show_policy(self, retention: int | None) -> None:
        """Display the stored retention policy without writing it back."""
        self.retention_spin.blockSignals(True)
        self.retention_spin.setValue(retention or 0)
        self.retention_spin.blockSignals(False)
        if retention is None:
            self.policy_label.setText("Automatic retention is off")
        else:
            self.policy_label.setText(f"Keeping the newest {retention} checkpoints after every run")

    def refresh(self) -> None:
        store = ModelStore()
        self._show_policy(store.retention)

        checkpoints = []
        directory = store.directory
        if directory.exists():
            for path in list_checkpoints(directory):
                try:
                    checkpoint = load_checkpoint(path)
                    metrics = checkpoint.metrics or {}
                    checkpoints.append(
                        {
                            "id": checkpoint.checkpoint_id,
                            "epoch": checkpoint.epoch_count,
                            "dataset": checkpoint.dataset_name or "—",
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
            self.table.setItem(row, 2, QTableWidgetItem(entry["dataset"]))
            self.table.setItem(row, 3, QTableWidgetItem(entry["task"]))
            acc = entry["accuracy"]
            self.table.setItem(row, 4, QTableWidgetItem(f"{float(acc):.4f}" if acc is not None else "—"))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

    def _apply_retention(self, value: int) -> None:
        """Persist the automatic retention policy chosen in the GUI."""
        keep = value if value > 0 else None
        try:
            ModelStore().set_retention(keep)
        except Exception as exc:  # noqa: BLE001
            self.window.set_status(f"Could not store the retention policy: {exc}")
            return
        if keep is None:
            self.policy_label.setText("Automatic retention is off")
            self.window.set_status("Automatic retention disabled")
        else:
            self.policy_label.setText(f"Keeping the newest {keep} checkpoints after every run")
            self.window.set_status(f"Automatic retention set to the newest {keep} checkpoints")

    def prune_old_checkpoints(self) -> None:
        """Delete checkpoints older than the configured retention limit."""
        keep = self.keep_spin.value()
        try:
            removed = ModelStore().prune_checkpoints(keep)
        except Exception as exc:  # noqa: BLE001
            self.window.set_status(f"Prune failed: {exc}")
            return
        self.refresh()
        if removed:
            self.window.set_status(
                f"Removed {len(removed)} old checkpoint(s); kept the newest {keep}"
            )
        else:
            self.window.set_status(f"Nothing to prune; {keep} or fewer checkpoints are stored")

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
            restored = restore_model(checkpoint)
            self.window.model_config = checkpoint.model_config
            self.window.restored_model = restored
            self.window.model_editor.refresh_from_dataset()
            self.window.set_status(f"Loaded checkpoint {checkpoint_id}")
            self.detail_label.setText(
                f"Loaded {checkpoint_id}: {checkpoint.model_config.architecture}, "
                f"{checkpoint.epoch_count} epochs, dataset: {checkpoint.dataset_name or '—'}, "
                f"metrics: {checkpoint.metrics}"
            )
        except Exception as exc:  # noqa: BLE001
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Load failed", str(exc))
