"""Charts tab: training history and network architecture plots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuralforge.core import ModelConfig
from neuralforge.visualization import save_history_plot, save_network_plot

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class ChartsViewWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self.history = {}
        layout = QVBoxLayout(self)

        history_group = QGroupBox("Training History")
        history_layout = QVBoxLayout(history_group)
        self.history_label = QLabel("No training history yet")
        save_history_button = QPushButton("Save History Plot…")
        save_history_button.clicked.connect(self.save_history)
        history_layout.addWidget(self.history_label)
        history_layout.addWidget(save_history_button)
        layout.addWidget(history_group)

        network_group = QGroupBox("Network Architecture")
        network_layout = QVBoxLayout(network_group)
        form = QHBoxLayout()
        self.layer_count_spin = QSpinBox()
        self.layer_count_spin.setRange(2, 8)
        self.layer_count_spin.setValue(3)
        self.layer_count_spin.valueChanged.connect(self._rebuild_layer_spins)
        form.addWidget(QLabel("Layers"))
        form.addWidget(self.layer_count_spin)
        form.addStretch()
        network_layout.addLayout(form)
        self.layer_spins_container = QVBoxLayout()
        network_layout.addLayout(self.layer_spins_container)
        self.layer_spins: list = []
        save_network_button = QPushButton("Save Network Plot…")
        save_network_button.clicked.connect(self.save_network)
        network_layout.addWidget(save_network_button)
        self.network_label = QLabel("")
        network_layout.addWidget(self.network_label)
        layout.addWidget(network_group)

        layout.addStretch()
        self._rebuild_layer_spins()

    def set_history(self, history: dict) -> None:
        self.history = history
        if history.get("epochs"):
            last = history["epochs"][-1]
            train_loss = history.get("train_loss", [None])[-1]
            val_loss = history.get("val_loss", [None])[-1]
            train_loss_str = f"{train_loss:.4f}" if train_loss is not None else "—"
            val_loss_str = f"{val_loss:.4f}" if val_loss is not None else "—"
            self.history_label.setText(
                f"Last epoch: {last} | train loss: {train_loss_str} | val loss: {val_loss_str}"
            )
        else:
            self.history_label.setText("No training history yet")

    def save_history(self) -> None:
        if not self.history.get("epochs"):
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.information(self, "No history", "Train a model first to generate a history plot.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save history plot", str(Path.home() / "history.png"), "PNG (*.png)")
        if path:
            try:
                save_history_plot(self.history, path)
                self.window.set_status(f"Saved history plot to {path}")
            except Exception as exc:  # noqa: BLE001
                from PySide6.QtWidgets import QMessageBox

                QMessageBox.critical(self, "Save failed", str(exc))

    def _rebuild_layer_spins(self) -> None:
        while self.layer_spins:
            spin = self.layer_spins.pop()
            spin.deleteLater()
        container = self.layer_spins_container
        while container.count():
            item = container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        config = self.window.model_config
        default_widths = list(config.hidden_dims)
        for index in range(self.layer_count_spin.value()):
            spin = QSpinBox()
            spin.setRange(1, 1024)
            spin.setValue(default_widths[index] if index < len(default_widths) else 32)
            self.layer_spins.append(spin)
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Hidden {index + 1}"))
            row.addWidget(spin)
            row.addStretch()
            container.addLayout(row)

    def save_network(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save network plot", str(Path.home() / "network.png"), "PNG (*.png)"
        )
        if not path:
            return
        try:
            layer_sizes = [self.window.model_config.input_dim]
            layer_sizes.extend(spin.value() for spin in self.layer_spins)
            layer_sizes.append(self.window.model_config.output_dim)
            save_network_plot(layer_sizes, path, title="Network Architecture")
            self.network_label.setText(f"Saved: {path}")
            self.window.set_status(f"Saved network plot to {path}")
        except Exception as exc:  # noqa: BLE001
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Save failed", str(exc))
