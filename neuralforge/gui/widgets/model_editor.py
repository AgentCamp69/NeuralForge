"""Model architecture editor tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuralforge.core import ModelConfig
from neuralforge.layers import FeedForwardNetwork

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class ModelEditorWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        arch_group = QGroupBox("Architecture")
        arch_form = QFormLayout(arch_group)
        self.input_spin = QSpinBox()
        self.input_spin.setRange(1, 10_000)
        self.input_spin.setValue(4)
        self.output_spin = QSpinBox()
        self.output_spin.setRange(1, 10_000)
        self.output_spin.setValue(3)
        self.hidden_edit = QLineEdit("64, 32")
        self.hidden_edit.setPlaceholderText("comma-separated widths, e.g. 64, 32")
        self.activation_combo = QComboBox()
        self.activation_combo.addItems(["relu", "sigmoid", "tanh"])
        self.output_activation_combo = QComboBox()
        self.output_activation_combo.addItems(["none", "sigmoid", "softmax"])
        self.task_combo = QComboBox()
        self.task_combo.addItems(["classification", "regression"])
        arch_form.addRow("Task", self.task_combo)
        arch_form.addRow("Input dim", self.input_spin)
        arch_form.addRow("Output dim", self.output_spin)
        arch_form.addRow("Hidden widths", self.hidden_edit)
        arch_form.addRow("Hidden activation", self.activation_combo)
        arch_form.addRow("Output activation", self.output_activation_combo)
        apply_button = QPushButton("Apply Configuration")
        apply_button.setObjectName("Primary")
        apply_button.clicked.connect(self.apply_config)
        arch_form.addRow(apply_button)
        layout.addWidget(arch_group)

        info_group = QGroupBox("Configuration")
        info_layout = QVBoxLayout(info_group)
        self.info_label = QLabel("No configuration applied yet")
        self.info_label.setWordWrap(True)
        info_layout.addWidget(self.info_label)
        layout.addWidget(info_group)

        layout.addStretch()

    def refresh_from_dataset(self) -> None:
        data = self.window.dataset
        if data is None:
            return
        self.input_spin.setValue(data.input_dim)
        self.output_spin.setValue(data.output_dim)
        self.task_combo.setCurrentText(data.task)
        self.output_activation_combo.setCurrentText("softmax" if data.task == "classification" else "none")
        self.apply_config()

    def apply_config(self) -> None:
        try:
            hidden = tuple(
                int(part.strip())
                for part in self.hidden_edit.text().split(",")
                if part.strip()
            )
            config = ModelConfig(
                input_dim=self.input_spin.value(),
                output_dim=self.output_spin.value(),
                hidden_dims=hidden,
                activation=self.activation_combo.currentText(),  # type: ignore[arg-type]
                output_activation=self.output_activation_combo.currentText(),  # type: ignore[arg-type]
                task=self.task_combo.currentText(),  # type: ignore[arg-type]
            )
        except Exception as exc:  # noqa: BLE001
            self.info_label.setText(f"Invalid configuration: {exc}")
            return
        self.window.model_config = config
        parameter_count = FeedForwardNetwork(config).parameter_count
        self.info_label.setText(
            f"Architecture: {config.architecture} | task: {config.task} | "
            f"trainable parameters: {parameter_count:,}"
        )
        self.window.set_status("Model configuration applied")
