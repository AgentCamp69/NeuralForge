"""Training configuration and live progress tab."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuralforge.core import TrainingConfig, resolve_device
from neuralforge.gui.training_worker import TrainingWorker

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class TrainingViewWidget(QWidget):
    train_started = Signal()
    train_finished = Signal(dict)
    train_error = Signal(str)
    train_progress = Signal(dict)

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self.worker_thread: QThread | None = None
        self.worker: TrainingWorker | None = None

        layout = QVBoxLayout(self)

        config_group = QGroupBox("Training Configuration")
        config_form = QFormLayout(config_group)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 10_000)
        self.epochs_spin.setValue(100)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 1024)
        self.batch_spin.setValue(32)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(0.000001, 10.0)
        self.lr_spin.setDecimals(6)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.001)
        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(["adam", "sgd"])
        self.loss_combo = QComboBox()
        self.loss_combo.addItems(["auto", "cross_entropy", "mse"])
        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 10_000)
        self.seed_spin.setValue(42)
        config_form.addRow("Epochs", self.epochs_spin)
        config_form.addRow("Batch size", self.batch_spin)
        config_form.addRow("Learning rate", self.lr_spin)
        config_form.addRow("Optimizer", self.optimizer_combo)
        config_form.addRow("Loss", self.loss_combo)
        config_form.addRow("Device", self.device_combo)
        config_form.addRow("Seed", self.seed_spin)
        layout.addWidget(config_group)

        button_group = QHBoxLayout()
        self.start_button = QPushButton("Start Training")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self.start_training)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("Danger")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_training)
        button_group.addWidget(self.start_button)
        button_group.addWidget(self.cancel_button)
        button_group.addStretch()
        layout.addLayout(button_group)

        progress_group = QGroupBox("Live Progress")
        progress_layout = QVBoxLayout(progress_group)
        self.status_label = QLabel("Idle")
        self.epoch_label = QLabel("Epoch: —")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.train_loss_label = QLabel("Train loss: —")
        self.val_loss_label = QLabel("Val loss: —")
        self.metric_label = QLabel("Val metric: —")
        self.lr_label = QLabel("LR: —")
        progress_layout.addWidget(self.status_label)
        progress_layout.addWidget(self.epoch_label)
        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.train_loss_label)
        progress_layout.addWidget(self.val_loss_label)
        progress_layout.addWidget(self.metric_label)
        progress_layout.addWidget(self.lr_label)
        layout.addWidget(progress_group)

        result_group = QGroupBox("Last Result")
        result_layout = QVBoxLayout(result_group)
        self.result_label = QLabel("No training run yet")
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)
        layout.addWidget(result_group)

        layout.addStretch()

        self.train_started.connect(self._on_started)
        self.train_progress.connect(self._on_progress)
        self.train_finished.connect(self._on_finished)
        self.train_error.connect(self._on_error)

    def start_training(self) -> None:
        data = self.window.dataset
        if data is None:
            self.window.set_status("Load a dataset first")
            return
        loss = self.loss_combo.currentText()
        training_config = TrainingConfig(
            epochs=self.epochs_spin.value(),
            batch_size=self.batch_spin.value(),
            learning_rate=self.lr_spin.value(),
            optimizer=self.optimizer_combo.currentText(),  # type: ignore[arg-type]
            loss=None if loss == "auto" else loss,  # type: ignore[arg-type]
            device=self.device_combo.currentText(),  # type: ignore[arg-type]
            seed=self.seed_spin.value(),
        )
        self.window.training_config = training_config
        self.window.model_editor.apply_config()
        model_config = self.window.model_config

        try:
            device = str(resolve_device(training_config.device))
        except Exception as exc:  # noqa: BLE001
            self.window.set_status(str(exc))
            return

        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status_label.setText("Training…")
        self.progress_bar.setValue(0)
        self.result_label.setText("Training in progress")

        self.worker_thread = QThread()
        self.worker = TrainingWorker(model_config, training_config, data, device=device)
        self.worker.moveToThread(self.worker_thread)
        self.worker.started.connect(self.train_started.emit)
        self.worker.progress.connect(self.train_progress.emit)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self.train_error.emit)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def cancel_training(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling…")

    def _on_started(self) -> None:
        self.window.set_status("Training started")

    def _on_progress(self, values: dict) -> None:
        epoch = values.get("epoch", 0)
        self.epoch_label.setText(f"Epoch: {epoch}")
        self.train_loss_label.setText(f"Train loss: {values.get('train_loss', 0):.4f}")
        self.val_loss_label.setText(f"Val loss: {values.get('val_loss', 0):.4f}")
        metric = values.get("val_metric")
        metric_text = f"{float(metric):.4f}" if metric is not None else "—"
        self.metric_label.setText(f"Val metric: {metric_text}")
        self.lr_label.setText(f"LR: {values.get('learning_rate', 0):.6f}")
        total = self.window.training_config.epochs
        self.progress_bar.setValue(int(epoch / max(total, 1) * 100))
        self.window.set_status(f"Training epoch {epoch}/{total}")

    def _on_worker_finished(self, payload: dict) -> None:
        self.train_finished.emit(payload)

    def _on_finished(self, payload: dict) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.progress_bar.setValue(100)
        test = payload.get("test", {})
        checkpoint_id = payload.get("checkpoint_id") or ""
        checkpoint_path = payload.get("checkpoint") or ""
        lines = [
            f"Epochs: {payload.get('epochs', 0)}",
            f"Cancelled: {payload.get('cancelled', False)}",
            f"Checkpoint: {checkpoint_id or 'none'}",
        ]
        if test.get("accuracy") is not None:
            lines.append(f"Test accuracy: {float(test['accuracy']):.4f}")
        if test.get("precision") is not None:
            lines.append(f"Test precision (macro): {float(test['precision']):.4f}")
        if test.get("recall") is not None:
            lines.append(f"Test recall (macro): {float(test['recall']):.4f}")
        if test.get("f1") is not None:
            lines.append(f"Test F1 (macro): {float(test['f1']):.4f}")
        if test.get("loss") is not None:
            lines.append(f"Test loss: {float(test['loss']):.4f}")
        if test.get("mae") is not None:
            lines.append(f"Test MAE: {float(test['mae']):.4f}")
        if test.get("mse") is not None:
            lines.append(f"Test MSE: {float(test['mse']):.4f}")
        if test.get("r2") is not None:
            lines.append(f"Test R²: {float(test['r2']):.4f}")
        self.result_label.setText("\n".join(lines))
        self.result_label.setToolTip(checkpoint_path if checkpoint_path else "")
        self.window.evaluation_view.set_result(test)
        self.window.charts_view.set_history(payload.get("history", {}))
        self.window.saved_models_view.refresh()
        history_error: str | None = None
        try:
            from neuralforge.storage import ExperimentRecord, ModelStore

            test = payload.get("test", {})
            ModelStore().record_experiment(
                ExperimentRecord(
                    checkpoint_id=checkpoint_id,
                    dataset_name=(self.window.dataset.name if self.window.dataset else "unknown"),
                    model_config=asdict(self.window.model_config),
                    training_config=asdict(self.window.training_config),
                    metrics=test,
                )
            )
        except Exception as exc:  # noqa: BLE001 - history recording must not break training
            history_error = str(exc)
        self.window.experiment_history_view.refresh()
        status = "cancelled" if payload.get("cancelled") else "finished"
        self.status_label.setText(f"Training {status}")
        if history_error:
            self.window.set_status(
                f"Training {status}; experiment history was not recorded: {history_error}"
            )
        else:
            self.window.set_status(f"Training {status}")

    def _on_error(self, message: str) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Error")
        self.window.set_status(f"Training error: {message}")
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.critical(self, "Training error", message)
