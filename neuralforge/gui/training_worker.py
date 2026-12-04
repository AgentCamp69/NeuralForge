"""Background training worker that keeps the GUI responsive."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QObject, Signal

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.training import Trainer
from neuralforge.data import DatasetBundle
from neuralforge.layers import FeedForwardNetwork


class TrainingWorker(QObject):
    """Runs Trainer.fit off the GUI thread and emits progress/results."""

    started = Signal()
    finished = Signal(dict)
    error = Signal(str)
    progress = Signal(dict)

    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        dataset: DatasetBundle,
        device: str = "auto",
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.training_config = training_config
        self.dataset = dataset
        self.device = device
        self._trainer: Trainer | None = None

    def run(self) -> None:
        try:
            self.started.emit()
            model = FeedForwardNetwork(self.model_config)
            trainer = Trainer(
                model=model,
                training_config=self.training_config,
                device=self.device,
                progress_callback=self._on_progress,
            )
            self._trainer = trainer
            result = trainer.fit(self.dataset)
            test = asdict(result.test_result)
            if test.get("confusion") is not None:
                # NumPy arrays are not JSON serializable; the GUI stores this payload.
                test["confusion"] = np.asarray(test["confusion"]).tolist()
            payload = {
                "cancelled": result.cancelled,
                "epochs": len(result.history.epochs),
                "test": test,
                "checkpoint": str(result.checkpoint_path) if result.checkpoint_path else None,
                "checkpoint_id": result.checkpoint_id,
                "history": result.history.snapshot(),
            }
            self.finished.emit(payload)
        except Exception as exc:  # noqa: BLE001 - surface errors to the UI
            self.error.emit(str(exc))

    def _on_progress(self, epoch: int, values: dict) -> None:
        self.progress.emit({"epoch": epoch, **values})

    def cancel(self) -> None:
        if self._trainer is not None:
            self._trainer.cancel()
