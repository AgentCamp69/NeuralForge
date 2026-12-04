"""Training loop with validation, checkpointing, cancellation, and progress callbacks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from neuralforge.core.config import ModelConfig, TrainingConfig
from neuralforge.core.losses import default_loss, make_loss
from neuralforge.core.runtime import resolve_device, seed_everything
from neuralforge.data import DatasetBundle
from neuralforge.layers import FeedForwardNetwork
from neuralforge.metrics import EvaluationResult, evaluate_predictions
from neuralforge.optimizers import create_optimizer
from neuralforge.storage import Checkpoint, save_checkpoint

ProgressCallback = Callable[[int, dict[str, float | str]], None]


@dataclass(slots=True)
class TrainingHistory:
    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    train_metric: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_metric: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)

    def snapshot(self) -> dict[str, list[float | int]]:
        return {
            "epochs": self.epochs,
            "train_loss": self.train_loss,
            "train_metric": self.train_metric,
            "val_loss": self.val_loss,
            "val_metric": self.val_metric,
            "learning_rate": self.learning_rate,
        }


@dataclass(slots=True)
class TrainingResult:
    history: TrainingHistory
    test_result: EvaluationResult
    checkpoint_path: Path | None = None
    checkpoint_id: str | None = None
    cancelled: bool = False


class Trainer:
    def __init__(
        self,
        model: FeedForwardNetwork | None = None,
        config: ModelConfig | None = None,
        training_config: TrainingConfig | None = None,
        device: str | torch.device | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        if model is None and config is None:
            raise ValueError("provide either a model or a ModelConfig")
        if model is not None and not isinstance(model, FeedForwardNetwork):
            raise TypeError(
                "model must be a FeedForwardNetwork instance; "
                "pass a ModelConfig through the 'config' argument instead"
            )
        self.model_config = config if model is None else model.config
        self.training_config = training_config if training_config is not None else TrainingConfig()
        self.device = resolve_device(str(device) if device is not None else self.training_config.device)
        self.progress_callback = progress_callback
        seed_everything(self.training_config.seed)
        self.model = (model if model is not None else FeedForwardNetwork(self.model_config)).to(self.device)
        self.loss_function = make_loss(
            self.training_config.loss or default_loss(self.model_config.task),
            self.model_config.task,
            self.model_config.output_activation,
        )
        self.optimizer = create_optimizer(
            self.model.parameters(),
            self.training_config.optimizer,
            self.training_config.learning_rate,
            self.training_config.weight_decay,
        )
        self.history = TrainingHistory()
        self._cancelled = False

    @property
    def cancelling(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True

    def reset_cancel(self) -> None:
        self._cancelled = False

    def _loader(self, features: np.ndarray, labels: np.ndarray, *, shuffle: bool) -> DataLoader:
        x_tensor = torch.as_tensor(features, device=self.device, dtype=torch.float32)
        if self.model_config.task == "classification":
            y_tensor = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        else:
            y_tensor = torch.as_tensor(labels, device=self.device, dtype=torch.float32).view(-1, 1)
        dataset = TensorDataset(x_tensor, y_tensor)
        return DataLoader(dataset, batch_size=self.training_config.batch_size, shuffle=shuffle)

    def _epoch_step(self, loader: DataLoader, *, train: bool) -> tuple[float, float]:
        """Return mean loss and the task metric for one pass over a loader.

        Metrics are accumulated incrementally so no per-epoch prediction copies
        are kept in memory.
        """
        total_loss = 0.0
        seen = 0
        correct = 0
        squared_error = 0.0
        target_sum = 0.0
        target_square_sum = 0.0
        self.model.train(train)
        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for features, targets in loader:
                if self._cancelled:
                    break
                predictions = self.model(features)
                loss = self.loss_function(predictions, targets)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()
                batch_size = features.size(0)
                total_loss += float(loss.item()) * batch_size
                seen += batch_size
                if self.model_config.task == "classification":
                    correct += int((predictions.argmax(dim=1) == targets).sum().item())
                else:
                    target_values = targets.view(-1)
                    squared_error += float(((predictions.view(-1) - target_values) ** 2).sum().item())
                    target_sum += float(target_values.sum().item())
                    target_square_sum += float((target_values**2).sum().item())
        mean_loss = total_loss / max(seen, 1)
        if self.model_config.task == "classification":
            metric = correct / max(seen, 1)
        else:
            total_variation = target_square_sum - (target_sum**2) / max(seen, 1)
            metric = 1.0 - squared_error / total_variation if total_variation > 1e-12 else 0.0
        return mean_loss, metric

    def evaluate_split(self, x: np.ndarray, y: np.ndarray) -> EvaluationResult:
        """Return metrics for features/labels without training side effects."""
        loader = self._loader(x, y, shuffle=False)
        total_loss = 0.0
        seen = 0
        predictions: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            for features, target in loader:
                outputs = self.model(features)
                loss = self.loss_function(outputs, target)
                total_loss += float(loss.item()) * features.size(0)
                seen += features.size(0)
                predictions.append(self._batch_predictions(outputs))
                targets.append(target.cpu().numpy().ravel())
        if seen == 0:
            raise ValueError("cannot evaluate an empty dataset")
        y_pred = np.concatenate(predictions)
        y_true = np.concatenate(targets)
        class_count = None
        if self.model_config.task == "classification":
            class_count = self.model_config.output_dim
        return evaluate_predictions(
            self.model_config.task, y_true, y_pred, loss=total_loss / seen, class_count=class_count
        )

    @staticmethod
    def _batch_predictions(outputs: torch.Tensor) -> np.ndarray:
        values = outputs.detach().cpu().numpy()
        if values.shape[1] == 1:
            return values.ravel()
        return values.argmax(axis=1)

    def fit(self, dataset: DatasetBundle) -> TrainingResult:
        """Train on training split, validate each epoch, and finish on test split."""
        self.history = TrainingHistory()
        epoch = 0
        train_loader = self._loader(dataset.x_train, dataset.y_train, shuffle=self.training_config.shuffle)
        val_loader = self._loader(dataset.x_val, dataset.y_val, shuffle=False)

        checkpoint_state: dict[str, object] | None = None
        best_state = {name: value.detach().clone() for name, value in self.model.state_dict().items()}

        while epoch < self.training_config.epochs and not self._cancelled:
            epoch += 1
            train_loss, train_metric = self._epoch_step(train_loader, train=True)
            val_loss, val_metric = self._epoch_step(val_loader, train=False)
            last_learning_rate = float(self.optimizer.param_groups[0].get("lr", self.training_config.learning_rate))

            self.history.epochs.append(epoch)
            self.history.train_loss.append(train_loss)
            self.history.train_metric.append(train_metric)
            self.history.val_loss.append(val_loss)
            self.history.val_metric.append(val_metric)
            self.history.learning_rate.append(last_learning_rate)

            if checkpoint_state is None or val_loss < checkpoint_state["val_loss"]:
                checkpoint_state = {"val_loss": val_loss, "epoch": epoch}
                best_state = {name: value.detach().clone() for name, value in self.model.state_dict().items()}

            if self.progress_callback is not None:
                self.progress_callback(
                    epoch,
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "train_metric": train_metric,
                        "val_metric": val_metric,
                        "learning_rate": last_learning_rate,
                    },
                )

        self.model.load_state_dict(best_state)
        test_result = self.evaluate_split(dataset.x_test, dataset.y_test)

        checkpoint_path: Path | None = None
        checkpoint_id: str | None = None
        if not self._cancelled:
            try:
                checkpoint = Checkpoint(
                    model_config=self.model_config,
                    training_config=self.training_config,
                    state_dict={key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()},
                    metrics=test_result.summary(),
                    epoch_count=epoch,
                    dataset_name=dataset.name,
                    feature_names=dataset.feature_names,
                    class_names=dataset.class_names,
                    normalizer_mean=(
                        dataset.normalizer.mean_.tolist() if dataset.normalizer is not None else None
                    ),
                    normalizer_scale=(
                        dataset.normalizer.scale_.tolist() if dataset.normalizer is not None else None
                    ),
                )
                checkpoint_path = save_checkpoint(checkpoint)
                checkpoint_id = checkpoint.checkpoint_id
            except Exception as exc:  # checkpoint failures must not invalidate a trained model
                raise RuntimeError(f"model trained successfully but checkpoint failed: {exc}") from exc

        return TrainingResult(
            history=self.history,
            test_result=test_result,
            checkpoint_path=checkpoint_path,
            checkpoint_id=checkpoint_id,
            cancelled=self._cancelled,
        )
