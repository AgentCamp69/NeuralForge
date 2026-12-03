"""Classification and regression evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from neuralforge.data import Task


@dataclass(slots=True)
class EvaluationResult:
    task: Task
    loss: float | None = None
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    confusion: NDArray[np.int64] | None = None
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None
    sample_count: int = 0

    def summary(self, class_names: tuple[str, ...] | None = None) -> dict[str, str | int]:
        values: dict[str, str | int] = {"task": self.task, "samples": self.sample_count}
        if self.loss is not None:
            values["loss"] = f"{self.loss:.6f}"
        if self.accuracy is not None:
            values["accuracy"] = f"{self.accuracy:.4f}"
        if self.precision is not None:
            values["precision_macro"] = f"{self.precision:.4f}"
        if self.recall is not None:
            values["recall_macro"] = f"{self.recall:.4f}"
        if self.f1 is not None:
            values["f1_macro"] = f"{self.f1:.4f}"
        if self.confusion is not None:
            values["confusion_matrix"] = "see table"
        if self.mae is not None:
            values["mae"] = f"{self.mae:.6f}"
        if self.mse is not None:
            values["mse"] = f"{self.mse:.6f}"
        if self.rmse is not None:
            values["rmse"] = f"{self.rmse:.6f}"
        if self.r2 is not None:
            values["r2"] = f"{self.r2:.6f}"
        if self.confusion is not None and class_names is not None and len(class_names) == self.confusion.shape[0]:
            values["classes"] = ", ".join(class_names)
        return values


def evaluate_predictions(
    task: Task,
    y_true: NDArray[np.generic],
    y_pred: NDArray[np.generic],
    *,
    loss: float | None = None,
    class_count: int | None = None,
) -> EvaluationResult:
    """Compute metrics for integer class predictions or continuous outputs."""
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if truth.ndim != 1 or predicted.ndim != 1 or truth.shape != predicted.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    if task == "classification":
        labels = np.arange(class_count) if class_count else None
        return EvaluationResult(
            task=task,
            loss=loss,
            accuracy=float(accuracy_score(truth, predicted)),
            precision=float(precision_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
            recall=float(recall_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
            f1=float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
            confusion=confusion_matrix(truth, predicted, labels=labels),
            sample_count=int(truth.size),
        )
    if task == "regression":
        truth_f = truth.astype(np.float64, copy=False)
        predicted_f = predicted.astype(np.float64, copy=False)
        mse = float(mean_squared_error(truth_f, predicted_f))
        return EvaluationResult(
            task=task,
            loss=loss,
            mae=float(mean_absolute_error(truth_f, predicted_f)),
            mse=mse,
            rmse=float(np.sqrt(mse)),
            r2=float(r2_score(truth_f, predicted_f)),
            sample_count=int(truth.size),
        )
    raise ValueError(f"unsupported task: {task}")
