"""Validated, serializable experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Task = Literal["classification", "regression"]
ActivationName = Literal["relu", "sigmoid", "tanh", "softmax"]
OptimizerName = Literal["sgd", "adam"]
LossName = Literal["cross_entropy", "mse"]


@dataclass(slots=True)
class ModelConfig:
    input_dim: int
    output_dim: int
    hidden_dims: tuple[int, ...] = (64, 32)
    activation: ActivationName = "relu"
    output_activation: Literal["none", "sigmoid", "softmax"] = "none"
    task: Task = "classification"

    def __post_init__(self) -> None:
        self.hidden_dims = tuple(self.hidden_dims)
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.task == "classification" and self.output_dim < 2:
            raise ValueError("classification requires at least two output classes")
        if self.task == "regression" and self.output_dim != 1:
            raise ValueError("regression currently requires one output")
        if any(width <= 0 for width in self.hidden_dims):
            raise ValueError("hidden layer widths must be positive")
        if self.activation not in ("relu", "sigmoid", "tanh", "softmax"):
            raise ValueError(f"unsupported activation: {self.activation}")
        if self.output_activation not in ("none", "sigmoid", "softmax"):
            raise ValueError(f"unsupported output activation: {self.output_activation}")
        if self.task not in ("classification", "regression"):
            raise ValueError(f"unsupported task: {self.task}")

    @property
    def architecture(self) -> tuple[int, ...]:
        return (self.input_dim, *self.hidden_dims, self.output_dim)


@dataclass(slots=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    optimizer: OptimizerName = "adam"
    loss: LossName | None = None
    weight_decay: float = 0.0
    device: str = "auto"
    seed: int = 42
    shuffle: bool = True

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.optimizer not in ("sgd", "adam"):
            raise ValueError(f"unsupported optimizer: {self.optimizer}")
        if self.loss not in (None, "cross_entropy", "mse"):
            raise ValueError(f"unsupported loss: {self.loss}")
        if self.seed < 0:
            raise ValueError("seed cannot be negative")
