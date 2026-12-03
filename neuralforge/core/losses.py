"""Loss functions for supported machine learning tasks."""

from __future__ import annotations

from torch import nn

from .config import LossName, Task


def make_loss(name: LossName) -> nn.Module:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss()
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"unsupported loss: {name}")


def default_loss(task: Task) -> LossName:
    return "cross_entropy" if task == "classification" else "mse"
