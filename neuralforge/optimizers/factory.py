"""Optimizer construction from experiment settings."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from neuralforge.core.config import OptimizerName


def create_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    name: OptimizerName,
    learning_rate: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning rate must be positive and weight decay non-negative")
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"unsupported optimizer: {name}")
