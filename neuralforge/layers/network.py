"""Configurable feedforward networks implemented with PyTorch."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from neuralforge.core.config import ActivationName, ModelConfig


def activation_layer(name: ActivationName | Literal["none"]) -> nn.Module:
    """Create a fresh activation module with an explicit softmax dimension."""
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    if name == "softmax":
        return nn.Softmax(dim=-1)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unsupported activation: {name}")


class FeedForwardNetwork(nn.Module):
    """A fully connected network for tabular classification or regression."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        modules: list[nn.Module] = []
        previous_width = config.input_dim
        for width in config.hidden_dims:
            modules.extend((nn.Linear(previous_width, width), activation_layer(config.activation)))
            previous_width = width
        modules.append(nn.Linear(previous_width, config.output_dim))
        if config.output_activation != "none":
            modules.append(activation_layer(config.output_activation))
        self.network = nn.Sequential(*modules)

    @property
    def architecture(self) -> tuple[int, ...]:
        return (self.config.input_dim, *self.config.hidden_dims, self.config.output_dim)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(
                f"expected features with shape (batch, {self.config.input_dim}), got {tuple(features.shape)}"
            )
        return self.network(features)
