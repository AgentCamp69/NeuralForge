"""Loss functions for supported machine learning tasks."""

from __future__ import annotations

import torch
from torch import nn

from .config import LossName, Task


class SoftmaxCrossEntropyLoss(nn.Module):
    """Cross-entropy for models that already emit softmax probabilities.

    ``torch.nn.CrossEntropyLoss`` expects raw logits and applies ``log_softmax``
    internally. Using it on probabilities would apply the logarithm twice, so
    this module consumes probabilities directly.
    """

    def forward(self, probabilities: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probabilities = torch.log(probabilities.clamp_min(1e-12))
        return nn.functional.nll_loss(log_probabilities, target)


def default_loss(task: Task) -> LossName:
    return "cross_entropy" if task == "classification" else "mse"


def make_loss(
    name: LossName,
    task: Task = "classification",
    output_activation: str = "none",
) -> nn.Module:
    """Build a loss module compatible with the model's output activation."""
    if name == "cross_entropy":
        if task != "classification":
            raise ValueError("cross-entropy requires a classification task")
        if output_activation == "none":
            return nn.CrossEntropyLoss()
        if output_activation == "softmax":
            return SoftmaxCrossEntropyLoss()
        raise ValueError(
            "cross-entropy needs a linear or softmax output; "
            f"got output activation {output_activation!r}"
        )
    if name == "mse":
        if task != "regression":
            raise ValueError("mean squared error requires a regression task")
        if output_activation != "none":
            raise ValueError(
                f"mean squared error requires a linear output, got {output_activation!r}"
            )
        return nn.MSELoss()
    raise ValueError(f"unsupported loss: {name}")
