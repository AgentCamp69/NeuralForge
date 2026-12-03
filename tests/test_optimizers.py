from __future__ import annotations

import pytest
import torch

from neuralforge.core.losses import default_loss, make_loss
from neuralforge.optimizers import create_optimizer


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_optimizer_updates_parameters(name: str) -> None:
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = create_optimizer([parameter], name, learning_rate=0.1)
    loss = (parameter - 1.0).pow(2).sum()
    loss.backward()
    optimizer.step()
    assert parameter.item() < 2.0
    optimizer.zero_grad(set_to_none=False)
    assert parameter.grad is not None
    torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))


def test_sgd_follows_analytical_gradient() -> None:
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = create_optimizer([parameter], "sgd", learning_rate=0.25)
    parameter.grad = torch.tensor([4.0])
    optimizer.step()
    assert parameter.item() == pytest.approx(1.0)


def test_losses_have_expected_values() -> None:
    cross_entropy = make_loss(default_loss("classification"), "classification")
    logits = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
    assert cross_entropy(logits, torch.tensor([0, 1])).item() < 0.001
    mse = make_loss(default_loss("regression"), "regression")
    assert mse(torch.tensor([1.0, 3.0]), torch.tensor([0.0, 1.0])).item() == pytest.approx(2.5)


def test_unknown_optimizer_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported optimizer"):
        create_optimizer([], "unknown", 0.1)
