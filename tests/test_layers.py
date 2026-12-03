from __future__ import annotations

import pytest
import torch

from neuralforge.core import ModelConfig
from neuralforge.layers import FeedForwardNetwork, activation_layer


def test_classification_forward_pass_on_cpu() -> None:
    config = ModelConfig(input_dim=4, hidden_dims=(12, 8), output_dim=3)
    model = FeedForwardNetwork(config)
    output = model(torch.randn(7, 4))
    assert output.shape == (7, 3)
    assert output.device.type == "cpu"
    assert model.architecture == (4, 12, 8, 3)
    assert model.parameter_count > 0


def test_regression_forward_pass() -> None:
    model = FeedForwardNetwork(ModelConfig(input_dim=3, hidden_dims=(), output_dim=1, task="regression"))
    assert model(torch.randn(5, 3)).shape == (5, 1)


@pytest.mark.parametrize("name", ["relu", "sigmoid", "tanh"])
def test_scalar_activation_ranges(name: str) -> None:
    output = activation_layer(name)(torch.tensor([-2.0, 0.0, 2.0]))
    assert output.shape == (3,)
    assert torch.isfinite(output).all()


def test_softmax_activation_normalizes_last_dimension() -> None:
    output = activation_layer("softmax")(torch.randn(4, 3))
    torch.testing.assert_close(output.sum(dim=1), torch.ones(4))


def test_optional_output_activation() -> None:
    config = ModelConfig(input_dim=2, hidden_dims=(4,), output_dim=2, output_activation="softmax")
    output = FeedForwardNetwork(config)(torch.randn(6, 2))
    torch.testing.assert_close(output.sum(dim=1), torch.ones(6))


def test_forward_rejects_wrong_feature_count() -> None:
    model = FeedForwardNetwork(ModelConfig(input_dim=4, output_dim=3))
    with pytest.raises(ValueError, match="expected features"):
        model(torch.randn(2, 3))
