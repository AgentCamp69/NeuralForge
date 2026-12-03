from __future__ import annotations

import numpy as np
import pytest
import torch

from neuralforge.core import ModelConfig, TrainingConfig, resolve_device, seed_everything


def test_model_config_validates_dimensions() -> None:
    with pytest.raises(ValueError, match="input_dim"):
        ModelConfig(input_dim=0, output_dim=2)
    with pytest.raises(ValueError, match="at least two"):
        ModelConfig(input_dim=2, output_dim=1, task="classification")
    with pytest.raises(ValueError, match="one output"):
        ModelConfig(input_dim=2, output_dim=2, task="regression")
    with pytest.raises(ValueError, match="widths"):
        ModelConfig(input_dim=2, output_dim=2, hidden_dims=(8, 0))


def test_training_config_defaults_to_automatic_loss() -> None:
    config = TrainingConfig(epochs=5, batch_size=4)
    assert config.loss is None
    assert config.device == "auto"
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=0)


def test_cpu_device_is_always_available() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda"}


def test_seed_reproduces_numpy_and_torch_values() -> None:
    seed_everything(19)
    first = (np.random.random(3), torch.rand(3))
    seed_everything(19)
    second = (np.random.random(3), torch.rand(3))
    np.testing.assert_array_equal(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])
