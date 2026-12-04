"""CUDA availability and acceleration checks.

These tests are skipped automatically on machines without an NVIDIA GPU, so the
suite still runs on CPU-only hardware.
"""

from __future__ import annotations

import pytest
import torch

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.runtime import resolve_device
from neuralforge.core.training import Trainer
from neuralforge.data import load_builtin
from neuralforge.layers import FeedForwardNetwork

cuda_available = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not cuda_available, reason="CUDA is not available")


def test_auto_device_selects_cuda_when_available() -> None:
    device = resolve_device("auto")
    expected = "cuda" if cuda_available else "cpu"
    assert device.type == expected


def test_cuda_request_without_gpu_raises_clear_error() -> None:
    if cuda_available:
        pytest.skip("CUDA is available on this machine")
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device("cuda")


@requires_cuda
def test_cuda_training_runs_and_produces_metrics() -> None:
    dataset = load_builtin("moons", seed=3, samples=400)
    trainer = Trainer(
        config=ModelConfig(input_dim=dataset.input_dim, output_dim=dataset.output_dim, hidden_dims=(16, 8)),
        training_config=TrainingConfig(epochs=20, batch_size=32, learning_rate=0.01, device="cuda", seed=3),
    )
    assert trainer.device.type == "cuda"
    result = trainer.fit(dataset)
    assert result.test_result.accuracy > 0.8
    assert result.test_result.sample_count == len(dataset.y_test)


@requires_cuda
def test_cuda_model_parameters_stay_on_cuda() -> None:
    dataset = load_builtin("iris", seed=1)
    trainer = Trainer(
        config=ModelConfig(input_dim=4, output_dim=3),
        training_config=TrainingConfig(epochs=2, device="cuda", seed=1),
    )
    trainer.fit(dataset)
    assert all(parameter.is_cuda for parameter in trainer.model.parameters())


@requires_cuda
def test_supplied_model_is_moved_to_cuda() -> None:
    """A caller-provided model must be placed on the requested device."""
    model = FeedForwardNetwork(ModelConfig(input_dim=4, output_dim=3))
    trainer = Trainer(model=model, training_config=TrainingConfig(epochs=1, device="cuda", seed=1))
    assert all(parameter.is_cuda for parameter in trainer.model.parameters())
