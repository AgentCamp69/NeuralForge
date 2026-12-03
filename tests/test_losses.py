from __future__ import annotations

import numpy as np
import pytest
import torch

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.losses import SoftmaxCrossEntropyLoss, make_loss
from neuralforge.core.training import Trainer
from neuralforge.data import normalize_dataset, split_dataset


def test_softmax_cross_entropy_matches_log_softmax_cross_entropy() -> None:
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.2, 1.5, 0.1]])
    target = torch.tensor([0, 1])
    probabilities = torch.softmax(logits, dim=1)
    reference = torch.nn.CrossEntropyLoss()(logits, target)
    direct = SoftmaxCrossEntropyLoss()(probabilities, target)
    torch.testing.assert_close(direct, reference)


def test_cross_entropy_requires_linear_or_softmax_output() -> None:
    with pytest.raises(ValueError, match="linear or softmax output"):
        make_loss("cross_entropy", "classification", "sigmoid")


def test_mse_requires_linear_output() -> None:
    with pytest.raises(ValueError, match="requires a linear output"):
        make_loss("mse", "regression", "softmax")


def test_loss_task_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="regression task"):
        make_loss("mse", "classification")
    with pytest.raises(ValueError, match="classification task"):
        make_loss("cross_entropy", "regression")


def _learnable_dataset(samples: int = 160):
    rng = np.random.default_rng(0)
    features = rng.normal(size=(samples, 2)).astype(np.float32)
    labels = (features[:, 0] > 0).astype(np.int64)
    bundle = split_dataset(features, labels, task="classification", seed=1)
    return normalize_dataset(bundle)


@pytest.mark.parametrize("output_activation", ["none", "softmax"])
def test_training_converges_for_each_supported_classification_output(output_activation: str) -> None:
    dataset = _learnable_dataset()
    trainer = Trainer(
        config=ModelConfig(
            input_dim=2,
            hidden_dims=(16,),
            output_dim=2,
            output_activation=output_activation,
            task="classification",
        ),
        training_config=TrainingConfig(epochs=60, batch_size=32, learning_rate=0.05, seed=1),
    )
    result = trainer.fit(dataset)
    assert result.test_result.accuracy > 0.85
    assert result.history.train_loss[-1] < result.history.train_loss[0]


def test_incompatible_loss_for_task_is_reported() -> None:
    with pytest.raises(ValueError, match="regression task"):
        Trainer(
            config=ModelConfig(input_dim=2, hidden_dims=(4,), output_dim=2, task="classification"),
            training_config=TrainingConfig(epochs=1, loss="mse"),
        )
