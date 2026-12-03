from __future__ import annotations

import numpy as np
import pytest

from neuralforge.educational import NumPyFeedForwardNetwork


def _classification_data(seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(100, 2))
    y = ((x[:, 0] + x[:, 1]) > 0).astype(np.int64)
    return x, y


def _regression_data(seed: int = 4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80, 2))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1]
    return x, y


def test_forward_output_shapes() -> None:
    model = NumPyFeedForwardNetwork.build(2, (4,), 2, task="classification", seed=1)
    output = model._forward(np.ones((3, 2)))[0][-1]
    assert output.shape == (3, 2)
    np.testing.assert_allclose(output.sum(axis=1), 1.0)


def test_binary_classification_forward() -> None:
    model = NumPyFeedForwardNetwork.build(2, (4,), 1, task="classification", output_activation="sigmoid", seed=1)
    output = model._forward(np.ones((2, 2)))[0][-1]
    assert output.shape == (2, 1)
    assert np.all((output >= 0) & (output <= 1))


def test_training_reduces_classification_loss() -> None:
    x, y = _classification_data()
    model = NumPyFeedForwardNetwork.build(2, (8,), 2, task="classification", seed=1, learning_rate=0.5)
    losses = model.fit(x, y, epochs=200, batch_size=16, seed=2)
    assert losses[-1] < losses[0]
    predictions = model.predict(x)
    assert predictions.shape == (100,)
    assert predictions.dtype == np.float64


def test_training_reduces_regression_loss() -> None:
    x, y = _regression_data()
    model = NumPyFeedForwardNetwork.build(2, (8,), 1, task="regression", seed=1, learning_rate=0.1)
    losses = model.fit(x, y, epochs=300, batch_size=16, seed=2)
    assert losses[-1] < losses[0]


def test_seed_reproducibility() -> None:
    x, y = _classification_data()
    first = NumPyFeedForwardNetwork.build(2, (6,), 2, task="classification", seed=9, learning_rate=0.5)
    second = NumPyFeedForwardNetwork.build(2, (6,), 2, task="classification", seed=9, learning_rate=0.5)
    first.fit(x, y, epochs=10, seed=1)
    second.fit(x, y, epochs=10, seed=1)
    np.testing.assert_allclose(first.layers[0].weights, second.layers[0].weights)
    np.testing.assert_allclose(first.predict(x), second.predict(x))


def test_invalid_dimensions_are_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        NumPyFeedForwardNetwork.build(0, (4,), 2, task="classification")
    with pytest.raises(ValueError, match="widths"):
        NumPyFeedForwardNetwork.build(2, (0,), 2, task="classification")
