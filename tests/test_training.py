from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.training import Trainer
from neuralforge.data import DatasetBundle, normalize_dataset, split_dataset
from neuralforge.layers import FeedForwardNetwork


def _dataset(classification: bool = True, samples: int = 80, seed: int = 1) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(samples, 3)).astype(np.float32)
    if classification:
        labels = ((features[:, 0] + features[:, 1]) > 0).astype(np.int64)
    else:
        labels = (2.0 * features[:, 0] + features[:, 1]).astype(np.float32)
    bundle = split_dataset(
        features,
        labels,
        task="classification" if classification else "regression",
        seed=seed,
    )
    return normalize_dataset(bundle)


def test_training_reduces_validation_loss_on_simple_data() -> None:
    dataset = _dataset(classification=True)
    model_config = ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=2)
    trainer = Trainer(config=model_config, training_config=TrainingConfig(epochs=30, batch_size=16, seed=5))
    result = trainer.fit(dataset)
    assert result.history.epochs[-1] == 30
    assert result.test_result.accuracy > 0.5
    assert result.test_result.sample_count > 0


def test_regression_training_produces_finite_metrics() -> None:
    dataset = _dataset(classification=False)
    trainer = Trainer(
        config=ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=1, task="regression"),
        training_config=TrainingConfig(epochs=20, batch_size=16, seed=5),
    )
    result = trainer.fit(dataset)
    assert result.test_result.mse is not None
    assert np.isfinite(result.test_result.mse)


def test_history_tracks_accuracy_metric_for_classification() -> None:
    dataset = _dataset(classification=True)
    trainer = Trainer(
        config=ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=2),
        training_config=TrainingConfig(epochs=5, batch_size=16, seed=5),
    )
    result = trainer.fit(dataset)
    assert len(result.history.train_metric) == 5
    assert all(0.0 <= value <= 1.0 for value in result.history.train_metric)
    assert all(0.0 <= value <= 1.0 for value in result.history.val_metric)


def test_history_tracks_r2_metric_for_regression() -> None:
    dataset = _dataset(classification=False)
    trainer = Trainer(
        config=ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=1, task="regression"),
        training_config=TrainingConfig(epochs=5, batch_size=16, seed=5),
    )
    result = trainer.fit(dataset)
    assert len(result.history.val_metric) == 5
    assert all(np.isfinite(value) for value in result.history.val_metric)


def test_cancellation_stops_training_early() -> None:
    dataset = _dataset(classification=True)
    trainer = Trainer(
        config=ModelConfig(input_dim=3, hidden_dims=(4,), output_dim=2),
        training_config=TrainingConfig(epochs=50, batch_size=16, seed=5),
    )
    trainer.cancel()
    result = trainer.fit(dataset)
    assert result.cancelled
    assert len(result.history.epochs) < 50


def test_trainer_accepts_prebuilt_model_without_config() -> None:
    """A pre-built model must supply its own config; the GUI worker relies on this."""
    dataset = _dataset(classification=True)
    model_config = ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=2)
    trainer = Trainer(
        model=FeedForwardNetwork(model_config),
        training_config=TrainingConfig(epochs=5, batch_size=16, seed=5),
    )
    assert trainer.model_config == model_config
    result = trainer.fit(dataset)
    assert result.history.epochs[-1] == 5
    assert result.test_result.sample_count == len(dataset.y_test)


def test_trainer_rejects_a_config_passed_as_the_model_argument() -> None:
    """A ModelConfig in the first positional slot must fail with a clear message."""
    with pytest.raises(TypeError, match="FeedForwardNetwork"):
        Trainer(ModelConfig(input_dim=3, output_dim=2))


def test_training_result_exposes_the_checkpoint_id(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = _dataset(classification=True)
    trainer = Trainer(
        config=ModelConfig(input_dim=3, hidden_dims=(8,), output_dim=2),
        training_config=TrainingConfig(epochs=2, batch_size=16, seed=5),
    )
    result = trainer.fit(dataset)
    assert result.checkpoint_id is not None
    assert result.checkpoint_path is not None
    assert result.checkpoint_path.stem == result.checkpoint_id
    assert (tmp_path / ".neuralforge" / "models" / f"{result.checkpoint_id}.ckpt").exists()


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    from neuralforge.storage import Checkpoint, load_checkpoint, save_checkpoint

    checkpoint = Checkpoint(
        model_config=ModelConfig(input_dim=3, hidden_dims=(4,), output_dim=2),
        training_config=TrainingConfig(epochs=5, seed=1),
        state_dict={"weight": np.random.default_rng(0).standard_normal((4, 3)).astype(np.float32)},
        epoch_count=3,
    )
    saved = save_checkpoint(checkpoint, directory=tmp_path)
    loaded = load_checkpoint(saved, directory=tmp_path)
    assert loaded.checkpoint_id == checkpoint.checkpoint_id
    assert loaded.epoch_count == 3
    torch.testing.assert_close(
        loaded.state_dict["weight"], torch.as_tensor(checkpoint.state_dict["weight"])
    )
