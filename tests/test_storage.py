from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.training import Trainer
from neuralforge.data import load_builtin
from neuralforge.storage import (
    Checkpoint,
    ExperimentRecord,
    ModelStore,
    load_checkpoint,
    restore_model,
    save_checkpoint,
)


def test_checkpoint_roundtrip_preserves_metadata(tmp_path: Path) -> None:
    checkpoint = Checkpoint(
        model_config=ModelConfig(input_dim=4, output_dim=3),
        training_config=TrainingConfig(epochs=5, seed=1),
        state_dict={"weight": torch.ones(3, 4)},
        metrics={"accuracy": 0.9},
        epoch_count=3,
        dataset_name="Iris",
        feature_names=("a", "b", "c", "d"),
        class_names=("one", "two", "three"),
        normalizer_mean=[0.1, 0.2, 0.3, 0.4],
        normalizer_scale=[1.0, 1.0, 1.0, 1.0],
    )
    saved = save_checkpoint(checkpoint, directory=tmp_path)
    loaded = load_checkpoint(saved, directory=tmp_path)

    assert loaded.dataset_name == "Iris"
    assert loaded.feature_names == ("a", "b", "c", "d")
    assert loaded.class_names == ("one", "two", "three")
    assert loaded.normalizer_mean == [0.1, 0.2, 0.3, 0.4]
    assert loaded.metrics["accuracy"] == 0.9
    torch.testing.assert_close(loaded.state_dict["weight"], torch.ones(3, 4))


def test_trained_checkpoint_carries_dataset_metadata(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = load_builtin("iris", seed=1)
    trainer = Trainer(
        config=ModelConfig(input_dim=dataset.input_dim, output_dim=dataset.output_dim),
        training_config=TrainingConfig(epochs=3, device="cpu", seed=1),
    )
    result = trainer.fit(dataset)
    assert result.checkpoint_path is not None

    checkpoint = load_checkpoint(result.checkpoint_path, directory=tmp_path / ".neuralforge" / "models")
    assert checkpoint.dataset_name == "Iris"
    assert checkpoint.feature_names == dataset.feature_names
    assert checkpoint.class_names == dataset.class_names
    assert checkpoint.normalizer_mean is not None
    assert len(checkpoint.normalizer_mean) == dataset.input_dim


def test_restored_model_predicts_on_raw_features(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = load_builtin("iris", seed=1)
    trainer = Trainer(
        config=ModelConfig(input_dim=dataset.input_dim, output_dim=dataset.output_dim),
        training_config=TrainingConfig(epochs=5, device="cpu", seed=1),
    )
    result = trainer.fit(dataset)
    checkpoint = load_checkpoint(result.checkpoint_path, directory=tmp_path / ".neuralforge" / "models")
    restored = restore_model(checkpoint)

    predictions = restored.predict(dataset.x_test)
    assert predictions.shape == (len(dataset.y_test),)
    assert set(np.unique(predictions)).issubset(set(range(dataset.output_dim)))
    assert restored.metadata["dataset_name"] == "Iris"


def test_experiment_history_roundtrip(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    assert store.experiment_history() == []
    store.record_experiment(
        ExperimentRecord(
            checkpoint_id="abc123",
            dataset_name="Iris",
            model_config={"task": "classification"},
            training_config={"epochs": 5},
            metrics={"accuracy": 0.91},
        )
    )
    store.record_experiment(
        ExperimentRecord(
            checkpoint_id="def456",
            dataset_name="Moons",
            model_config={"task": "classification"},
            training_config={"epochs": 7},
            metrics={"accuracy": 0.88},
        )
    )
    history = store.experiment_history()
    assert len(history) == 2
    assert history[0].checkpoint_id == "abc123"
    assert history[1].dataset_name == "Moons"


def test_load_missing_checkpoint_raises(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    try:
        store.load_checkpoint("does-not-exist")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")
