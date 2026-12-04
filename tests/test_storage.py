from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.core.training import Trainer
from neuralforge.data import load_builtin
from neuralforge.storage import (
    Checkpoint,
    ExperimentRecord,
    ModelStore,
    list_checkpoints,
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


def _store_checkpoints(store: ModelStore, count: int) -> list[str]:
    """Save `count` checkpoints with distinct, increasing creation times."""
    ids: list[str] = []
    for index in range(count):
        checkpoint = Checkpoint(
            model_config=ModelConfig(input_dim=4, output_dim=3),
            training_config=TrainingConfig(epochs=1, seed=index),
            state_dict={"weight": torch.zeros(2, 4)},
            checkpoint_id=f"ckpt{index:02d}",
            created_at=datetime.datetime(2026, 1, 1, 0, 0, index).isoformat(),
        )
        store.save_checkpoint(checkpoint)
        store.record_experiment(
            ExperimentRecord(
                checkpoint_id=checkpoint.checkpoint_id,
                dataset_name="Iris",
                model_config={"task": "classification"},
                training_config={"epochs": 1},
                metrics={"accuracy": 0.9},
            )
        )
        ids.append(checkpoint.checkpoint_id)
    return ids


def test_prune_checkpoints_keeps_the_newest_and_drops_history_rows(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    ids = _store_checkpoints(store, 4)

    removed = store.prune_checkpoints(keep=2)

    assert removed == ids[:2]
    assert sorted(path.stem for path in tmp_path.glob("*.ckpt")) == ids[2:]
    assert sorted(path.stem for path in tmp_path.glob("*.json")) == ids[2:]
    assert [record.checkpoint_id for record in store.experiment_history()] == ids[2:]


def test_prune_checkpoints_is_a_no_op_below_the_limit(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    ids = _store_checkpoints(store, 2)

    assert store.prune_checkpoints(keep=5) == []
    assert sorted(path.stem for path in tmp_path.glob("*.ckpt")) == ids
    assert len(store.experiment_history()) == 2


def test_prune_checkpoints_can_clear_the_store(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    ids = _store_checkpoints(store, 2)

    assert store.prune_checkpoints(keep=0) == ids
    assert list(tmp_path.glob("*.ckpt")) == []
    assert list(tmp_path.glob("*.json")) == []
    assert store.experiment_history() == []


def test_prune_checkpoints_rejects_a_negative_limit(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    with pytest.raises(ValueError, match="keep must be non-negative"):
        store.prune_checkpoints(keep=-1)


def test_list_checkpoints_returns_the_newest_first(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    ids = _store_checkpoints(store, 3)

    assert [path.stem for path in list_checkpoints(tmp_path)] == list(reversed(ids))


def test_retention_policy_prunes_on_save_and_keeps_the_newest(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    store.set_retention(2)

    ids = _store_checkpoints(store, 4)

    assert sorted(path.stem for path in tmp_path.glob("*.ckpt")) == ids[2:]
    assert sorted(path.stem for path in tmp_path.glob("*.json")) == ids[2:]
    assert [record.checkpoint_id for record in store.experiment_history()] == ids[2:]


def test_retention_policy_survives_a_new_store_instance(tmp_path: Path) -> None:
    ModelStore(tmp_path).set_retention(3)

    reopened = ModelStore(tmp_path)

    assert reopened.retention == 3


def test_retention_policy_can_be_switched_off(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    store.set_retention(1)
    store.set_retention(None)

    assert ModelStore(tmp_path).retention is None
    ids = _store_checkpoints(store, 3)
    assert sorted(path.stem for path in tmp_path.glob("*.ckpt")) == ids


def test_retention_override_does_not_change_the_persisted_policy(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    store.set_retention(5)

    ModelStore(tmp_path, retention=1).save_checkpoint(
        Checkpoint(
            model_config=ModelConfig(input_dim=4, output_dim=3),
            training_config=TrainingConfig(epochs=1),
            state_dict={"weight": torch.zeros(2, 4)},
            checkpoint_id="override",
        )
    )

    assert ModelStore(tmp_path).retention == 5


def test_retention_policy_rejects_a_limit_below_one(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    with pytest.raises(ValueError, match="retention must be at least 1"):
        store.set_retention(0)


def test_saved_checkpoint_records_its_creation_time(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    checkpoint = Checkpoint(
        model_config=ModelConfig(input_dim=4, output_dim=3),
        training_config=TrainingConfig(epochs=1),
        state_dict={"weight": torch.zeros(2, 4)},
        checkpoint_id="stamped",
    )

    store.save_checkpoint(checkpoint)

    loaded = store.load_checkpoint("stamped")
    assert loaded.created_at
    assert loaded.created_at == checkpoint.created_at


def test_prune_removes_an_orphaned_metadata_sidecar(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    store.set_retention(5)
    _store_checkpoints(store, 1)
    orphan = tmp_path / "orphan.json"
    orphan.write_text(json.dumps({"checkpoint_id": "orphan"}), encoding="utf-8")
    old = 1_700_000_000
    os.utime(orphan, (old, old))

    store.prune_checkpoints(keep=1)

    assert not orphan.exists()
    assert list(tmp_path.glob("*.ckpt"))
    assert store.settings_path.exists()


def test_prune_keeps_a_recently_written_sidecar(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    _store_checkpoints(store, 1)
    orphan = tmp_path / "fresh.json"
    orphan.write_text(json.dumps({"checkpoint_id": "fresh"}), encoding="utf-8")

    store.prune_checkpoints(keep=1)

    assert orphan.exists()


def test_list_checkpoints_does_not_create_the_store_directory(tmp_path: Path) -> None:
    directory = tmp_path / "missing"

    assert list_checkpoints(directory) == []
    assert not directory.exists()


def test_training_run_applies_the_persisted_retention_policy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store = ModelStore()
    store.set_retention(2)
    dataset = load_builtin("iris", seed=1)

    for seed in (1, 2, 3):
        trainer = Trainer(
            config=ModelConfig(input_dim=dataset.input_dim, output_dim=dataset.output_dim),
            training_config=TrainingConfig(epochs=2, device="cpu", seed=seed),
        )
        trainer.fit(dataset)

    checkpoints = list((tmp_path / ".neuralforge" / "models").glob("*.ckpt"))
    assert len(checkpoints) == 2
    assert store.retention == 2
