"""Model serialization and experiment-history persistence."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from neuralforge.core.config import ModelConfig, TrainingConfig
from neuralforge.data.normalizer import StandardNormalizer

#: How long an orphaned metadata sidecar is left alone before it is deleted.
#: A checkpoint being written right now has its metadata on disk first.
_ORPHAN_GRACE_SECONDS = 300.0


@dataclass(slots=True)
class Checkpoint:
    model_config: ModelConfig
    training_config: TrainingConfig
    state_dict: dict[str, torch.Tensor]
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    epoch_count: int = 0
    dataset_name: str = ""
    feature_names: tuple[str, ...] = ()
    class_names: tuple[str, ...] | None = None
    normalizer_mean: list[float] | None = None
    normalizer_scale: list[float] | None = None
    created_at: str = ""


@dataclass(slots=True)
class ExperimentRecord:
    checkpoint_id: str
    dataset_name: str
    model_config: dict[str, Any]
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())


def _mtime(path: Path) -> float:
    """Modification time of a path, or 0.0 when it cannot be read."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _resolve_directory(directory: str | Path | None) -> Path:
    """Checkpoint directory for a store, without creating it."""
    if directory is None:
        return Path.cwd() / ".neuralforge" / "models"
    return Path(directory)


def _validate_retention(keep: int | None) -> int | None:
    """Check a retention limit; `None` disables pruning."""
    if keep is None:
        return None
    if keep < 1:
        raise ValueError("retention must be at least 1")
    return int(keep)


def _created_at(path: Path) -> float:
    """Creation time of a checkpoint, read from its metadata sidecar.

    The sidecar is authoritative because file modification times are coarse and
    change when a checkpoint is copied or restored. Older checkpoints written
    before the timestamp was recorded fall back to their modification time.
    """
    sidecar = path.with_suffix(".json")
    try:
        with sidecar.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return _mtime(path)
    stamp = payload.get("created_at")
    if isinstance(stamp, str) and stamp:
        try:
            return datetime.datetime.fromisoformat(stamp).timestamp()
        except ValueError:
            pass
    return _mtime(path)


def _ordered_checkpoints(directory: Path) -> list[Path]:
    """Checkpoint files in a directory, newest first.

    The creation timestamp decides the order; the file name breaks ties so the
    result is stable when several checkpoints share a timestamp.
    """
    paths = sorted(directory.glob("*.ckpt"), key=lambda path: (_created_at(path), path.name))
    return list(reversed(paths))


def _json_default(value: Any) -> Any:
    """Convert NumPy values so experiment payloads stay JSON serializable."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _atomic_write_text(path: Path, text: str) -> None:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(directory))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        shutil.move(temporary_name, str(path))
    finally:
        try:
            Path(temporary_name).unlink(missing_ok=True)
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, default=_json_default))


class ModelStore:
    """Durable checkpoints and experiment records stored locally.

    The retention policy is the number of newest checkpoints the store keeps on
    disk. It is persisted in the store directory, so a limit set once applies to
    every later save — from the GUI or from the Python API — without the caller
    having to prune by hand. `None` keeps every checkpoint.

    The `retention` argument overrides the persisted policy for this store
    instance only; it is not written back to disk.
    """

    def __init__(self, directory: str | Path | None = None, retention: int | None = None) -> None:
        self.directory = _resolve_directory(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.history_path = self.directory / "experiments.jsonl"
        # `.nforge` keeps the store settings apart from the `*.json` metadata
        # sidecars that sit beside every checkpoint.
        self.settings_path = self.directory / "settings.nforge"
        self._settings = self._read_settings()
        self._retention_override = _validate_retention(retention)

    def _read_settings(self) -> dict[str, Any]:
        if not self.settings_path.exists():
            return {}
        try:
            with self.settings_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @property
    def retention(self) -> int | None:
        """Newest checkpoints kept on disk, or `None` when nothing is pruned."""
        if self._retention_override is not None:
            return self._retention_override
        value = self._settings.get("retention")
        return value if isinstance(value, int) and value >= 1 else None

    def set_retention(self, keep: int | None) -> None:
        """Persist the retention policy; `None` disables pruning."""
        keep = _validate_retention(keep)
        if keep is None:
            self._settings.pop("retention", None)
        else:
            self._settings["retention"] = keep
        _atomic_write_json(self.settings_path, self._settings)

    def save_checkpoint(self, checkpoint: Checkpoint) -> Path:
        path = self.directory / f"{checkpoint.checkpoint_id}.ckpt"
        if not checkpoint.created_at:
            checkpoint.created_at = datetime.datetime.now().isoformat(timespec="microseconds")
        payload = {
            "checkpoint_id": checkpoint.checkpoint_id,
            "created_at": checkpoint.created_at,
            "epoch_count": checkpoint.epoch_count,
            "model_config": asdict(checkpoint.model_config),
            "training_config": asdict(checkpoint.training_config),
            "metrics": checkpoint.metrics,
            "dataset_name": checkpoint.dataset_name,
            "feature_names": list(checkpoint.feature_names),
            "class_names": list(checkpoint.class_names) if checkpoint.class_names else None,
            "normalizer_mean": checkpoint.normalizer_mean,
            "normalizer_scale": checkpoint.normalizer_scale,
        }
        _atomic_write_json(path.with_suffix(".json"), payload)
        tensors = {
            key: value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            for key, value in checkpoint.state_dict.items()
        }
        torch.save({key: value.detach().cpu().clone() for key, value in tensors.items()}, path)
        if self.retention is not None:
            self.prune_checkpoints(self.retention)
        return path

    def load_checkpoint(self, checkpoint_id: str | Path) -> Checkpoint:
        source = Path(checkpoint_id)
        if not source.exists() and not str(source).endswith(".ckpt"):
            source = self.directory / f"{checkpoint_id}.ckpt"
        json_path = source.with_suffix(".json")
        try:
            with json_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"checkpoint not found: {source}") from exc
        model_config = ModelConfig(**metadata["model_config"])
        training_config = TrainingConfig(**metadata["training_config"])
        state_dict = torch.load(source, map_location="cpu", weights_only=True)
        class_names = metadata.get("class_names")
        return Checkpoint(
            model_config=model_config,
            training_config=training_config,
            state_dict=state_dict,
            metrics=metadata.get("metrics", {}),
            checkpoint_id=metadata["checkpoint_id"],
            epoch_count=int(metadata.get("epoch_count", 0)),
            dataset_name=metadata.get("dataset_name", ""),
            feature_names=tuple(metadata.get("feature_names", [])),
            class_names=tuple(class_names) if class_names else None,
            normalizer_mean=metadata.get("normalizer_mean"),
            normalizer_scale=metadata.get("normalizer_scale"),
            created_at=str(metadata.get("created_at", "")),
        )

    def record_experiment(self, record: ExperimentRecord) -> None:
        line = json.dumps(asdict(record), sort_keys=True, default=_json_default)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def experiment_history(self) -> list[ExperimentRecord]:
        records: list[ExperimentRecord] = []
        if not self.history_path.exists():
            return records
        with self.history_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(ExperimentRecord(**json.loads(line)))
        return records

    def prune_checkpoints(self, keep: int) -> list[str]:
        """Delete the oldest checkpoints beyond `keep` and their history rows.

        Checkpoints are ordered by modification time, so the newest runs survive.
        The matching experiment-history rows are dropped as well, so the history
        never points at a checkpoint that no longer exists. Orphaned metadata
        sidecars — a save interrupted before the tensor file was written — are
        removed too.

        Returns the ids of the removed checkpoints.
        """
        if keep < 0:
            raise ValueError("keep must be non-negative")
        self._prune_orphans()
        checkpoints = list(reversed(_ordered_checkpoints(self.directory)))
        if len(checkpoints) <= keep:
            return []
        stale = checkpoints[: len(checkpoints) - keep]
        removed: list[str] = []
        for path in stale:
            checkpoint_id = path.stem
            for target in (path, path.with_suffix(".json")):
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
            removed.append(checkpoint_id)
        self._prune_history(removed)
        return removed

    def _prune_orphans(self) -> None:
        """Delete metadata sidecars that have no tensor file beside them.

        Sidecars touched very recently are left alone: a checkpoint that is being
        written right now has its metadata on disk before its tensor file.
        """
        now = time.time()
        for sidecar in self.directory.glob("*.json"):
            if sidecar.with_suffix(".ckpt").exists():
                continue
            if now - _mtime(sidecar) < _ORPHAN_GRACE_SECONDS:
                continue
            try:
                sidecar.unlink()
            except OSError:
                pass

    def _prune_history(self, removed_ids: list[str]) -> None:
        if not removed_ids or not self.history_path.exists():
            return
        removed = set(removed_ids)
        kept: list[str] = []
        with self.history_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    kept.append(stripped)
                    continue
                reference = str(payload.get("checkpoint_id", ""))
                if reference in removed or Path(reference).stem in removed:
                    continue
                kept.append(stripped)
        _atomic_write_text(self.history_path, "".join(f"{line}\n" for line in kept))


def list_checkpoints(directory: str | Path | None = None) -> list[Path]:
    """Checkpoint files in a store, newest first."""
    return _ordered_checkpoints(_resolve_directory(directory))


def save_checkpoint(
    checkpoint: Checkpoint,
    directory: str | Path | None = None,
    retention: int | None = None,
) -> Path:
    """Write a checkpoint to a store.

    `retention` overrides the store's persisted policy for this write only.
    """
    return ModelStore(directory, retention=retention).save_checkpoint(checkpoint)


def load_checkpoint(
    checkpoint_id: str | Path,
    directory: str | Path | None = None,
) -> Checkpoint:
    return ModelStore(directory).load_checkpoint(checkpoint_id)


@dataclass(slots=True)
class RestoredModel:
    """A trained model ready to predict, with its saved normalizer applied."""

    model: Any
    normalizer: StandardNormalizer | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.generic]:
        """Predict class labels (classification) or values (regression)."""
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if self.normalizer is not None:
            x = self.normalizer.transform(x)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(torch.from_numpy(x))
        values = outputs.numpy()
        if values.shape[1] == 1:
            return values.ravel()
        return values.argmax(axis=1)


def restore_model(checkpoint: Checkpoint) -> RestoredModel:
    """Rebuild a runnable model from a checkpoint, including its normalizer."""
    from neuralforge.layers import FeedForwardNetwork

    model = FeedForwardNetwork(checkpoint.model_config)
    model.load_state_dict(checkpoint.state_dict)
    normalizer = None
    if checkpoint.normalizer_mean is not None and checkpoint.normalizer_scale is not None:
        normalizer = StandardNormalizer(
            mean_=torch.tensor(checkpoint.normalizer_mean, dtype=torch.float32).numpy(),
            scale_=torch.tensor(checkpoint.normalizer_scale, dtype=torch.float32).numpy(),
        )
    metadata = {
        "checkpoint_id": checkpoint.checkpoint_id,
        "dataset_name": checkpoint.dataset_name,
        "feature_names": checkpoint.feature_names,
        "class_names": checkpoint.class_names,
        "epoch_count": checkpoint.epoch_count,
        "created_at": checkpoint.created_at,
        "metrics": checkpoint.metrics,
    }
    return RestoredModel(model=model, normalizer=normalizer, metadata=metadata)
