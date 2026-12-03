"""Model serialization and experiment-history persistence."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from neuralforge.core.config import ModelConfig, TrainingConfig


@dataclass(slots=True)
class Checkpoint:
    model_config: ModelConfig
    training_config: TrainingConfig
    state_dict: dict[str, torch.Tensor]
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    epoch_count: int = 0


@dataclass(slots=True)
class ExperimentRecord:
    checkpoint_id: str
    dataset_name: str
    model_config: dict[str, Any]
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(directory))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        shutil.move(temporary_name, str(path))
    finally:
        try:
            Path(temporary_name).unlink(missing_ok=True)
        except OSError:
            pass


class ModelStore:
    """Durable checkpoints and experiment records stored locally."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory or Path.cwd() / ".neuralforge" / "models")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.history_path = self.directory / "experiments.jsonl"

    def save_checkpoint(self, checkpoint: Checkpoint) -> Path:
        path = self.directory / f"{checkpoint.checkpoint_id}.ckpt"
        payload = {
            "checkpoint_id": checkpoint.checkpoint_id,
            "epoch_count": checkpoint.epoch_count,
            "model_config": asdict(checkpoint.model_config),
            "training_config": asdict(checkpoint.training_config),
            "metrics": checkpoint.metrics,
        }
        _atomic_write_json(path.with_suffix(".json"), payload)
        tensors = {
            key: value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            for key, value in checkpoint.state_dict.items()
        }
        torch.save({key: value.detach().cpu().clone() for key, value in tensors.items()}, path)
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
        return Checkpoint(
            model_config=model_config,
            training_config=training_config,
            state_dict=state_dict,
            metrics=metadata.get("metrics", {}),
            checkpoint_id=metadata["checkpoint_id"],
            epoch_count=int(metadata.get("epoch_count", 0)),
        )

    def record_experiment(self, record: ExperimentRecord) -> None:
        line = json.dumps(asdict(record), sort_keys=True)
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


def save_checkpoint(checkpoint: Checkpoint, directory: str | Path | None = None) -> Path:
    return ModelStore(directory).save_checkpoint(checkpoint)


def load_checkpoint(
    checkpoint_id: str | Path,
    directory: str | Path | None = None,
) -> Checkpoint:
    return ModelStore(directory).load_checkpoint(checkpoint_id)
