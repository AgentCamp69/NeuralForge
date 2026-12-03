"""Local dataset loading, deterministic splitting, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_diabetes, load_iris, make_moons
from sklearn.model_selection import train_test_split

from .normalizer import StandardNormalizer

Task = Literal["classification", "regression"]
FloatArray = NDArray[np.float32]
LabelArray = NDArray[np.int64] | FloatArray


@dataclass(slots=True)
class DatasetBundle:
    """Feature and label arrays for train, validation, and test splits."""

    x_train: FloatArray
    y_train: LabelArray
    x_val: FloatArray
    y_val: LabelArray
    x_test: FloatArray
    y_test: LabelArray
    task: Task
    name: str
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...] | None = None
    normalizer: StandardNormalizer | None = None

    def __post_init__(self) -> None:
        if self.task not in ("classification", "regression"):
            raise ValueError(f"unsupported task: {self.task}")
        for split in ("train", "val", "test"):
            x = np.asarray(getattr(self, f"x_{split}"), dtype=np.float32)
            y = np.asarray(getattr(self, f"y_{split}"))
            if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
                raise ValueError(f"invalid {split} feature or label shapes")
            if x.shape[1] != len(self.feature_names):
                raise ValueError("feature names do not match the feature columns")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"{split} data contains missing or infinite values")
            setattr(self, f"x_{split}", x)
            expected_dtype = np.int64 if self.task == "classification" else np.float32
            setattr(self, f"y_{split}", y.astype(expected_dtype, copy=False))
        dims = {self.x_train.shape[1], self.x_val.shape[1], self.x_test.shape[1]}
        if len(dims) != 1 or self.x_train.shape[1] == 0:
            raise ValueError("all splits must have the same non-zero feature count")
        if self.task == "classification":
            labels = np.concatenate((self.y_train, self.y_val, self.y_test))
            if labels.size == 0 or labels.min() < 0:
                raise ValueError("classification labels must be non-negative integers")
            if self.class_names is not None and labels.max() >= len(self.class_names):
                raise ValueError("class names do not cover all classification labels")

    @property
    def input_dim(self) -> int:
        return self.x_train.shape[1]

    @property
    def output_dim(self) -> int:
        if self.task == "regression":
            return 1
        if self.class_names is not None:
            return len(self.class_names)
        return int(max(self.y_train.max(), self.y_val.max(), self.y_test.max())) + 1

    @property
    def sample_count(self) -> int:
        return len(self.y_train) + len(self.y_val) + len(self.y_test)

    def split(self, name: Literal["train", "val", "test"]) -> tuple[FloatArray, LabelArray]:
        if name not in ("train", "val", "test"):
            raise ValueError(f"unknown split: {name}")
        return getattr(self, f"x_{name}"), getattr(self, f"y_{name}")


def _can_stratify(y: NDArray[np.generic], split_size: int) -> bool:
    classes, counts = np.unique(y, return_counts=True)
    return len(classes) > 1 and counts.min() >= 2 and split_size >= len(classes)


def split_dataset(
    features: NDArray[np.generic],
    labels: NDArray[np.generic],
    *,
    task: Task,
    name: str = "Dataset",
    feature_names: tuple[str, ...] | None = None,
    class_names: tuple[str, ...] | None = None,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
) -> DatasetBundle:
    """Split arrays into train/validation/test partitions without duplication."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(x) < 3:
        raise ValueError("expected at least three samples in matching 2D features and 1D labels")
    if not 0 < validation_size < 1 or not 0 < test_size < 1:
        raise ValueError("validation_size and test_size must be between zero and one")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must leave training samples")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("dataset contains missing or infinite values")

    holdout_size = validation_size + test_size
    stratify = y if task == "classification" and _can_stratify(y, int(np.ceil(len(y) * holdout_size))) else None
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        x, y, test_size=holdout_size, random_state=seed, stratify=stratify
    )
    relative_test_size = test_size / holdout_size
    stratify_holdout = (
        y_holdout
        if task == "classification" and _can_stratify(y_holdout, int(np.ceil(len(y_holdout) * relative_test_size)))
        else None
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=relative_test_size,
        random_state=seed,
        stratify=stratify_holdout,
    )
    names = feature_names or tuple(f"feature_{index}" for index in range(x.shape[1]))
    return DatasetBundle(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        task=task,
        name=name,
        feature_names=names,
        class_names=class_names,
    )


def normalize_dataset(bundle: DatasetBundle, *, copy: bool = False) -> DatasetBundle:
    """Fit on training features, then normalize each split.

    By default the bundle's split arrays are normalized in place to avoid three
    full-dataset copies. Pass ``copy=True`` to leave the source bundle unchanged.
    """
    normalizer = StandardNormalizer().fit(bundle.x_train)
    normalized = replace(
        bundle,
        x_train=normalizer.transform(bundle.x_train, copy=copy),
        x_val=normalizer.transform(bundle.x_val, copy=copy),
        x_test=normalizer.transform(bundle.x_test, copy=copy),
        normalizer=normalizer,
    )
    return normalized


def load_builtin(
    name: str,
    *,
    seed: int = 42,
    normalize: bool = True,
    samples: int = 500,
) -> DatasetBundle:
    """Load a bundled scikit-learn dataset; no network access is used."""
    key = name.strip().lower()
    if key == "iris":
        raw = load_iris()
        bundle = split_dataset(
            raw.data,
            raw.target,
            task="classification",
            name="Iris",
            feature_names=tuple(raw.feature_names),
            class_names=tuple(raw.target_names),
            seed=seed,
        )
    elif key == "diabetes":
        raw = load_diabetes()
        bundle = split_dataset(
            raw.data,
            raw.target,
            task="regression",
            name="Diabetes",
            feature_names=tuple(raw.feature_names),
            seed=seed,
        )
    elif key == "moons":
        if samples < 20:
            raise ValueError("moons requires at least 20 samples")
        x, y = make_moons(n_samples=samples, noise=0.2, random_state=seed)
        bundle = split_dataset(
            x,
            y,
            task="classification",
            name="Two Moons",
            feature_names=("x", "y"),
            class_names=("moon 0", "moon 1"),
            seed=seed,
        )
    else:
        raise ValueError(f"unknown built-in dataset {name!r}; choose iris, moons, or diabetes")
    return normalize_dataset(bundle) if normalize else bundle


def _infer_task(target: NDArray[np.generic]) -> Task:
    if target.dtype.kind in "OUS":
        return "classification"
    numeric = np.asarray(target, dtype=np.float64)
    integer_valued = np.equal(numeric, np.round(numeric)).all()
    return "classification" if integer_valued and np.unique(numeric).size <= 50 else "regression"


def load_csv(
    path: str | Path,
    target_column: str | int = -1,
    *,
    task: Task | Literal["auto"] = "auto",
    seed: int = 42,
    normalize: bool = True,
) -> DatasetBundle:
    """Load a header-bearing CSV with numeric features and a target column."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"dataset not found: {source}")
    try:
        raw = np.genfromtxt(source, delimiter=",", names=True, dtype=None, encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not parse CSV dataset: {exc}") from exc
    names = raw.dtype.names
    if not names or len(names) < 2:
        raise ValueError("CSV must contain a header, a target, and at least one feature")
    raw = np.atleast_1d(raw)
    if isinstance(target_column, int):
        try:
            target_name = names[target_column]
        except IndexError as exc:
            raise ValueError("target column index is out of range") from exc
    else:
        target_name = target_column
    if target_name not in names:
        raise ValueError(f"target column {target_name!r} is not present in the CSV")

    target = np.asarray(raw[target_name])
    resolved_task = _infer_task(target) if task == "auto" else task
    feature_names = tuple(column for column in names if column != target_name)
    columns: list[NDArray[np.generic]] = []
    for column in feature_names:
        values = np.asarray(raw[column])
        if not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"feature column {column!r} must be numeric")
        columns.append(values)
    features = np.column_stack(columns).astype(np.float32)
    class_names: tuple[str, ...] | None = None
    if resolved_task == "classification":
        class_values, labels = np.unique(target, return_inverse=True)
        labels = labels.astype(np.int64)
        class_names = tuple(str(value) for value in class_values)
    else:
        try:
            labels = target.astype(np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("regression targets must be numeric") from exc
    bundle = split_dataset(
        features,
        labels,
        task=resolved_task,
        name=source.stem,
        feature_names=feature_names,
        class_names=class_names,
        seed=seed,
    )
    return normalize_dataset(bundle) if normalize else bundle
