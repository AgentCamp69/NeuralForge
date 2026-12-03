from __future__ import annotations

import numpy as np
import pytest

from neuralforge.data import StandardNormalizer, load_builtin, load_csv, normalize_dataset, split_dataset


def test_builtin_classification_shapes_and_stratification() -> None:
    data = load_builtin("iris", normalize=False)
    assert data.sample_count == 150
    assert data.input_dim == 4
    assert data.output_dim == 3
    assert data.task == "classification"
    assert data.y_train.dtype == np.int64
    assert set(np.unique(data.y_train)) == {0, 1, 2}
    assert np.shares_memory(data.x_train, data.x_test) is False


def test_split_is_reproducible() -> None:
    x = np.arange(200, dtype=np.float32).reshape(100, 2)
    y = np.arange(100) % 2
    first = split_dataset(x, y, task="classification", seed=7)
    second = split_dataset(x, y, task="classification", seed=7)
    np.testing.assert_array_equal(first.x_train, second.x_train)
    np.testing.assert_array_equal(first.y_test, second.y_test)


def test_normalizer_uses_training_statistics_and_handles_constant_column() -> None:
    train = np.array([[1.0, 5.0], [3.0, 5.0]], dtype=np.float32)
    normalizer = StandardNormalizer().fit(train)
    transformed = normalizer.transform(train)
    np.testing.assert_allclose(transformed.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(transformed[:, 0].std(), 1.0, atol=1e-6)
    np.testing.assert_array_equal(normalizer.scale_, [1.0, 1.0])


def test_dataset_normalization_can_be_in_place() -> None:
    data = load_builtin("iris", normalize=False)
    original = data.x_train
    normalized = normalize_dataset(data)
    assert normalized is not data
    assert normalized.x_train is original
    assert normalized.normalizer is not None
    assert np.isfinite(normalized.x_test).all()


def test_copy_normalization_preserves_source() -> None:
    data = load_builtin("iris", normalize=False)
    original = data.x_train.copy()
    normalized = normalize_dataset(data, copy=True)
    np.testing.assert_array_equal(data.x_train, original)
    assert not np.shares_memory(data.x_train, normalized.x_train)


def test_regression_builtin() -> None:
    data = load_builtin("diabetes")
    assert data.task == "regression"
    assert data.output_dim == 1
    assert data.y_train.dtype == np.float32


def test_csv_classification_with_string_labels(tmp_path) -> None:
    path = tmp_path / "flowers.csv"
    path.write_text(
        "width,height,species\n"
        + "".join(f"{index},{index * 2},{'a' if index % 2 == 0 else 'b'}\n" for index in range(1, 31)),
        encoding="utf-8",
    )
    data = load_csv(path, "species", seed=3)
    assert data.task == "classification"
    assert data.feature_names == ("width", "height")
    assert data.class_names == ("a", "b")
    assert data.output_dim == 2


def test_csv_regression_by_target_index(tmp_path) -> None:
    path = tmp_path / "values.csv"
    path.write_text("x,target\n" + "".join(f"{index},{index * 1.5}\n" for index in range(30)), encoding="utf-8")
    data = load_csv(path, -1, task="regression")
    assert data.task == "regression"
    assert data.input_dim == 1


def test_csv_rejects_nonnumeric_features(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("color,target\nred,0\nblue,1\ngreen,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be numeric"):
        load_csv(path, "target", task="classification")


def test_invalid_split_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="leave training samples"):
        split_dataset(np.ones((10, 2)), np.arange(10), task="regression", validation_size=0.5, test_size=0.5)
