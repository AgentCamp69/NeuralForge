from __future__ import annotations

import numpy as np
import pytest

from neuralforge.metrics import evaluate_predictions


def test_perfect_classification_metrics() -> None:
    result = evaluate_predictions(
        "classification",
        np.array([0, 1, 2, 2]),
        np.array([0, 1, 2, 2]),
        loss=0.12,
        class_count=3,
    )
    assert result.accuracy == 1.0
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    assert result.confusion is not None
    np.testing.assert_array_equal(result.confusion, np.diag([1, 1, 2]))
    assert result.summary()["accuracy"] == "1.0000"


def test_classification_reports_macro_metrics_and_missing_class() -> None:
    result = evaluate_predictions(
        "classification",
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        class_count=3,
    )
    assert result.accuracy == 0.75
    assert result.precision == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)
    assert result.confusion is not None and result.confusion.shape == (3, 3)


def test_regression_metrics() -> None:
    result = evaluate_predictions(
        "regression",
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.5, 2.5, 2.5, 3.5]),
        loss=0.25,
    )
    assert result.mae == pytest.approx(0.5)
    assert result.mse == pytest.approx(0.25)
    assert result.rmse == pytest.approx(0.5)
    assert result.r2 == pytest.approx(0.8)


def test_mismatched_arrays_are_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        evaluate_predictions("classification", np.array([0, 1]), np.array([0]))
