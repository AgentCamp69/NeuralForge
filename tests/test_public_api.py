"""The public package surface must stay importable and complete."""

from __future__ import annotations

import neuralforge
from neuralforge.storage import RestoredModel, restore_model


def test_every_advertised_name_is_importable() -> None:
    missing = [name for name in neuralforge.__all__ if not hasattr(neuralforge, name)]
    assert missing == []


def test_all_names_are_sorted_and_unique() -> None:
    assert len(neuralforge.__all__) == len(set(neuralforge.__all__))
    public = [name for name in neuralforge.__all__ if not name.startswith("_")]
    assert public == sorted(public)


def test_the_package_exposes_a_version() -> None:
    assert neuralforge.__version__


def test_restore_model_is_reachable_from_the_storage_module() -> None:
    assert callable(restore_model)
    assert RestoredModel.__name__ == "RestoredModel"
