from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

from neuralforge.visualization import plot_history, plot_network, save_history_plot, save_network_plot


def test_history_plot_uses_available_keys(tmp_path) -> None:
    history = {
        "epochs": [1, 2, 3],
        "train_loss": [1.0, 0.5, 0.25],
        "val_loss": [1.1, 0.6, 0.3],
        "train_metric": [1.0, 0.5, 0.25],
        "val_metric": [1.1, 0.6, 0.3],
    }
    fig = plot_history(history)
    assert len(fig.axes) == 2
    path = tmp_path / "history.png"
    assert save_history_plot(history, path).exists()


def test_history_plot_rejects_missing_keys() -> None:
    with pytest.raises(ValueError, match="history must contain keys"):
        plot_history({"epochs": [1], "train_loss": [1.0]})


def test_network_plot_invalid_layers() -> None:
    with pytest.raises(ValueError, match="at least two"):
        plot_network([4])


def test_network_plot_saves_file(tmp_path) -> None:
    path = tmp_path / "network.png"
    assert save_network_plot([4, 5, 3], path).exists()
