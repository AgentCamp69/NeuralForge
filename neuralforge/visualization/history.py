"""Training-history charts rendered with Matplotlib."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot_history(
    history: dict[str, list[float | int]],
    output_path: str | Path | None = None,
    *,
    title: str = "Training Progress",
) -> Figure:
    """Build a loss/metric chart from a history snapshot.

    The figure is created directly instead of through ``pyplot`` so importing
    this module never changes the active Matplotlib backend.
    """
    required = {"epochs", "train_loss", "val_loss"}
    if not required.issubset(history):
        raise ValueError(f"history must contain keys: {sorted(required)}")
    epochs = history["epochs"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    has_metric = "train_metric" in history and "val_metric" in history

    fig = Figure(figsize=(8 if has_metric else 5, 4), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2 if has_metric else 1, squeeze=False)
    loss_ax = axes[0, 0]
    loss_ax.plot(epochs, train_loss, label="train loss", color="#3498db")
    loss_ax.plot(epochs, val_loss, label="validation loss", color="#e74c3c")
    loss_ax.set_xlabel("epoch")
    loss_ax.set_ylabel("loss")
    loss_ax.set_title(f"{title} - Loss")
    loss_ax.legend()
    loss_ax.grid(True, alpha=0.3)

    if has_metric:
        metric_ax = axes[0, 1]
        metric_ax.plot(epochs, history["train_metric"], label="train metric", color="#2ecc71")
        metric_ax.plot(epochs, history["val_metric"], label="validation metric", color="#f39c12")
        metric_ax.set_xlabel("epoch")
        metric_ax.set_ylabel("metric")
        metric_ax.set_title(f"{title} - Metric")
        metric_ax.legend()
        metric_ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def save_history_plot(
    history: dict[str, list[float | int]],
    output_path: str | Path,
    *,
    title: str = "Training Progress",
) -> Path:
    fig = plot_history(history, title=title)
    saved = Path(output_path)
    fig.savefig(saved, dpi=120, bbox_inches="tight")
    return saved
