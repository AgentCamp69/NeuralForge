"""Charts tab: live training curves and network architecture plots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neuralforge.visualization import save_history_plot, save_network_plot

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow

BACKGROUND = "#1e1e2e"
PANEL = "#313244"
TEXT = "#cdd6f4"
GRID = "#45475a"
TRAIN_COLOR = "#3498db"
VAL_COLOR = "#f38ba8"
TRAIN_METRIC_COLOR = "#a6e3a1"
VAL_METRIC_COLOR = "#fab387"


def _style_legend(axes) -> None:
    """Create the legend if needed, then match it to the dark theme."""
    legend = axes.get_legend()
    if legend is None:
        legend = axes.legend()
    legend.get_frame().set_facecolor(PANEL)
    legend.get_frame().set_edgecolor(GRID)
    legend.get_frame().set_alpha(0.95)
    for text in legend.get_texts():
        text.set_color(TEXT)


class _ChartCanvas(FigureCanvasQTAgg):
    def __init__(self, title: str) -> None:
        figure = Figure(figsize=(5, 3.4), dpi=100, facecolor=BACKGROUND)
        super().__init__(figure)
        self.axes = figure.add_subplot(111)
        self.axes.set_facecolor(BACKGROUND)
        self.axes.set_title(title, color=TEXT, fontsize=11)
        self.axes.set_xlabel("epoch", color=TEXT)
        self.axes.tick_params(colors=TEXT)
        for spine in self.axes.spines.values():
            spine.set_color(GRID)
        self.axes.grid(True, alpha=0.25, color=GRID)
        self.empty_message()


    def empty_message(self, message: str = "No training data yet") -> None:
        self.axes.clear()
        self.axes.set_facecolor(BACKGROUND)
        self.axes.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            color="#a6adc8",
            transform=self.axes.transAxes,
        )
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.draw_idle()

    def plot_curves(self, history: dict) -> None:
        epochs = history.get("epochs", [])
        if not epochs:
            self.empty_message()
            return
        self.axes.clear()
        self.axes.set_facecolor(BACKGROUND)
        self.axes.plot(epochs, history["train_loss"], label="train loss", color=TRAIN_COLOR)
        self.axes.plot(epochs, history["val_loss"], label="validation loss", color=VAL_COLOR)
        self.axes.set_title("Loss", color=TEXT, fontsize=11)
        self.axes.set_xlabel("epoch", color=TEXT)
        self.axes.tick_params(colors=TEXT)
        for spine in self.axes.spines.values():
            spine.set_color(GRID)
        self.axes.grid(True, alpha=0.25, color=GRID)
        _style_legend(self.axes)
        self.figure.subplots_adjust(bottom=0.18)
        self.draw_idle()


class _MetricCanvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        figure = Figure(figsize=(5, 3.4), dpi=100, facecolor=BACKGROUND)
        super().__init__(figure)
        self.axes = figure.add_subplot(111)
        self.axes.set_facecolor(BACKGROUND)
        self.axes.tick_params(colors=TEXT)
        self.empty_message()

    def empty_message(self, message: str = "No training data yet") -> None:
        self.axes.clear()
        self.axes.set_facecolor(BACKGROUND)
        self.axes.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            color="#a6adc8",
            transform=self.axes.transAxes,
        )
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.draw_idle()

    def plot_curves(self, history: dict) -> None:
        epochs = history.get("epochs", [])
        if not epochs or "val_metric" not in history:
            self.empty_message()
            return
        self.axes.clear()
        self.axes.set_facecolor(BACKGROUND)
        self.axes.plot(epochs, history.get("train_metric", []), label="train metric", color=TRAIN_METRIC_COLOR)
        self.axes.plot(epochs, history["val_metric"], label="validation metric", color=VAL_METRIC_COLOR)
        self.axes.set_title("Metric", color=TEXT, fontsize=11)
        self.axes.set_xlabel("epoch", color=TEXT)
        self.axes.tick_params(colors=TEXT)
        for spine in self.axes.spines.values():
            spine.set_color(GRID)
        self.axes.grid(True, alpha=0.25, color=GRID)
        _style_legend(self.axes)
        self.figure.subplots_adjust(bottom=0.18)
        self.draw_idle()


class ChartsViewWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        self.history = {}
        layout = QVBoxLayout(self)

        history_group = QGroupBox("Training History")
        history_layout = QVBoxLayout(history_group)
        self.history_label = QLabel("No training history yet")
        self.loss_canvas = _ChartCanvas("Loss")
        self.metric_canvas = _MetricCanvas()
        chart_row = QHBoxLayout()
        chart_row.addWidget(self.loss_canvas)
        chart_row.addWidget(self.metric_canvas)
        history_layout.addWidget(self.history_label)
        history_layout.addLayout(chart_row)
        save_history_button = QPushButton("Save History Plot...")
        save_history_button.clicked.connect(self.save_history)
        history_layout.addWidget(save_history_button)
        layout.addWidget(history_group)

        network_group = QGroupBox("Network Architecture")
        network_layout = QVBoxLayout(network_group)
        form = QHBoxLayout()
        self.layer_count_spin = QSpinBox()
        self.layer_count_spin.setRange(2, 8)
        self.layer_count_spin.setValue(3)
        self.layer_count_spin.valueChanged.connect(self._rebuild_layer_spins)
        form.addWidget(QLabel("Layers"))
        form.addWidget(self.layer_count_spin)
        form.addStretch()
        network_layout.addLayout(form)
        self.layer_spins_container = QVBoxLayout()
        self.layer_spins: list = []
        network_layout.addLayout(self.layer_spins_container)
        save_network_button = QPushButton("Save Network Plot...")
        save_network_button.clicked.connect(self.save_network)
        network_layout.addWidget(save_network_button)
        self.network_label = QLabel("")
        network_layout.addWidget(self.network_label)
        layout.addWidget(network_group)

        layout.addStretch()
        self._rebuild_layer_spins()
        window.training_view.train_progress.connect(self._on_live_progress)

    def _on_live_progress(self, values: dict) -> None:
        """Append a live epoch to the charts while training is running."""
        history = {
            "epochs": list(self.history.get("epochs", [])),
            "train_loss": list(self.history.get("train_loss", [])),
            "val_loss": list(self.history.get("val_loss", [])),
            "train_metric": list(self.history.get("train_metric", [])),
            "val_metric": list(self.history.get("val_metric", [])),
        }
        epoch = values.get("epoch")
        if epoch is None:
            return
        history["epochs"].append(epoch)
        history["train_loss"].append(values.get("train_loss", 0.0))
        history["val_loss"].append(values.get("val_loss", 0.0))
        history["train_metric"].append(values.get("train_metric", 0.0))
        history["val_metric"].append(values.get("val_metric", 0.0))
        self.set_history(history)

    def set_history(self, history: dict) -> None:
        self.history = history
        self.loss_canvas.plot_curves(history)
        self.metric_canvas.plot_curves(history)
        if history.get("epochs"):
            last = history["epochs"][-1]
            train_loss = history.get("train_loss", [None])[-1]
            val_loss = history.get("val_loss", [None])[-1]
            val_metric = history.get("val_metric", [None])[-1]
            train_loss_str = f"{train_loss:.4f}" if train_loss is not None else "-"
            val_loss_str = f"{val_loss:.4f}" if val_loss is not None else "-"
            metric_str = f"{val_metric:.4f}" if val_metric is not None else "-"
            self.history_label.setText(
                f"Last epoch: {last} | train loss: {train_loss_str} | "
                f"val loss: {val_loss_str} | val metric: {metric_str}"
            )
        else:
            self.history_label.setText("No training history yet")

    def save_history(self) -> None:
        if not self.history.get("epochs"):
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.information(self, "No history", "Train a model first to generate a history plot.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save history plot", str(Path.home() / "history.png"), "PNG (*.png)"
        )
        if path:
            try:
                save_history_plot(self.history, path)
                self.window.set_status(f"Saved history plot to {path}")
            except Exception as exc:  # noqa: BLE001
                from PySide6.QtWidgets import QMessageBox

                QMessageBox.critical(self, "Save failed", str(exc))

    def _rebuild_layer_spins(self) -> None:
        while self.layer_spins:
            spin = self.layer_spins.pop()
            spin.deleteLater()
        container = self.layer_spins_container
        while container.count():
            item = container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        config = self.window.model_config
        default_widths = list(config.hidden_dims)
        for index in range(self.layer_count_spin.value()):
            spin = QSpinBox()
            spin.setRange(1, 1024)
            spin.setValue(default_widths[index] if index < len(default_widths) else 32)
            self.layer_spins.append(spin)
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Hidden {index + 1}"))
            row.addWidget(spin)
            row.addStretch()
            container.addLayout(row)

    def save_network(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save network plot", str(Path.home() / "network.png"), "PNG (*.png)"
        )
        if not path:
            return
        try:
            layer_sizes = [self.window.model_config.input_dim]
            layer_sizes.extend(spin.value() for spin in self.layer_spins)
            layer_sizes.append(self.window.model_config.output_dim)
            save_network_plot(layer_sizes, path, title="Network Architecture")
            self.network_label.setText(f"Saved: {path}")
            self.window.set_status(f"Saved network plot to {path}")
        except Exception as exc:  # noqa: BLE001
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Save failed", str(exc))
