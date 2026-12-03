"""Neural-network architecture diagrams rendered with Matplotlib."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle


def _layer_positions(layer_sizes: list[int], height: float = 6.0) -> list[list[tuple[float, float]]]:
    positions: list[list[tuple[float, float]]] = []
    for size in layer_sizes:
        if size == 1:
            ys = [height / 2]
        else:
            spacing = height / (size - 1)
            ys = [height / 2 - index * spacing for index in range(size)]
        positions.append([(float(index), float(y)) for index, y in enumerate(ys)])
    return positions


def plot_network(
    layer_sizes: list[int],
    output_path: str | Path | None = None,
    *,
    title: str = "Network Architecture",
    node_color: str = "#3498db",
    edge_color: str = "#bdc3c7",
    node_radius: float = 0.18,
) -> Figure:
    """Draw a fully connected feedforward network diagram."""
    if len(layer_sizes) < 2 or any(size <= 0 for size in layer_sizes):
        raise ValueError("layer_sizes must contain at least two positive widths")
    fig = Figure(figsize=(max(6, 1.4 * len(layer_sizes)), 6), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    positions = _layer_positions(layer_sizes)

    max_height = max(layer_sizes)
    for layer_index, layer_positions in enumerate(positions):
        for node_index, (x, y) in enumerate(layer_positions):
            circle = Circle(
                (x, y),
                node_radius,
                color=node_color,
                ec="#2c3e50",
                linewidth=1.0,
                zorder=3,
            )
            ax.add_patch(circle)
            label = "x" if layer_index == 0 else ("y" if layer_index == len(layer_sizes) - 1 else "h")
            ax.text(
                x,
                y,
                f"{label}\n{node_index + 1}",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                zorder=4,
            )

    for layer_index in range(len(layer_sizes) - 1):
        for x1, y1 in positions[layer_index]:
            for x2, y2 in positions[layer_index + 1]:
                ax.plot([x1, x2], [y1, y2], color=edge_color, linewidth=0.6, zorder=1)

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=13, pad=15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-1, max_height + 1)
    ax.set_ylim(-1, 7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def save_network_plot(
    layer_sizes: list[int],
    output_path: str | Path,
    *,
    title: str = "Network Architecture",
) -> Path:
    fig = plot_network(layer_sizes, title=title)
    saved = Path(output_path)
    fig.savefig(saved, dpi=120, bbox_inches="tight")
    return saved
