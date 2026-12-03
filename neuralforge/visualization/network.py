"""Neural-network architecture diagrams rendered with Matplotlib."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NodePos = tuple[float, float]


def _layer_positions(layer_sizes: list[int], height: float = 6.0) -> list[list[NodePos]]:
    positions: list[list[NodePos]] = []
    for size in layer_sizes:
        layer_x = [0.0] * size
        if size == 1:
            layer_x = [0.5]
        else:
            spacing = height / max(size - 1, 1)
            layer_x = [index * spacing for index in range(size)]
            layer_x = [value / (size - 1) * height for value in layer_x]
            layer_x = [height / 2 - value for value in layer_x]
        positions.append([(float(index), float(y)) for index, y in enumerate(layer_x)])
    return positions


def plot_network(
    layer_sizes: list[int],
    output_path: str | Path | None = None,
    *,
    title: str = "Network Architecture",
    node_color: str = "#3498db",
    edge_color: str = "#bdc3c7",
    node_radius: float = 0.08,
) -> plt.Figure:
    """Draw a fully connected feedforward network diagram."""
    if len(layer_sizes) < 2 or any(size <= 0 for size in layer_sizes):
        raise ValueError("layer_sizes must contain at least two positive widths")
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(layer_sizes)), 6))
    positions = _layer_positions(layer_sizes)

    max_width = max(layer_sizes)
    for layer_index, layer_positions in enumerate(positions):
        for node_index, (x, y) in enumerate(layer_positions):
            circle = plt.Circle(
                (x, y),
                node_radius,
                color=node_color,
                ec="#2c3e50",
                linewidth=1.0,
                zorder=3,
            )
            ax.add_patch(circle)
            label = "x" if layer_index == 0 else ("ŷ" if layer_index == len(layer_sizes) - 1 else "h")
            ax.text(
                x,
                y,
                f"{label}\n{node_index + 1}",
                ha="center",
                va="center",
                fontsize=8,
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
    ax.set_xlim(-1, max_width)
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
    plt.close(fig)
    return saved
