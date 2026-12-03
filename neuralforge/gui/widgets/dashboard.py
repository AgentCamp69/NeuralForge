"""Dashboard overview tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from neuralforge.gui.app import MainWindow


class DashboardWidget(QWidget):
    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Welcome to NeuralForge. Load a dataset, design a model, train it, "
            "and review results — all locally without any paid service."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        cards = QGridLayout()
        cards.addWidget(self._card("Datasets", "Iris, Diabetes, Moons, or CSV", "Dataset Manager"), 0, 0)
        cards.addWidget(self._card("Model", "Feedforward networks, ReLU/sigmoid/tanh/softmax", "Model Editor"), 0, 1)
        cards.addWidget(self._card("Training", "SGD/Adam, mini-batch, validation, checkpoints", "Training"), 1, 0)
        cards.addWidget(self._card("Results", "Accuracy, F1, MAE, R², loss curves", "Charts"), 1, 1)
        layout.addLayout(cards)

        layout.addStretch()

    def _card(self, title: str, subtitle: str, target_tab: str) -> QWidget:
        card = QWidget()
        card.setObjectName("Card")
        card.setFixedHeight(140)
        card.setMaximumWidth(420)
        card_layout = QVBoxLayout(card)
        title_label = QLabel(title)
        title_font = card.font()
        title_font.setPointSize(15)
        title_font.setBold(True)
        title_label.setFont(title_font)
        subtitle_label = QLabel(subtitle)
        subtitle_label.setStyleSheet("color: #a6adc8; font-size: 12px;")
        subtitle_label.setWordWrap(True)
        button = QPushButton(f"Open {target_tab}")
        button.setFixedWidth(180)
        button.clicked.connect(lambda: self._open_tab(target_tab))
        card_layout.addWidget(title_label)
        card_layout.addWidget(subtitle_label)
        card_layout.addStretch()
        button_row = QHBoxLayout()
        button_row.addWidget(button)
        button_row.addStretch()
        card_layout.addLayout(button_row)
        return card

    def _open_tab(self, tab_name: str) -> None:
        mapping = {
            "Dataset Manager": 1,
            "Model Editor": 2,
            "Training": 3,
            "Charts": 4,
        }
        index = mapping.get(tab_name)
        if index is not None:
            self.window.tabs.setCurrentIndex(index)
