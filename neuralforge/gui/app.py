"""NeuralForge desktop workbench."""

from __future__ import annotations

import sys

from PySide6.QtCore import QThread, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from neuralforge.core import ModelConfig, TrainingConfig
from neuralforge.gui.theme import STYLE_SHEET
from neuralforge.gui.training_worker import TrainingWorker
from neuralforge.storage import ModelStore

from .widgets.dashboard import DashboardWidget
from .widgets.dataset_manager import DatasetManagerWidget
from .widgets.model_editor import ModelEditorWidget
from .widgets.training_view import TrainingViewWidget
from .widgets.charts_view import ChartsViewWidget
from .widgets.evaluation_view import EvaluationViewWidget
from .widgets.saved_models_view import SavedModelsViewWidget
from .widgets.experiment_history_view import ExperimentHistoryViewWidget


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("NeuralForge")
        self.resize(1200, 800)
        self.setStyleSheet(STYLE_SHEET)

        self.model_store = ModelStore()
        self.dataset = None
        self.restored_model = None
        self.training_config = TrainingConfig()
        self.model_config = ModelConfig(input_dim=4, output_dim=3)
        self.worker_thread: QThread | None = None
        self.worker: TrainingWorker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        header = QLabel("NeuralForge — Local Neural Network Workbench")
        header_font = QFont()
        header_font.setPointSize(18)
        header_font.setBold(True)
        header.setFont(header_font)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        self.tabs = QTabWidget()
        self.dashboard = DashboardWidget(self)
        self.dataset_manager = DatasetManagerWidget(self)
        self.model_editor = ModelEditorWidget(self)
        self.training_view = TrainingViewWidget(self)
        self.charts_view = ChartsViewWidget(self)
        self.evaluation_view = EvaluationViewWidget(self)
        self.saved_models_view = SavedModelsViewWidget(self)
        self.experiment_history_view = ExperimentHistoryViewWidget(self)

        self.tabs.addTab(self.dashboard, "Dashboard")
        self.tabs.addTab(self.dataset_manager, "Dataset Manager")
        self.tabs.addTab(self.model_editor, "Model Editor")
        self.tabs.addTab(self.training_view, "Training")
        self.tabs.addTab(self.charts_view, "Charts")
        self.tabs.addTab(self.evaluation_view, "Evaluation")
        self.tabs.addTab(self.saved_models_view, "Saved Models")
        self.tabs.addTab(self.experiment_history_view, "Experiment History")
        layout.addWidget(self.tabs)

        self.tabs.currentChanged.connect(self._refresh_current_tab)
        self.statusBar().showMessage("Ready. CPU by default; CUDA is used automatically when available.")

    def _refresh_current_tab(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is self.saved_models_view:
            self.saved_models_view.refresh()
        elif widget is self.experiment_history_view:
            self.experiment_history_view.refresh()

    def set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
