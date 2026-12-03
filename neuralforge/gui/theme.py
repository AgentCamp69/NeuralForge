"""Dark application style sheet and palette constants."""

BACKGROUND = "#1e1e2e"
SURFACE = "#2a2a3a"
PANEL = "#313244"
BORDER = "#45475a"
TEXT = "#cdd6f4"
TEXT_MUTED = "#a6adc8"
ACCENT = "#89b4fa"
ACCENT_HOVER = "#74c7ec"
SUCCESS = "#a6e3a1"
DANGER = "#f38ba8"
WARNING = "#fab387"

STYLE_SHEET = f"""
QMainWindow {{ background: {BACKGROUND}; }}
QWidget {{ background: {BACKGROUND}; color: {TEXT}; font-size: 13px; }}
QLabel {{ color: {TEXT}; }}
QFrame#Card {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QPushButton {{
    background: {ACCENT};
    color: #111827;
    border: none;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}}
QPushButton:hover {{ background: {ACCENT_HOVER}; }}
QPushButton:disabled {{ background: {BORDER}; color: {TEXT_MUTED}; }}
QPushButton#Primary {{ background: {SUCCESS}; color: #111827; }}
QPushButton#Primary:hover {{ background: #93e28a; }}
QPushButton#Danger {{ background: {DANGER}; color: #111827; }}
QPushButton#Danger:hover {{ background: #f0829a; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px 8px;
    color: {TEXT};
}}
QComboBox::drop-down {{ border: none; }}
QTableWidget {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    gridline-color: {BORDER};
    color: {TEXT};
}}
QHeaderView::section {{
    background: {PANEL};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 4px;
    font-weight: 600;
    color: {TEXT};
}}
QTextEdit, QPlainTextEdit {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px;
    color: {TEXT};
}}
QTabWidget::pane {{ border: 1px solid {BORDER}; background: {PANEL}; }}
QTabBar::tab {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    color: {TEXT_MUTED};
}}
QTabBar::tab:selected {{ background: {ACCENT}; color: #111827; }}
QProgressBar {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT};
}}
QProgressBar::chunk {{ background: {ACCENT}; }}
"""
