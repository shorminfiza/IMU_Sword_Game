"""Dark red / black HUD theme."""
import sys

BG = "#07060A"
PANEL = "#0F0A0E"
RAISED = "#170D12"
BORDER = "#3D1620"
RED = "#FF1F3D"
RED_HOT = "#FF5266"
RED_DIM = "#7A1224"
TEXT = "#F2E9EB"
MUTED = "#94767C"
DISABLED = "#54424A"
OK = "#3CDC82"
AMBER = "#FFA83C"
TRACES = ["#FF3850", "#FFA83C", "#E8E4E8"]
MONO = "Consolas"

QSS = f"""
* {{ font-family: "Bahnschrift", "Segoe UI"; font-size: 13px; color: {TEXT}; outline: none; }}
QMainWindow, QDialog, #page {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QDialog {{ background: {BG}; }}          /* must follow the QWidget rule to win */
QToolTip {{ background: {RAISED}; border: 1px solid {RED}; padding: 4px; }}
#header {{ background: #0B0609; border-bottom: 2px solid {RED_DIM}; }}
#sidebar {{ background: #0B0609; border-right: 1px solid {BORDER}; }}
#brand {{ font-size: 22px; font-weight: 700; letter-spacing: 4px; color: {RED}; }}
#sub {{ color: {MUTED}; font-size: 11px; letter-spacing: 3px; }}
#pill {{ border: 1px solid {BORDER}; background: {PANEL}; padding: 5px 14px; font-family: {MONO}; }}
QPushButton#nav {{ text-align: left; padding: 14px 18px; border: none; border-left: 3px solid transparent;
    background: transparent; color: {MUTED}; letter-spacing: 2px; font-weight: 600; }}
QPushButton#nav:hover {{ color: {TEXT}; background: {RAISED}; }}
QPushButton#nav:checked {{ color: {TEXT}; border-left: 3px solid {RED};
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3A0912, stop:1 {PANEL}); }}
QPushButton {{ background: {RAISED}; border: 1px solid {RED_DIM}; padding: 8px 16px; font-weight: 600;
    letter-spacing: 1px; }}
QPushButton:hover {{ border-color: {RED}; background: #2A0C14; }}
QPushButton:pressed {{ background: {RED_DIM}; }}
QPushButton:disabled {{ color: {DISABLED}; border-color: {BORDER}; background: {PANEL}; }}
QPushButton#primary {{ background: #B30D28; border-color: {RED_HOT}; }}
QPushButton#primary:hover {{ background: {RED}; }}
QPushButton#primary:disabled {{ background: #2B0C12; border-color: {BORDER}; color: {DISABLED}; }}
QPushButton#gesture {{ font-size: 16px; padding: 12px 6px; }}
QPushButton#gesture:checked {{ background: #B30D28; border: 2px solid {RED_HOT}; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ background: #0B070A; border: 1px solid {BORDER};
    padding: 6px 8px; selection-background-color: {RED_DIM}; min-height: 20px; }}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {RED}; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {RED}; selection-background-color: {RED_DIM}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {RED_DIM}; background: #0B070A; }}
QCheckBox::indicator:checked {{ background: {RED}; }}
QTableWidget, QListWidget {{ background: #0B070A; border: 1px solid {BORDER}; gridline-color: {BORDER};
    selection-background-color: #4A0E1A; selection-color: {TEXT}; alternate-background-color: {PANEL}; }}
QHeaderView::section {{ background: {RAISED}; border: none; border-bottom: 1px solid {RED_DIM};
    padding: 6px; color: {MUTED}; font-weight: 600; }}
QTableCornerButton::section {{ background: {RAISED}; border: none; }}
QProgressBar {{ background: #0B070A; border: 1px solid {BORDER}; text-align: center; min-height: 16px;
    font-family: {MONO}; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {RED_DIM}, stop:1 {RED}); }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; }}
QSlider::sub-page:horizontal {{ background: {RED}; }}
QSlider::handle:horizontal {{ width: 10px; margin: -7px 0; background: {TEXT}; border: 1px solid {RED}; }}
QScrollBar:vertical {{ background: {BG}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {RED_DIM}; min-height: 24px; }}
QScrollBar:horizontal {{ background: {BG}; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {RED_DIM}; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollArea {{ border: none; }}
QMessageBox {{ background: {PANEL}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; top: -1px; }}
QTabBar::tab {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 8px 22px; min-width: 110px;
    color: {MUTED}; font-weight: 600; }}
QListWidget::item {{ padding: 5px 2px; }}
QTabBar::tab:selected {{ color: {TEXT}; background: {RAISED}; border-bottom: 2px solid {RED}; }}
QPlainTextEdit {{ background: #0B070A; border: 1px solid {BORDER}; font-family: {MONO}; }}
QListWidget::indicator, QTableWidget::indicator {{ width: 14px; height: 14px; border: 1px solid {RED_DIM};
    background: #0B070A; }}
QListWidget::indicator:checked, QTableWidget::indicator:checked {{ background: {RED}; }}
"""


def dark_title_bar(window):
    """Black native caption on Windows; silently ignored elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        hwnd = wintypes.HWND(int(window.winId()))
        for attribute, value in ((20, 1), (35, 0x0009060B), (36, 0x00EBE9F2), (34, 0x0024127A)):
            data = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))
    except Exception:
        pass
