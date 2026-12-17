"""BioWave IMU entry point:  python main.py"""
import logging
import multiprocessing
import os
import sys
from logging.handlers import RotatingFileHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402


def main():
    for folder in (config.DATASETS_DIR, config.MODELS_DIR, config.LOGS_DIR):
        os.makedirs(folder, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[RotatingFileHandler(os.path.join(config.LOGS_DIR, "biowave_imu.log"),
                                      maxBytes=500_000, backupCount=2, encoding="utf-8")])
    sys.excepthook = lambda *exc: logging.getLogger("biowave_imu").error("unhandled", exc_info=exc)

    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from gui import theme
    from gui.main_window import MainWindow

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    window = MainWindow()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1440, screen.width() - 40), min(900, screen.height() - 60))
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
