from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QScrollArea,
                             QStackedWidget, QVBoxLayout, QWidget)

import config
from connection.imu_stream import CONNECTED, DISCONNECTED, IMUStream
from data_collection.collector import Collector
from game.game_controller import GameController
from gui import theme
from gui.collection_page import CollectionPage
from gui.dashboard import Dashboard
from gui.game_page import GamePage
from gui.live_tracking_page import LiveTrackingPage
from gui.training_page import TrainingPage
from gui.widgets import button
from models import model_registry
from models.predict import LiveClassifier


class AppContext:
    """The live pipeline objects shared by all pages."""
    def __init__(self):
        self.stream = IMUStream()
        self.collector = Collector(self.stream)
        self.classifier = LiveClassifier(self.stream)
        self.game = GameController(self.stream, self.classifier)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.APP_NAME)
        self.context = AppContext()
        self.stream, self.collector = self.context.stream, self.context.collector
        self.classifier, self.game = self.context.classifier, self.context.game

        central = QWidget()
        central.setObjectName("page")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 10, 18, 10)
        brand = QLabel("BIOWAVE // IMU")
        brand.setObjectName("brand")
        sub = QLabel("MOTION TRACKING AND GESTURE CONTROL")
        sub.setObjectName("sub")
        row.addWidget(brand)
        row.addWidget(sub)
        row.addStretch(1)
        self.pill_source = QLabel("SIMULATED SENSOR")
        self.pill_link, self.pill_rate, self.pill_model = QLabel(), QLabel(), QLabel()
        for pill in (self.pill_source, self.pill_link, self.pill_rate, self.pill_model):
            pill.setObjectName("pill")
            row.addWidget(pill)
        outer.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(210)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(0, 12, 0, 12)
        nav.setSpacing(2)
        body.addWidget(sidebar)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)

        self.pages = [Dashboard(self), CollectionPage(self), TrainingPage(self), LiveTrackingPage(self),
                      GamePage(self)]
        self.collection, self.training, self.live = self.pages[1], self.pages[2], self.pages[3]
        self.nav = QButtonGroup(self)
        for i, page in enumerate(self.pages):
            page.setObjectName("page")
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
            b = button(page.title)
            b.setObjectName("nav")
            b.setCheckable(True)
            self.nav.addButton(b, i)
            nav.addWidget(b)
        nav.addStretch(1)
        self.nav.idClicked.connect(self.show_page)
        self.nav.button(0).setChecked(True)
        self.show_page(0)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self._ticks = 0
        theme.dark_title_bar(self)

    def show_page(self, index):
        self.stack.setCurrentIndex(index)
        self.nav.button(index).setChecked(True)
        self.pages[index].on_show()

    def load_model(self, path, show=True):
        """Loads a model for live use; ``show`` also switches to Live Tracking."""
        try:
            artifact = model_registry.load(path)
            self.classifier.load(artifact)
        except Exception as exc:
            self.live.note.setText(f"Could not load the model: {exc}")
            return False
        if show:
            self.show_page(3)
        self.live.show_loaded(path, artifact)
        return True

    def tick(self):
        self._ticks += 1
        self.collection.update_recording(self.collector.tick())
        self.game.pump()
        self.pages[self.stack.currentIndex()].refresh()
        if self._ticks % 6 == 0:
            self._header()

    def _header(self):
        state = self.stream.state
        color = theme.OK if state == CONNECTED else theme.MUTED if state == DISCONNECTED else theme.AMBER
        self.pill_link.setText(f"● {state}")
        self.pill_link.setStyleSheet(f"color:{color};")
        self.pill_rate.setText(f"{self.stream.rates()[0]:6.1f} Hz")
        model = self.classifier.artifact["model_name"] if self.classifier.artifact else "NO MODEL"
        self.pill_model.setText(model.upper())
        self.pill_source.setVisible(self.stream.simulated and state != DISCONNECTED)
        self.pill_source.setStyleSheet(f"color:{theme.AMBER}; border-color:{theme.AMBER};")

    def closeEvent(self, event):
        if self.collector.state != "IDLE" and QMessageBox.question(
                self, "Session running", "A recording session is running. Save the completed trials and quit?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            event.ignore()
            return
        self.timer.stop()
        self.game.stop()
        self.classifier.stop()
        self.collector.stop()                    # keeps the completed gesture trials
        self.training.shutdown()
        self.stream.disconnect()
        event.accept()
