"""Shared HUD widgets."""
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QFrame, QGridLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

import config
from gui import theme

pg.setConfigOptions(background="#0B070A", foreground=theme.MUTED, antialias=False)


class HudPanel(QFrame):
    """Panel with a title and lit corner brackets. Add content to ``.body``."""
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 14)
        outer.setSpacing(8)
        if title:
            label = QLabel(title.upper())
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            label.setStyleSheet(f"color:{theme.RED_HOT}; font-weight:700; letter-spacing:3px; font-size:11px;")
            outer.addWidget(label)
        self.body = QVBoxLayout()
        self.body.setSpacing(8)
        outer.addLayout(self.body)

    def paintEvent(self, _):
        p = QPainter(self)
        w, h, c = self.width() - 1, self.height() - 1, 16
        p.fillRect(self.rect(), QColor(theme.PANEL))
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.drawRect(0, 0, w, h)
        p.setPen(QPen(QColor(theme.RED), 2))
        for x, y, dx, dy in ((0, 0, 1, 1), (w, 0, -1, 1), (0, h, 1, -1), (w, h, -1, -1)):
            p.drawLine(x, y, x + dx * c, y)
            p.drawLine(x, y, x, y + dy * c)


class Readouts(QWidget):
    """Grid of caption / big value tiles."""
    def __init__(self, captions, columns=3, size=20):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        self.values = {}
        for i, caption in enumerate(captions):
            box = QFrame()
            box.setStyleSheet(f"QFrame{{background:{theme.RAISED}; border-left:2px solid {theme.RED_DIM};}}"
                              "QLabel{border:none; background:transparent;}")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 5, 8, 6)
            lay.setSpacing(0)
            cap = QLabel(caption.upper())
            cap.setStyleSheet(f"color:{theme.MUTED}; font-size:10px; letter-spacing:2px;")
            value = QLabel("—")
            value.setStyleSheet(f"font-family:{theme.MONO}; font-size:{size}px;")
            value.setMinimumWidth(40)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            lay.addWidget(cap)
            lay.addWidget(value)
            grid.addWidget(box, i // columns, i % columns)
            self.values[caption] = value

    def set(self, caption, text):
        self.values[caption].setText(str(text))


class SensorReadouts(Readouts):
    NAMES = {"roll": "Roll °", "pitch": "Pitch °", "yaw": "Yaw °", "acc_x": "Acc X", "acc_y": "Acc Y",
             "acc_z": "Acc Z", "gyro_x": "Gyro X", "gyro_y": "Gyro Y", "gyro_z": "Gyro Z"}

    def __init__(self, size=18):
        super().__init__(list(self.NAMES.values()), 3, size)

    def show_values(self, latest):
        for field, caption in self.NAMES.items():
            self.set(caption, f"{latest[field]:+8.2f}" if field in latest else "n/a")


class SignalPlots(QWidget):
    """Two stacked X/Y/Z graphs fed by preprocessing.plot_series."""
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plots, self.curves = [], []
        for _ in range(2):
            plot = pg.PlotWidget()
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.setMouseEnabled(False, False)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setMinimumHeight(105)
            # ignore the 640x480 size hint, which would force every page to scroll
            plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
            plot.setXRange(-4, 0, padding=0)
            self.plots.append(plot)
            self.curves.append([plot.plot(pen=pg.mkPen(c, width=1)) for c in theme.TRACES])
            layout.addWidget(plot)
        self._titles = ["", ""]

    def show_series(self, t, graphs):
        x = t - t[-1] if len(t) else t
        for i, (title, unit, data) in enumerate(graphs):
            if self._titles[i] != title:
                self._titles[i] = title
                self.plots[i].setTitle(f"{title}  [{unit}]", color=theme.MUTED, size="9pt")
            for c, curve in enumerate(self.curves[i]):
                curve.setData(x[:len(data)], data[:, c] if len(data) else np.empty(0))
            # a floor on the range keeps sensor noise from looking like movement
            floor = 60.0 if unit == "deg/s" else 15.0
            peak = max(floor, float(np.abs(data).max()) * 1.15) if len(data) else floor
            self.plots[i].setYRange(-peak, peak, padding=0)


class GestureCompass(QWidget):
    """Four arrows around a core; the active direction lights up."""
    DIRECTIONS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

    def __init__(self):
        super().__init__()
        self.gesture, self.confidence = config.REST, 0.0
        self.setMinimumSize(190, 190)

    def set(self, gesture, confidence):
        if (gesture, round(confidence, 2)) != (self.gesture, round(self.confidence, 2)):
            self.gesture, self.confidence = gesture, confidence
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2
        r = min(cx, cy) - 8
        p.setPen(QPen(QColor(theme.BORDER), 1))
        for k in (1.0, 0.72, 0.44):
            p.drawEllipse(QPointF(cx, cy), r * k, r * k)
        for name, (dx, dy) in self.DIRECTIONS.items():
            on = name == self.gesture
            tip = QPointF(cx + dx * r * 0.96, cy + dy * r * 0.96)
            base = QPointF(cx + dx * r * 0.58, cy + dy * r * 0.58)
            side = QPointF(-dy * r * 0.24, dx * r * 0.24)
            p.setBrush(QColor(theme.RED) if on else QColor(theme.RAISED))
            p.setPen(QPen(QColor(theme.RED_HOT if on else theme.RED_DIM), 2))
            p.drawPolygon(QPolygonF([tip, base + side, base - side]))
        p.setBrush(QColor(theme.RAISED))
        p.setPen(QPen(QColor(theme.RED_DIM), 3))
        p.drawEllipse(QPointF(cx, cy), r * 0.38, r * 0.38)
        p.setPen(QPen(QColor(theme.RED), 5, cap=Qt.FlatCap))
        p.drawArc(QRectF(cx - r * 0.38, cy - r * 0.38, r * 0.76, r * 0.76), 90 * 16,
                  int(-360 * 16 * max(0.0, min(1.0, self.confidence))))
        p.setPen(QColor(theme.TEXT))
        font = QFont("Bahnschrift", max(9, int(r * 0.12)), QFont.Bold)
        p.setFont(font)
        p.drawText(QRectF(cx - r, cy - r * 0.22, 2 * r, r * 0.3), Qt.AlignCenter, self.gesture)
        p.setFont(QFont(theme.MONO, max(8, int(r * 0.08))))
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(cx - r, cy + r * 0.04, 2 * r, r * 0.2), Qt.AlignCenter, f"{self.confidence * 100:.0f}%")


def button(text, primary=False, on_click=None, tip=""):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    if on_click:
        b.clicked.connect(lambda _=False: on_click())
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def muted(text=""):
    label = QLabel(text)
    label.setStyleSheet(f"color:{theme.MUTED};")
    label.setWordWrap(True)
    return label
