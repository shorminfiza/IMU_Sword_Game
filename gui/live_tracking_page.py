from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QProgressBar, QSlider, QVBoxLayout, QWidget

import config
from data_collection import preprocessing as pp
from game.game_controller import deadzone_to_sensitivity, sensitivity_to_deadzone
from gui.widgets import GestureCompass, HudPanel, Readouts, SensorReadouts, SignalPlots, button, muted
from models import model_registry


class LiveTrackingPage(QWidget):
    title = "LIVE TRACKING"

    def __init__(self, app):
        super().__init__()
        self.app = app
        root = QHBoxLayout(self)
        left, right = QVBoxLayout(), QVBoxLayout()
        root.addLayout(left, 2)
        root.addLayout(right, 3)

        control = HudPanel("Classifier")
        row = QHBoxLayout()
        self.models = QComboBox()
        self.models.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.models.setMinimumContentsLength(20)
        row.addWidget(self.models, 1)
        row.addWidget(button("LOAD", on_click=self.load))
        control.body.addLayout(row)
        row = QHBoxLayout()
        self.btn_start = button("START", True, self.start)
        self.btn_stop = button("STOP", on_click=self.app.classifier.stop)
        self.btn_center = button("RECENTER", on_click=self.recenter,
                                 tip="Hold your neutral pose, then press")
        for b in (self.btn_start, self.btn_stop, self.btn_center):
            row.addWidget(b)
        control.body.addLayout(row)
        self.sensitivity = self._slider(control, "Sensitivity", 0, 100,
                                        deadzone_to_sensitivity(config.DEFAULT_DEADZONE_DEG),
                                        lambda v: setattr(app.classifier, "deadzone", sensitivity_to_deadzone(v)))
        self.confidence = self._slider(control, "Min confidence %", 30, 95, int(config.DEFAULT_CONFIDENCE * 100),
                                       lambda v: setattr(app.classifier, "confidence", v / 100.0))
        self.note = muted("Hold your neutral pose when you press START.")
        control.body.addWidget(self.note)
        left.addWidget(control)

        prediction = HudPanel("Prediction")
        self.compass = GestureCompass()
        prediction.body.addWidget(self.compass, 1)
        self.proba = {}
        self.proba_box = QVBoxLayout()
        prediction.body.addLayout(self.proba_box)
        self.show_classes(config.LABELS)
        self.stats = Readouts(["Updates/s", "Latency", "Offset", "Link"], 4, 14)
        prediction.body.addWidget(self.stats)
        left.addWidget(prediction, 1)

        signals = HudPanel("Sensor signals")
        self.readouts = SensorReadouts(15)
        signals.body.addWidget(self.readouts)
        self.plots = SignalPlots()
        signals.body.addWidget(self.plots, 1)
        right.addWidget(signals)
        self._slider_sync = False

    def _slider(self, panel, caption, lo, hi, value, apply):
        row = QHBoxLayout()
        name = QLabel(caption)
        name.setFixedWidth(120)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(value)
        shown = QLabel(str(value))
        shown.setFixedWidth(30)
        slider.valueChanged.connect(lambda v: (shown.setText(str(v)), apply(v)))
        row.addWidget(name)
        row.addWidget(slider, 1)
        row.addWidget(shown)
        panel.body.addLayout(row)
        return slider

    def show_classes(self, labels):
        """One probability bar per class of the loaded model (custom gestures included)."""
        if list(labels) == list(self.proba):
            return
        while self.proba_box.count():
            self.proba_box.takeAt(0).widget().deleteLater()
        self.proba = {}
        for label in labels:
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            name = QLabel(label)
            name.setFixedWidth(90)
            bar = QProgressBar()
            bar.setRange(0, 100)
            row.addWidget(name)
            row.addWidget(bar)
            self.proba_box.addWidget(holder)
            self.proba[label] = bar

    def on_show(self):
        current = self.models.currentData()
        self.models.clear()
        for path, m in model_registry.list_models():
            flag = " [SIM]" if m.get("simulated") else ""
            self.models.addItem(f"{m['model_name']}  {m['accuracy']:.0%}  {m['dataset']}  {m['created'][5:16]}{flag}",
                                path)
        if current:
            self.models.setCurrentIndex(max(0, self.models.findData(current)))

    def load(self):
        path = self.models.currentData()
        if not path:
            self.note.setText("Train a model first.")
            return
        self.app.load_model(path)

    def show_loaded(self, path, artifact):
        self.show_classes(artifact["classes"])
        self.on_show()
        self.models.setCurrentIndex(max(0, self.models.findData(path)))
        text = f"Loaded {artifact['model_name']} ({', '.join(artifact['classes'])}). Hold neutral and press START."
        if artifact.get("simulated"):
            text += " This model was trained on SIMULATED data."
        self.note.setText(text)

    def start(self):
        if self.app.classifier.artifact is None:
            self.load()
        try:
            self.app.classifier.start()
            self.note.setText("Classifying. Neutral pose captured.")
        except (RuntimeError, ValueError) as exc:
            self.note.setText(str(exc))

    def recenter(self):
        try:
            self.app.classifier.set_neutral()
            self.note.setText("Neutral pose captured.")
        except RuntimeError as exc:
            self.note.setText(str(exc))

    def refresh(self):
        classifier, stream = self.app.classifier, self.app.stream
        result = classifier.result
        live = result["valid"] and classifier.running
        self.compass.set(result["gesture"] if live else config.REST, result["confidence"] if live else 0.0)
        for label, bar in self.proba.items():
            bar.setValue(int(100 * result["proba"].get(label, 0.0)) if live else 0)
        self.stats.set("Updates/s", f"{result['rate']:.0f}")
        self.stats.set("Latency", f"{result['latency_ms']:.0f} ms")
        self.stats.set("Offset", f"{result['offset']:.0f}°")
        self.stats.set("Link", "OK" if stream.streaming else "DOWN")
        if classifier.error:
            self.note.setText(classifier.error)
        self.btn_start.setEnabled(not classifier.running)
        self.btn_stop.setEnabled(classifier.running)
        self.sensitivity.setValue(deadzone_to_sensitivity(classifier.deadzone))
        self.readouts.show_values(stream.latest())
        t, v = stream.buffer.last(4.0)
        self.plots.show_series(*pp.plot_series(t, v, classifier.neutral, stream.fields))
