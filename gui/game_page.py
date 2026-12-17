from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from gui.widgets import GestureCompass, HudPanel, Readouts, button, muted


class GamePage(QWidget):
    title = "IMU GAME"

    def __init__(self, app):
        super().__init__()
        self.app = app
        root = QHBoxLayout(self)
        left, right = QVBoxLayout(), QVBoxLayout()
        root.addLayout(left, 3)
        root.addLayout(right, 2)

        launch = HudPanel("Crimson Drift")
        launch.body.addWidget(muted(
            "Fly the ship into the energy cores. Tilt away from your neutral pose to move, return to neutral to "
            "stop. The game is driven only by the live classifier; live graphs are shown beside the arena.\n\n"
            "In game:  C or the RECENTER button to recenter   +/- speed   [ ] sensitivity   T trail   ESC quit"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Movement speed"))
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(80, 900)
        self.speed.setValue(360)
        self.speed.valueChanged.connect(self.app.game.set_speed)
        row.addWidget(self.speed, 1)
        launch.body.addLayout(row)
        self.debug = QCheckBox("Allow keyboard debug mode (F1 in game, for testing without a sensor)")
        launch.body.addWidget(self.debug)
        row = QHBoxLayout()
        self.btn_launch = button("LAUNCH GAME", True, self.launch)
        self.btn_close = button("CLOSE GAME", on_click=self.app.game.stop)
        row.addWidget(self.btn_launch)
        self.btn_recenter = button("RECENTER", on_click=self.recenter,
                                   tip="Hold your neutral pose, then press")
        row.addWidget(self.btn_recenter)
        row.addWidget(self.btn_close)
        launch.body.addLayout(row)
        self.note = muted()
        launch.body.addWidget(self.note)
        left.addWidget(launch)
        status = HudPanel("Status")
        self.status = Readouts(["Sensor", "Classifier", "Game", "Score", "Game FPS", "Sample rate"], 3, 16)
        status.body.addWidget(self.status)
        left.addWidget(status)
        left.addStretch(1)

        track = HudPanel("Movement tracking")
        self.compass = GestureCompass()
        track.body.addWidget(self.compass, 1)
        right.addWidget(track)

    def on_show(self):
        pass

    def launch(self):
        classifier = self.app.classifier
        if not classifier.running:
            try:
                classifier.start()
                self.note.setText("Classifier started with your current pose as neutral.")
            except (RuntimeError, ValueError) as exc:
                self.note.setText(f"Game opens, but the ship will not move: {exc}.")
        else:
            self.note.setText("")
        self.app.game.launch(self.speed.value(), self.debug.isChecked())

    def recenter(self):
        self.note.setText(self.app.game.recenter()[1])

    def refresh(self):
        game, classifier, stream = self.app.game, self.app.classifier, self.app.stream
        result = classifier.result
        live = result["valid"] and classifier.running
        self.compass.set(result["gesture"] if live else "REST", result["confidence"] if live else 0.0)
        self.status.set("Sensor", "ONLINE" if stream.streaming else "OFFLINE")
        self.status.set("Classifier", classifier.artifact["model_name"] if classifier.running else "OFF")
        self.status.set("Game", "RUNNING" if game.running else "CLOSED")
        self.status.set("Score", game.status.get("score", 0) if game.running else "—")
        self.status.set("Game FPS", f"{game.status.get('fps', 0):.0f}" if game.running else "—")
        self.status.set("Sample rate", f"{stream.rates()[0]:.0f} Hz")
        self.btn_launch.setEnabled(not game.running)
        self.btn_close.setEnabled(game.running)
        self.btn_recenter.setEnabled(stream.streaming)
