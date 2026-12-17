import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGridLayout,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar, QSizePolicy,
                             QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import config
from data_collection import collector as col
from data_collection import dataset_manager as dm
from data_collection import preprocessing as pp
from gui import theme
from gui.widgets import HudPanel, Readouts, SensorReadouts, SignalPlots, button, muted

ARROWS = {"UP": "▲", "DOWN": "▼", "LEFT": "◀", "RIGHT": "▶", "REST": "●"}


def phase_text(step):
    """(big prompt, instruction) for one protocol step."""
    name = step["label"].replace("_", " ")
    arrow = ARROWS.get(step["label"], "◆")
    return {"neutral": (f"PREPARE: {name}", "Hold your neutral pose until the countdown ends."),
            "active": (f"{arrow}  {name}", "Move now and HOLD."),
            "return": ("RETURN", "Go back to your neutral pose."),
            "rest": ("REST", "Stay relaxed in the neutral pose.")}[step["phase"]]


def clock(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


class ReviewDialog(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        frame, t, values, fields = dm.load_recording(path)
        self.setWindowTitle(path)
        self.resize(1100, 640)
        layout = QVBoxLayout(self)
        t = t - t[0]
        groups = [("Orientation (deg)", config.ORIENTATION_FIELDS), ("Accelerometer (m/s²)", config.ACCEL_FIELDS),
                  ("Gyroscope (deg/s)", config.GYRO_FIELDS)]
        active = frame[frame["phase"] == "active"]
        trials = [(t[g.index[0]], t[g.index[-1]], g["label"].iloc[0]) for _, g in active.groupby("cycle")]
        for title, names in groups:
            if names[0] not in fields:
                continue
            plot = pg.PlotWidget(title=title)
            plot.showGrid(x=True, y=True, alpha=0.2)
            for start, end, label in trials:
                plot.addItem(pg.LinearRegionItem((start, end), movable=False, brush=(255, 31, 61, 35),
                                                 pen=pg.mkPen(None)))
                text = pg.TextItem(ARROWS.get(label, label), color=theme.MUTED, anchor=(0.5, 0))
                plot.addItem(text, ignoreBounds=True)
                text.setPos((start + end) / 2, float(values[:, config.ALL_FIELDS.index(names[0])].max()))
            for name, color in zip(names, theme.TRACES):
                plot.plot(t, values[:, config.ALL_FIELDS.index(name)], pen=pg.mkPen(color, width=1.3))
            layout.addWidget(plot)
        layout.addWidget(muted("Shaded = PERFORM phase (labelled with the gesture shown). Traces are X/roll, "
                               "Y/pitch, Z/yaw."))
        theme.dark_title_bar(self)


class CollectionPage(QWidget):
    title = "DATA COLLECTION"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._recordings = []
        self._last_state = col.IDLE
        root = QHBoxLayout(self)
        left, middle, right = QVBoxLayout(), QVBoxLayout(), QVBoxLayout()
        root.addLayout(left, 4)
        root.addLayout(middle, 3)
        root.addLayout(right, 3)

        # ---- session setup --------------------------------------------
        self.setup = HudPanel("Session setup")
        grid = QGridLayout()
        self.dataset = QComboBox()
        self.dataset.setEditable(True)
        self.dataset.currentTextChanged.connect(lambda _: self.reload())
        self.participant = QLineEdit()
        self.participant.setPlaceholderText("optional ID, e.g. S01 (never a name)")
        self.participant.setMaxLength(12)
        self.hand = QComboBox()
        for text, key in (("Not specified", ""), ("Left hand", "left"), ("Right hand", "right")):
            self.hand.addItem(text, key)
        self.day = QSpinBox()
        self.day.setRange(1, 30)
        self.day.setPrefix("Day ")
        self.labels = QLineEdit(", ".join(config.GESTURES))
        self.labels.setToolTip("Gestures of the session, in the order they are cued. REST is added automatically.\n"
                               "The game is driven by UP, DOWN, LEFT and RIGHT; other names are trained and shown "
                               "live but do not move the ship.")
        self.labels.textChanged.connect(lambda _: self.update_plan())
        self.reps = QSpinBox()
        self.reps.setRange(1, 100)
        self.reps.setValue(config.DEFAULT_REPS)
        self.reps.valueChanged.connect(lambda _: self.update_plan())
        rows = [("Dataset", self.dataset, "Participant", self.participant),
                ("Hand", self.hand, "Session", self.day),
                ("Repetitions", self.reps, None, None)]
        for r, (a, wa, b, wb) in enumerate(rows):
            grid.addWidget(QLabel(a), r, 0)
            grid.addWidget(wa, r, 1)
            if b:
                grid.addWidget(QLabel(b), r, 2)
                grid.addWidget(wb, r, 3)
        grid.addWidget(QLabel("Gestures"), 3, 0)
        grid.addWidget(self.labels, 3, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.setup.body.addLayout(grid)

        timing = QGridLayout()
        self.timing = {}
        for i, (key, caption, value, low) in enumerate((("prepare_s", "Prepare (s)", config.PREPARE_S, 0.5),
                                                        ("perform_s", "Perform (s)", config.PERFORM_S, 1.0),
                                                        ("return_s", "Return (s)", config.RETURN_S, 0.5),
                                                        ("rest_s", "Rest (s)", config.REST_S, 0.0))):
            spin = QDoubleSpinBox()
            spin.setRange(low, 20.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setValue(value)
            spin.valueChanged.connect(lambda _: self.update_plan())
            timing.addWidget(QLabel(caption), 0, i)
            timing.addWidget(spin, 1, i)
            self.timing[key] = spin
        self.setup.body.addLayout(timing)
        self.record_rest = QCheckBox("Record the Rest phase")
        self.record_rest.setChecked(True)
        self.setup.body.addWidget(self.record_rest)
        self.plan = muted()
        self.setup.body.addWidget(self.plan)
        left.addWidget(self.setup)

        # ---- session activity -----------------------------------------
        activity = HudPanel("Session activity")
        self.prompt = QLabel("READY")
        self.prompt.setAlignment(Qt.AlignCenter)
        self.prompt.setMinimumHeight(90)
        self.prompt.setWordWrap(True)
        activity.body.addWidget(self.prompt)
        self.instruction = muted("One session records every gesture, repeated, into one file.")
        self.instruction.setAlignment(Qt.AlignCenter)
        activity.body.addWidget(self.instruction)
        self.upcoming = muted()
        self.upcoming.setAlignment(Qt.AlignCenter)
        activity.body.addWidget(self.upcoming)
        self.progress = QProgressBar()               # current phase
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        self.session_progress = QProgressBar()       # whole session
        self.session_progress.setRange(0, 1000)
        self.session_progress.setFormat("Session %p%")
        activity.body.addWidget(self.progress)
        activity.body.addWidget(self.session_progress)
        self.counts = Readouts(["Trial", "Samples", "Time left", "Lost packets"], 4, 15)
        activity.body.addWidget(self.counts)
        row = QHBoxLayout()
        self.btn_start = button("START SESSION", True, self.start)
        self.btn_pause = button("PAUSE", on_click=self.toggle_pause)
        self.btn_stop = button("END SESSION", on_click=self.end_session)
        for b in (self.btn_start, self.btn_pause, self.btn_stop):
            row.addWidget(b)
        activity.body.addLayout(row)
        self.note = muted()
        activity.body.addWidget(self.note)
        left.addWidget(activity)
        left.addStretch(1)

        live = HudPanel("Live sensor")
        self.readouts = SensorReadouts(15)
        live.body.addWidget(self.readouts)
        self.plots = SignalPlots()
        live.body.addWidget(self.plots, 1)
        middle.addWidget(live, 1)

        library = HudPanel("Recordings")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Recorded", "Gestures", "Trials", "Samples"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.table.doubleClicked.connect(lambda _: self.review())
        library.body.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(button("REVIEW", on_click=self.review))
        row.addWidget(button("DELETE", on_click=self.delete))
        library.body.addLayout(row)
        self.summary = muted()
        library.body.addWidget(self.summary)
        right.addWidget(library)
        self._style_prompt("READY", theme.MUTED)
        self.update_plan()

    # ---- helpers ------------------------------------------------------
    def timings(self):
        return {key: spin.value() for key, spin in self.timing.items()}

    def update_plan(self):
        labels = dm.parse_labels(self.labels.text())
        cycles = len(labels) * self.reps.value()
        cycle_s = sum(self.timings().values())
        self.plan.setText(f"{len(labels)} gestures × {self.reps.value()} repetitions = {cycles} trials of "
                          f"{cycle_s:g} s. Session length {clock(cycles * cycle_s)}." if labels
                          else "Enter at least one gesture.")

    def on_show(self):
        current = self.dataset.currentText() or "session_1"
        self.dataset.blockSignals(True)
        self.dataset.clear()
        self.dataset.addItems(dm.list_datasets())
        self.dataset.setEditText(current)
        self.dataset.blockSignals(False)
        self.reload()

    def reload(self):
        name = self.dataset.currentText().strip()
        self._recordings = dm.list_recordings(name) if name else []
        self.table.setRowCount(len(self._recordings))
        for r, rec in enumerate(self._recordings):
            s = rec["created"]                                  # YYYYmmdd_HHMMSS
            when = f"{s[4:6]}-{s[6:8]} {s[9:11]}:{s[11:13]}" if len(s) >= 13 else rec["file"]
            if rec["participant"]:
                when += f" {rec['participant']}"
            when += (" SIM" if rec["simulated"] else "") + (" (partial)" if rec["interrupted"] else "")
            for c, value in enumerate([when, ", ".join(rec["labels"]), rec["trials"], rec["samples"]]):
                item = QTableWidgetItem(str(value))
                item.setToolTip(rec["path"])
                self.table.setItem(r, c, item)
        self.summary.setText(f"{len(self._recordings)} recording(s). One complete session is enough to train; "
                             "2 or more give an honest test on unseen recordings.")

    def selected(self):
        row = self.table.currentRow()
        return self._recordings[row] if 0 <= row < len(self._recordings) else None

    def review(self):
        rec = self.selected()
        if rec:
            try:
                ReviewDialog(rec["path"], self).exec_()
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot open", str(exc))

    def delete(self):
        rec = self.selected()
        if rec and self.app.collector.state != col.IDLE:
            self.note.setText("Finish the running session before deleting recordings.")
        elif rec and QMessageBox.question(self, "Delete recording",
                                          f"Move {rec['file']} to datasets/_trash?") == QMessageBox.Yes:
            dm.delete_recording(rec["path"])
            self.reload()

    # ---- session control ----------------------------------------------
    def start(self):
        name = dm.safe_name(self.dataset.currentText())
        if not name:
            self.note.setText("Enter a dataset name.")
            return
        self.dataset.setEditText(name)
        meta = {"participant": dm.safe_name(self.participant.text()), "hand": self.hand.currentData(),
                "session_day": self.day.value()}
        if meta["participant"]:
            done = [r for r in dm.list_recordings(name)
                    if (r["participant"], r["hand"], r["session_day"]) ==
                    (meta["participant"], meta["hand"], meta["session_day"])]
            if done and QMessageBox.question(
                    self, "Already recorded",
                    f"{meta['participant']} already has a recording for this hand and day:\n{done[-1]['file']}\n\n"
                    "Record another?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        try:
            self.app.collector.start(name, self.labels.text(), self.reps.value(),
                                     record_rest=self.record_rest.isChecked(), meta=meta, **self.timings())
            self.note.setText("")
        except (RuntimeError, ValueError) as exc:
            self.note.setText(str(exc))

    def toggle_pause(self):
        collector = self.app.collector
        try:
            if collector.state == col.PAUSED:
                collector.resume()
            else:
                collector.pause()
        except RuntimeError as exc:
            self.note.setText(str(exc))

    def end_session(self):
        collector = self.app.collector
        if collector.state == col.IDLE:
            return
        was_paused = collector.state == col.PAUSED
        collector.pause()
        done = collector.completed_cycles()
        if not done:
            collector.stop(discard=True)
            return
        box = QMessageBox(QMessageBox.Question, "End session",
                          f"{done} of {collector.cycles_total} gesture trials are complete. Save them as a partial "
                          "recording?", parent=self)
        save = box.addButton("Save", QMessageBox.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.DestructiveRole)
        box.addButton("Continue session", QMessageBox.RejectRole)
        box.exec_()
        if box.clickedButton() is save:
            collector.stop()
        elif box.clickedButton() is discard:
            collector.stop(discard=True)
        elif not was_paused:
            self.toggle_pause()

    def _style_prompt(self, text, color):
        self.prompt.setText(text)
        self.prompt.setStyleSheet(f"font-size:30px; font-weight:700; letter-spacing:3px; color:{color};"
                                  f"border:1px solid {theme.BORDER}; background:{theme.RAISED};")

    def update_recording(self, status):
        """Driven by the main window timer, also while another page is open."""
        collector = self.app.collector
        state = status["state"]
        busy = state != col.IDLE
        self.btn_start.setEnabled(not busy and self.app.stream.streaming)
        self.btn_pause.setEnabled(state in (col.RECORDING, col.PAUSED))
        self.btn_pause.setText("RESUME" if state == col.PAUSED else "PAUSE")
        self.btn_stop.setEnabled(busy)
        self.setup.setEnabled(not busy)
        if busy:
            step = status["step"]
            if state == col.COUNTDOWN:
                self._style_prompt(f"GET READY  {int(status['left']) + 1}", theme.AMBER)
                self.instruction.setText("Take your neutral pose.")
            else:
                prompt, instruction = phase_text(step)
                if state == col.PAUSED:
                    self._style_prompt("PAUSED", theme.AMBER)
                    self.instruction.setText(status["message"])
                else:
                    self._style_prompt(f"{prompt}   {status['left']:.1f}",
                                       theme.RED if step["phase"] == "active" else theme.TEXT)
                    self.instruction.setText(instruction)
                self.progress.setValue(int(100 * (1 - status["left"] / step["seconds"])))
            later = [s["label"] for s in collector.steps if s["phase"] == "active" and s["cycle"] > step["cycle"]]
            self.upcoming.setText(f"Next: {later[0]}" if later else "Last trial")
            self.session_progress.setValue(int(1000 * status["elapsed"] / status["total"]))
            self.counts.set("Trial", f"{step['cycle']} / {collector.cycles_total}")
            self.counts.set("Samples", status["samples"])
            self.counts.set("Time left", clock(status["total"] - status["elapsed"]))
            self.counts.set("Lost packets", self.app.stream.lost_packets)
        elif self._last_state != col.IDLE:
            self._style_prompt("READY", theme.MUTED)
            self.instruction.setText(collector.message)
            self.upcoming.setText("")
            self.progress.setValue(0)
            self.session_progress.setValue(0)
            self.reload()
        self._last_state = state

    def refresh(self):
        self.readouts.show_values(self.app.stream.latest())
        t, v = self.app.stream.buffer.last(4.0)
        self.plots.show_series(*pp.plot_series(t, v, self.app.classifier.neutral, self.app.stream.fields))
