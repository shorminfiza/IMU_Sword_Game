"""Model training, in the three steps of the BioWave training window: Data, Models, Results."""
import os
import threading

from PyQt5.QtCore import QThread, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QDesktopServices
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                             QPlainTextEdit, QProgressBar, QSizePolicy, QSpinBox, QStackedWidget, QTabWidget,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import config
from data_collection import collector as col
from data_collection import dataset_manager as dm
from data_collection import preprocessing as pp
from gui import theme
from gui.widgets import HudPanel, button, muted
from models import model_registry, train

RECOMMENDED = ("Random Forest", "Extra Trees", "SVM")


class TrainWorker(QThread):
    progress = pyqtSignal(float, str)
    done = pyqtSignal(object)

    def __init__(self, args, kwargs):
        super().__init__()
        self.args, self.kwargs = args, kwargs

    def run(self):
        try:
            self.done.emit(train.train(*self.args, progress=self.progress.emit, **self.kwargs))
        except Exception as exc:
            self.done.emit(exc)


def table(columns):
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setMinimumHeight(110)
    t.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
    return t


def cell(text):
    item = QTableWidgetItem(str(text))
    item.setTextAlignment(Qt.AlignCenter)
    return item


def spin(value, low, high, step, decimals=2):
    box = QDoubleSpinBox() if isinstance(value, float) else QSpinBox()
    if isinstance(box, QDoubleSpinBox):
        box.setDecimals(decimals)
        box.setRange(float(low), float(high))
        box.setSingleStep(float(step))
    else:
        box.setRange(int(low), int(high))
        box.setSingleStep(max(1, int(step)))
    box.setValue(value)
    return box


class TrainingPage(QWidget):
    title = "MODEL TRAINING"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._results = []
        self._worker = None
        self._cancel = threading.Event()
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_data_tab()
        self._build_model_tab()
        self._build_results_tab()

        bar = QHBoxLayout()
        self.btn_train = button("TRAIN SELECTED MODELS", True, self.start)
        self.btn_stop = button("STOP", on_click=self.stop)
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.btn_train)
        bar.addWidget(self.btn_stop)
        self.progress = QProgressBar()
        bar.addWidget(self.progress, 1)
        root.addLayout(bar)
        self.note = muted()
        root.addWidget(self.note)

    # ---- step 1: data -------------------------------------------------
    def _build_data_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        row = QHBoxLayout()
        row.addWidget(QLabel("Dataset"))
        self.dataset = QComboBox()
        self.dataset.setMinimumWidth(240)
        self.dataset.currentTextChanged.connect(lambda _: self.load_recordings())
        row.addWidget(self.dataset)
        row.addWidget(button("CHECK ALL", on_click=lambda: self.check_all(True)))
        row.addWidget(button("CHECK NONE", on_click=lambda: self.check_all(False)))
        row.addWidget(button("ADD FILES", on_click=self.add_files, tip="Add recordings from another dataset"))
        row.addStretch(1)
        layout.addLayout(row)
        self.files = QTableWidget(0, 6)
        self.files.setHorizontalHeaderLabels(["Use / recording", "Dataset", "Gestures", "Trials", "Samples", "Hand"])
        self.files.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.files.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.files.verticalHeader().setVisible(False)
        self.files.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.files.itemChanged.connect(lambda _: self.summarise())
        layout.addWidget(self.files, 1)
        self.data_summary = muted()
        layout.addWidget(self.data_summary)
        self.tabs.addTab(tab, "1  Data")

    def load_recordings(self):
        name = self.dataset.currentText()
        self._show_files(dm.list_recordings(name) if name else [])

    def _show_files(self, recordings, checked=None):
        self._recordings = recordings
        self.files.blockSignals(True)
        self.files.setRowCount(len(recordings))
        for r, rec in enumerate(recordings):
            name = QTableWidgetItem(rec["file"] + ("  SIM" if rec["simulated"] else ""))
            name.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            name.setCheckState(Qt.Checked if checked is None or rec["path"] in checked else Qt.Unchecked)
            self.files.setItem(r, 0, name)
            values = [rec["dataset"], ", ".join(rec["labels"]), rec["trials"] or "—", rec["samples"], rec["hand"] or "—"]
            for c, value in enumerate(values, 1):
                self.files.setItem(r, c, cell(value))
        self.files.blockSignals(False)
        self.summarise()

    def selected_paths(self):
        return [rec["path"] for r, rec in enumerate(self._recordings)
                if self.files.item(r, 0).checkState() == Qt.Checked]

    def check_all(self, on):
        for r in range(self.files.rowCount()):
            self.files.item(r, 0).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def add_files(self):
        os.makedirs(config.DATASETS_DIR, exist_ok=True)
        paths, _ = QFileDialog.getOpenFileNames(self, "Add recordings", config.DATASETS_DIR, "Recordings (*.csv)")
        if not paths:
            return
        everything = {os.path.normcase(os.path.abspath(rec["path"])): rec
                      for name in dm.list_datasets() for rec in dm.list_recordings(name)}
        have = {rec["path"] for rec in self._recordings}
        added = [everything[k] for k in (os.path.normcase(os.path.abspath(p)) for p in paths) if k in everything]
        checked = set(self.selected_paths()) | {rec["path"] for rec in added}
        self._show_files(self._recordings + [rec for rec in added if rec["path"] not in have], checked)
        if len(added) < len(paths):
            self.note.setText("Only recordings inside the datasets folder can be added.")

    def summarise(self):
        chosen = set(self.selected_paths())
        labels = dm.order_labels(label for rec in self._recordings if rec["path"] in chosen for label in rec["labels"])
        self.data_summary.setText(f"{len(chosen)} recording(s) ticked. Gestures: {', '.join(labels) or 'none'}.")

    # ---- step 2: models -----------------------------------------------
    def _build_model_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        left = QVBoxLayout()
        self.model_list = QListWidget()
        self.param_stack = QStackedWidget()
        self.param_widgets = {}
        for name, spec in model_registry.MODELS.items():
            item = QListWidgetItem(name)
            item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            item.setCheckState(Qt.Checked if name in RECOMMENDED else Qt.Unchecked)
            self.model_list.addItem(item)
            page = QWidget()
            form = QFormLayout(page)
            summary = muted(spec.summary)
            form.addRow(summary)
            widgets = {}
            for p in spec.params:
                if p.choices:
                    w = QComboBox()
                    w.addItems(p.choices)
                    w.setCurrentText(p.default)
                else:
                    w = spin(p.default, p.minimum, p.maximum, p.step, 3)
                w.setToolTip(p.tooltip)
                form.addRow(p.label, w)
                widgets[p.key] = w
            self.param_widgets[name] = widgets
            self.param_stack.addWidget(page)
        self.model_list.currentRowChanged.connect(self.param_stack.setCurrentIndex)
        self.model_list.setCurrentRow(0)
        left.addWidget(self.model_list, 1)
        row = QHBoxLayout()
        for text, names in (("RECOMMENDED", RECOMMENDED), ("ALL", None), ("NONE", ())):
            row.addWidget(button(text, on_click=lambda n=names: self.check_models(n)))
        left.addLayout(row)
        layout.addLayout(left, 2)

        settings = HudPanel("Model settings")
        settings.body.addWidget(self.param_stack)
        settings.body.addStretch(1)
        layout.addWidget(settings, 2)

        data = HudPanel("Data preparation")
        form = QFormLayout()
        self.spins = {}
        for key, caption, value, low, high, step, tip in (
                ("window_s", "Window (s)", config.WINDOW_S, 0.2, 2.0, 0.05,
                 "Length of one analysis window. Longer is steadier but reacts more slowly."),
                ("step_s", "Step (s)", config.STEP_S, 0.02, 1.0, 0.02, "Gap between training windows."),
                ("reaction_trim_s", "Reaction trim (s)", config.REACTION_TRIM_S, 0.0, 1.5, 0.1,
                 "Ignored at the start of every PERFORM cue."),
                ("min_motion_deg", "Min motion (°)", config.MIN_MOTION_DEG, 0.0, 45.0, 1.0,
                 "Gesture windows that never leave neutral by this much are dropped.")):
            self.spins[key] = spin(float(value), low, high, step)
            self.spins[key].setToolTip(tip)
            form.addRow(caption, self.spins[key])
        self.split = QComboBox()
        for key, text in train.SPLITS.items():
            self.split.addItem(text, key)
        self.split.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.split.setMinimumContentsLength(18)
        self.split.currentIndexChanged.connect(
            lambda _: self.test_share.setEnabled(self.split.currentData() == "trials"))
        form.addRow("Test data", self.split)
        self.test_share = spin(0.2, 0.05, 0.5, 0.05)
        form.addRow("Test share", self.test_share)
        self.seed = spin(42, 0, 99999, 1)
        form.addRow("Random seed", self.seed)
        self.run_name = QLineEdit("run")
        form.addRow("Run name", self.run_name)
        data.body.addLayout(form)
        self.rest = QCheckBox("Include REST class (recommended)")
        self.balanced = QCheckBox("Balance classes")
        self.auto_load = QCheckBox("Load the best model after training")
        for box in (self.rest, self.balanced, self.auto_load):
            box.setChecked(True)
            data.body.addWidget(box)
        data.body.addStretch(1)
        layout.addWidget(data, 3)
        self.tabs.addTab(tab, "2  Models")

    def check_models(self, names):
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            item.setCheckState(Qt.Checked if names is None or item.text() in names else Qt.Unchecked)

    def selected_models(self):
        return [self.model_list.item(i).text() for i in range(self.model_list.count())
                if self.model_list.item(i).checkState() == Qt.Checked]

    def params(self, name):
        return {key: w.currentText() if isinstance(w, QComboBox) else w.value()
                for key, w in self.param_widgets[name].items()}

    # ---- step 3: results ----------------------------------------------
    def _build_results_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.compare = table(["Model", "Accuracy", "Balanced acc.", "Macro F1", "Train time", "Predict"])
        self.compare.verticalHeader().setVisible(False)
        self.compare.setSelectionMode(QAbstractItemView.SingleSelection)
        self.compare.itemSelectionChanged.connect(self.show_selected)
        layout.addWidget(self.compare, 3)
        row = QHBoxLayout()
        self.btn_use = button("USE SELECTED MODEL FOR LIVE TRACKING", True, self.use_selected)
        self.btn_folder = button("OPEN MODEL FOLDER", on_click=self.open_folder)
        self.btn_use.setEnabled(False)
        self.btn_folder.setEnabled(False)
        row.addWidget(self.btn_use)
        row.addWidget(self.btn_folder)
        row.addWidget(button("LOAD PREVIOUS RUN", on_click=self.load_previous))
        layout.addLayout(row)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMinimumHeight(80)
        self.summary.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        layout.addWidget(self.summary, 2)
        row = QHBoxLayout()
        confusion = HudPanel("Confusion matrix (rows = actual)")
        self.confusion = table([])
        confusion.body.addWidget(self.confusion)
        row.addWidget(confusion, 3)
        per_class = HudPanel("Per class")
        self.per_class = table(["Precision", "Recall", "F1", "Windows"])
        per_class.body.addWidget(self.per_class)
        row.addWidget(per_class, 2)
        layout.addLayout(row, 4)
        self.tabs.addTab(tab, "3  Results")

    # ---- page ---------------------------------------------------------
    def on_show(self):
        current = self.dataset.currentText() or self.app.collection.dataset.currentText()
        names = dm.list_datasets()
        ticked = set(self.selected_paths()) if hasattr(self, "_recordings") else set()
        known = {rec["path"] for rec in getattr(self, "_recordings", [])}
        self.dataset.blockSignals(True)
        self.dataset.clear()
        self.dataset.addItems(names)
        if current in names:
            self.dataset.setCurrentText(current)
        self.dataset.blockSignals(False)
        name = self.dataset.currentText()
        recordings = dm.list_recordings(name) if name else []
        # keep the ticks; recordings made since the last visit start ticked
        self._show_files(recordings, {r["path"] for r in recordings
                                      if r["path"] in ticked or r["path"] not in known})

    def refresh(self):
        """Nothing live on this page."""

    @property
    def busy(self):
        return self._worker is not None and self._worker.isRunning()

    def start(self):
        if self.busy:
            return
        names, paths = self.selected_models(), self.selected_paths()
        if self.app.collector.state != col.IDLE:
            self.note.setText("Finish the running recording session before training.")
            return
        if not paths or not names:
            self.note.setText("Tick at least one recording (step 1) and one model (step 2).")
            return
        prep = pp.PrepConfig(**{key: box.value() for key, box in self.spins.items()})
        self._cancel = threading.Event()
        kwargs = dict(params={n: self.params(n) for n in names}, prep=prep, include_rest=self.rest.isChecked(),
                      split=self.split.currentData(), test_share=self.test_share.value(), seed=self.seed.value(),
                      balanced=self.balanced.isChecked(), run_name=self.run_name.text().strip() or "run",
                      paths=paths, cancel=self._cancel)
        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.note.setText("Training …")
        self._worker = TrainWorker((self.dataset.currentText(), names), kwargs)
        self._worker.progress.connect(self.on_progress)
        self._worker.done.connect(self.on_done)
        self._worker.start()

    def stop(self):
        self._cancel.set()
        self.btn_stop.setEnabled(False)
        self.note.setText("Stopping after the current model …")

    def shutdown(self):
        """Called on app exit: a running thread must not be destroyed."""
        self._cancel.set()
        if self._worker is not None:
            self._worker.wait()

    def on_progress(self, fraction, text):
        self.progress.setValue(int(100 * fraction))
        self.progress.setFormat(f"{text}  %p%")

    def on_done(self, result):
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if isinstance(result, Exception):
            self.progress.setValue(0)
            self.progress.setFormat("%p%")
            self.note.setText(f"Training failed: {result}")
            return
        self.show_results(result)
        best_path, best = self._results[0]
        text = f"Saved {len(result)} model(s). Best: {best['model_name']} ({best['metrics']['accuracy']:.1%})."
        if best["simulated"]:
            text += " SIMULATED DATA."
        if self.auto_load.isChecked() and self.app.load_model(best_path, show=False):
            text += " It is loaded for live tracking."
        self.note.setText(text)

    def show_results(self, results):
        self._results = sorted(results, key=lambda r: (-r[1]["metrics"]["f1"], -r[1]["metrics"]["accuracy"]))
        self.compare.setRowCount(len(self._results))
        for r, (_, art) in enumerate(self._results):
            m = art["metrics"]
            values = [art["model_name"] + ("  (best)" if r == 0 and len(results) > 1 else ""),
                      f"{m['accuracy']:.1%}", f"{m.get('balanced_accuracy', 0):.1%}", f"{m['f1']:.1%}",
                      f"{art.get('train_seconds', 0):.1f} s", f"{art.get('latency_ms', 0):.1f} ms"]
            for c, value in enumerate(values):
                self.compare.setItem(r, c, cell(value))
        self.compare.selectRow(0)
        self.show_selected()
        self.btn_use.setEnabled(True)
        self.btn_folder.setEnabled(True)
        self.tabs.setCurrentIndex(2)

    def selected_result(self):
        row = self.compare.currentRow()
        return self._results[row] if 0 <= row < len(self._results) else None

    def show_selected(self):
        result = self.selected_result()
        if not result:
            return
        art = result[1]
        classes, matrix = art["classes"], art["metrics"]["confusion"]
        self.summary.setPlainText(art.get("summary_text", art.get("validation", "")))
        self.confusion.setColumnCount(len(classes))
        self.confusion.setRowCount(len(classes))
        self.confusion.setHorizontalHeaderLabels(classes)
        self.confusion.setVerticalHeaderLabels(classes)
        for r, values in enumerate(matrix):
            total = max(1, sum(values))
            for c, v in enumerate(values):
                share = v / total
                item = cell(f"{v}  ({share:.0%})")
                base = (255, 31, 61) if r == c else (255, 140, 40)
                item.setBackground(QColor(*base, int(20 + 200 * share) if v else 0))
                self.confusion.setItem(r, c, item)
        self.per_class.setRowCount(len(classes))
        self.per_class.setVerticalHeaderLabels(classes)
        for r, name in enumerate(classes):
            m = art["metrics"]["per_class"][name]
            for c, value in enumerate([f"{m['precision']:.1%}", f"{m['recall']:.1%}", f"{m['f1']:.1%}",
                                       m["support"]]):
                self.per_class.setItem(r, c, cell(value))

    def use_selected(self):
        result = self.selected_result()
        if result:
            self.app.load_model(result[0])

    def open_folder(self):
        result = self.selected_result()
        if result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(result[0])))

    def load_previous(self):
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, "Open a saved model (only your own files)", config.MODELS_DIR,
                                              "BioWave IMU models (*.joblib)")
        if not path:
            return
        try:
            self.show_results([(path, model_registry.load(path))])
        except Exception as exc:
            self.note.setText(f"Could not open the run: {exc}")
