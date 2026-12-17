from PyQt5.QtWidgets import (QHBoxLayout, QListWidget, QSizePolicy, QVBoxLayout, QWidget)

from connection.imu_stream import DISCONNECTED
from data_collection import dataset_manager as dm
from data_collection import preprocessing as pp
from gui.connection_dialogs import WiredDialog, WirelessDialog
from gui.widgets import HudPanel, Readouts, SensorReadouts, SignalPlots, button, muted
from models import model_registry


class Dashboard(QWidget):
    title = "DASHBOARD"

    def __init__(self, app):
        super().__init__()
        self.app = app
        root = QHBoxLayout(self)
        left, right = QVBoxLayout(), QVBoxLayout()
        root.addLayout(left, 2)
        root.addLayout(right, 3)

        connect = HudPanel("Hardware link")
        row = QHBoxLayout()
        self.btn_wireless = button("WIRELESS (WI-FI)", True, self.open_wireless)
        self.btn_wired = button("WIRED (USB)", on_click=self.open_wired)
        row.addWidget(self.btn_wireless)
        row.addWidget(self.btn_wired)
        connect.body.addLayout(row)
        self.btn_disconnect = button("DISCONNECT", on_click=self.disconnect_link)
        connect.body.addWidget(self.btn_disconnect)
        self.note = muted("Choose how the BioWave board is connected. Wireless asks for the device access key.")
        connect.body.addWidget(self.note)
        left.addWidget(connect)

        status = HudPanel("Sensor status")
        self.status = Readouts(["Link", "Sample rate", "Packet rate", "Lost packets", "Bad frames", "Firmware"], 2, 16)
        status.body.addWidget(self.status)
        self.fields = muted()
        status.body.addWidget(self.fields)
        left.addWidget(status)

        library = HudPanel("Datasets and models")
        self.datasets, self.models = QListWidget(), QListWidget()
        for widget in (self.datasets, self.models):
            widget.setMinimumHeight(48)
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        library.body.addWidget(muted("Datasets"))
        library.body.addWidget(self.datasets)
        library.body.addWidget(muted("Trained models"))
        library.body.addWidget(self.models)
        left.addWidget(library, 1)

        live = HudPanel("Live sensor")
        self.readouts = SensorReadouts()
        live.body.addWidget(self.readouts)
        self.plots = SignalPlots()
        live.body.addWidget(self.plots, 1)
        right.addWidget(live)

    def on_show(self):
        self.datasets.clear()
        for name in dm.list_datasets():
            recs = dm.list_recordings(name)
            labels = dm.order_labels(label for r in recs for label in r["labels"])
            summary = f"{len(recs)} recording(s): {', '.join(labels)}" if recs else "empty"
            flag = "  [SIMULATED]" if any(r["simulated"] for r in recs) else ""
            self.datasets.addItem(f"{name}   —   {summary}{flag}")
        self.models.clear()
        for _, m in model_registry.list_models():
            flag = "  [SIMULATED]" if m.get("simulated") else ""
            self.models.addItem(f"{m['model_name']}   acc {m['accuracy']:.0%}   {m['dataset']}   {m['created']}{flag}")

    def open_wireless(self):
        WirelessDialog(self.app, self).exec_()
        self._describe()

    def open_wired(self):
        WiredDialog(self.app, self).exec_()
        self._describe()

    def disconnect_link(self):
        self.app.classifier.stop()
        self.app.stream.disconnect()
        self.note.setText("Disconnected.")

    def _describe(self):
        stream = self.app.stream
        if stream.running:
            self.note.setText(f"Connected target: {stream.target}")

    def refresh(self):
        stream = self.app.stream
        sample_rate, packet_rate = stream.rates()
        self.status.set("Link", stream.state.replace("LINK OK - NO IMU DATA", "NO IMU DATA"))
        self.status.set("Sample rate", f"{sample_rate:.1f} Hz")
        self.status.set("Packet rate", f"{packet_rate:.1f} /s")
        self.status.set("Lost packets", stream.lost_packets)
        self.status.set("Bad frames", stream.bad_frames)
        self.status.set("Firmware", stream.firmware or "—")
        if stream.fields:
            text = "Device supplies: " + ", ".join(stream.fields)
            if "acc_x" not in stream.fields:
                text += ". Accelerometer and gyroscope are not sent by this firmware."
        else:
            text = stream.error or "No IMU data yet."
        self.fields.setText(text)
        self.btn_disconnect.setEnabled(stream.state != DISCONNECTED)
        self.readouts.show_values(stream.latest())
        t, v = stream.buffer.last(4.0)
        self.plots.show_series(*pp.plot_series(t, v, self.app.classifier.neutral, stream.fields))
