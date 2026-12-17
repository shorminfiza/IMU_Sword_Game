"""Connection dialogs, following the BioWave flow: Wireless (access key, discovery,
Wi-Fi setup over USB) or Wired (COM port)."""
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLineEdit, QVBoxLayout)

from connection import imu_connection as link
from gui import theme
from gui.widgets import button, muted

_running = set()      # keeps worker threads alive even if their dialog is closed first


class Worker(QThread):
    """Probing, discovery and key checks block, so they run off the GUI thread."""
    done = pyqtSignal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as exc:
            self.done.emit(exc)


class Dialog(QDialog):
    def __init__(self, app, title, parent=None):
        super().__init__(parent)
        self.app = app
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(560)
        self.layout = QVBoxLayout(self)
        self.layout.setSpacing(10)
        self.status = muted()
        self._busy_buttons = []
        theme.dark_title_bar(self)

    def say(self, text, color=theme.MUTED):
        self.status.setStyleSheet(f"color:{color};")
        self.status.setText(text)

    def run(self, fn, done, message):
        """Run ``fn`` in the background, then ``done(result)`` here."""
        self.say(message)
        for b in self._busy_buttons:
            b.setEnabled(False)
        worker = Worker(fn)
        _running.add(worker)

        def finish(result):
            if not self.isVisible():
                return
            for b in self._busy_buttons:
                b.setEnabled(True)
            if isinstance(result, Exception):
                self.say(str(result), theme.RED_HOT)
            else:
                done(result)
        worker.done.connect(finish)
        worker.finished.connect(lambda: _running.discard(worker))
        worker.start()

    def button_row(self, *specs):
        """specs: (text, handler, primary, disabled while busy)."""
        row = QHBoxLayout()
        for text, handler, primary, locks in specs:
            b = button(text, primary, handler)
            b.setAutoDefault(False)
            row.addWidget(b)
            if locks:
                self._busy_buttons.append(b)
        self.layout.addLayout(row)

    def release_link(self):
        """A dialog about to use the device must not compete with the running stream."""
        self.app.classifier.stop()
        self.app.stream.disconnect()


def port_box():
    box = QComboBox()
    box.setEditable(True)
    fill_ports(box)
    return box


def fill_ports(box):
    current = box.currentText()
    box.clear()
    for device, description in link.available_ports():
        box.addItem(f"{device}  —  {description}", device)
    if current:
        box.setEditText(current)
    elif not box.count():
        box.lineEdit().setPlaceholderText("no serial ports found: plug in the ESP32-S3 with a data cable")


def port_name(box):
    return box.currentText().split("  —  ")[0].strip()


class WiredDialog(Dialog):
    def __init__(self, app, parent=None):
        super().__init__(app, "Wired connection (USB)", parent)
        self.layout.addWidget(muted("Connect the ESP32-S3 with a USB data cable and choose its port."))
        row = QHBoxLayout()
        self.ports = port_box()
        row.addWidget(self.ports, 1)
        refresh = button("REFRESH", on_click=lambda: fill_ports(self.ports))
        refresh.setAutoDefault(False)
        row.addWidget(refresh)
        self.layout.addLayout(row)
        self.button_row(("AUTO-DETECT", self.detect, False, True), ("CONNECT", self.connect_wired, True, True),
                        ("CANCEL", self.reject, False, False))
        self.layout.addWidget(self.status)

    def detect(self):
        self.release_link()

        def scan():
            for device, _ in link.available_ports():
                if link.probe_port(device):
                    return device
            return ""

        def done(device):
            if device:
                self.ports.setEditText(device)
                self.say(f"BioWave board found on {device}.", theme.OK)
            else:
                self.say("No port answered. Check the cable and close other programs using the port. If the board "
                         "is powered but on Wi-Fi only, use the wireless connection.", theme.AMBER)
        self.run(scan, done, "Probing serial ports …")

    def connect_wired(self):
        port = port_name(self.ports)
        if not port:
            self.say("Choose a port first.", theme.AMBER)
            return
        self.release_link()
        self.app.stream.connect(port)
        self.accept()


class ProvisionDialog(Dialog):
    def __init__(self, app, parent=None):
        super().__init__(app, "Set up Wi-Fi over USB", parent)
        self.layout.addWidget(muted("Connect the board with USB, then send it the name and password of the 2.4 GHz "
                                    "network this PC uses. The board stores them and restarts."))
        row = QHBoxLayout()
        self.ports = port_box()
        row.addWidget(self.ports, 1)
        refresh = button("REFRESH", on_click=lambda: fill_ports(self.ports))
        refresh.setAutoDefault(False)
        row.addWidget(refresh)
        self.layout.addLayout(row)
        form = QFormLayout()
        self.ssid = QLineEdit(link.current_ssid())
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.Password)
        form.addRow("Wi-Fi name (SSID)", self.ssid)
        form.addRow("Wi-Fi password", self.password)
        self.layout.addLayout(form)
        self.button_row(("PROBE PORT", self.probe, False, True), ("SEND WI-FI TO BOARD", self.send, True, True),
                        ("CLOSE", self.reject, False, False))
        self.layout.addWidget(self.status)

    def probe(self):
        port = port_name(self.ports)
        if not port:
            self.say("Choose a port first.", theme.AMBER)
            return
        self.release_link()

        def done(line):
            info = link.parse_info(line)
            if info:
                self.say(f"{info['name']}  |  firmware {info['firmware']}  |  IMU ready: {info['imu_ready']}  |  "
                         f"Wi-Fi saved: {info['wifi_saved']}", theme.OK)
            else:
                self.say("Nothing answered on that port.", theme.AMBER)
        self.run(lambda: link.probe_port(port), done, "Asking the board …")

    def send(self):
        port, ssid, password = port_name(self.ports), self.ssid.text().strip(), self.password.text()
        if not port or not ssid:
            self.say("Choose a port and enter the Wi-Fi name.", theme.AMBER)
            return
        self.release_link()

        def done(_):
            self.password.clear()
            self.say("The board accepted the Wi-Fi details and is restarting. Close this window and search again "
                     "in a few seconds.", theme.OK)
        self.run(lambda: link.provision(port, ssid, password), done, "Sending …")


class WirelessDialog(Dialog):
    def __init__(self, app, parent=None):
        super().__init__(app, "Wireless connection (Wi-Fi)", parent)
        self.hellos = {}
        self.layout.addWidget(muted("The board must be powered and on the same Wi-Fi network as this PC."))
        row = QHBoxLayout()
        self.devices = QComboBox()
        self.devices.setEditable(True)
        self.devices.setInsertPolicy(QComboBox.NoInsert)
        self.devices.lineEdit().setPlaceholderText("pick a board, or type its IP address")
        self.devices.currentTextChanged.connect(lambda _: self.describe())
        row.addWidget(self.devices, 1)
        find = button("DISCOVER", on_click=self.discover)
        find.setAutoDefault(False)
        self._busy_buttons.append(find)
        row.addWidget(find)
        self.layout.addLayout(row)
        self.info = muted("No device selected.")
        self.layout.addWidget(self.info)

        stored = link.load_access_key()
        form = QFormLayout()
        key_row = QHBoxLayout()
        self.key = QLineEdit(stored or app.stream.key)
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setPlaceholderText("device access key (from secrets.h)")
        self.key.returnPressed.connect(self.connect_wireless)
        key_row.addWidget(self.key, 1)
        show = QCheckBox("Show")
        show.toggled.connect(lambda on: self.key.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password))
        key_row.addWidget(show)
        form.addRow("Access key", key_row)
        self.layout.addLayout(form)
        self.remember = QCheckBox("Remember on this PC (saved unencrypted in device_secret.json)")
        self.remember.setChecked(bool(stored))
        self.layout.addWidget(self.remember)

        self.button_row(("SET UP WI-FI OVER USB", self.provision, False, True),
                        ("CONNECT WIRELESS", self.connect_wireless, True, True),
                        ("CANCEL", self.reject, False, False))
        self.layout.addWidget(self.status)
        self._searched = False

    def showEvent(self, event):
        super().showEvent(event)
        if not self._searched:
            self._searched = True
            self.discover()

    def address(self):
        return self.devices.currentText().split("  —  ")[0].strip()

    def describe(self):
        hello = self.hellos.get(self.address())
        if hello:
            self.info.setText(f"{hello['name']}  |  ID {hello['id']}  |  firmware {hello['firmware']}  |  "
                              f"IMU ready: {'yes' if hello['imu_ready'] else 'NO'}"
                              + ("  |  already streaming to another program" if hello["streaming"] else ""))
        else:
            self.info.setText("No device selected." if not self.address() else f"Manual address {self.address()}")

    def discover(self):
        typed = self.address()
        extra = [typed] if typed.count(".") == 3 else []

        def done(found):
            self.hellos = {ip: link.parse_hello(line) for ip, line in found}
            self.devices.clear()
            for ip, hello in self.hellos.items():
                if hello:
                    self.devices.addItem(f"{ip}  —  {hello['name']}")
            if self.devices.count():
                self.say(f"Found {self.devices.count()} board(s). Enter the access key and connect.", theme.OK)
                self.key.setFocus()
            else:
                self.devices.setEditText(typed)
                self.say("No board answered. Check that it is powered and on this Wi-Fi, type its IP address, or "
                         "set up Wi-Fi over USB.", theme.AMBER)
            self.describe()
        self.run(lambda: link.discover(2.5, extra), done, "Searching the network …")

    def provision(self):
        ProvisionDialog(self.app, self).exec_()

    def connect_wireless(self):
        ip, key = self.address(), self.key.text().strip()
        if not ip:
            self.say("Discover a board or type its IP address.", theme.AMBER)
            return
        if link.key_problem(key):
            self.say(link.key_problem(key), theme.AMBER)
            self.key.setFocus()
            return
        self.release_link()

        def done(_):
            if self.remember.isChecked():
                link.save_access_key(key)
            else:
                link.forget_access_key()
            self.app.stream.connect(f"wifi://{ip}", key)
            self.accept()
        self.run(lambda: link.command(ip, key, "PING"), done, "Checking the access key …")
