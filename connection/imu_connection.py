"""Transports to the ESP32-S3: USB serial and authenticated Wi-Fi/UDP.

Each transport offers open(), read() -> list[Packet], close(). The commands are
the ones the existing firmware already implements.
"""
import hashlib
import hmac
import json
import os
import socket
import subprocess
import sys
import time
from urllib.parse import quote

import serial
import serial.tools.list_ports

import config
from connection.protocol import UsbDecoder, parse_packet

ESPRESSIF_VID = 0x303A
USB_BRIDGE_VIDS = {0x1A86, 0x10C4, 0x0403}


def available_ports():
    """[(device, description)], most likely ESP32 ports first."""
    def rank(p):
        return 0 if p.vid == ESPRESSIF_VID else 1 if p.vid in USB_BRIDGE_VIDS else 2
    return [(p.device, p.description) for p in sorted(serial.tools.list_ports.comports(), key=rank)]


def is_simulated(target: str) -> bool:
    """socket:// is used only by tests/fake_device.py. Real hardware is a COM port or wifi://."""
    return str(target).startswith(("socket://", "loop://"))


def _open_serial(port, timeout):
    ser = serial.serial_for_url(port, config.USB_BAUD, timeout=timeout, write_timeout=1.0, do_not_open=True)
    try:
        ser.dtr = False           # do not reset the board when the port opens
        ser.rts = False
    except Exception:
        pass
    ser.open()
    return ser


def probe_port(port, timeout=4.0) -> str:
    """Send INFO and return the reply line, or "" when no BioWave device answers."""
    try:
        with _open_serial(port, 0.2) as ser:
            ser.reset_input_buffer()
            decoder, deadline, asked = UsbDecoder(), time.monotonic() + timeout, 0.0
            while time.monotonic() < deadline:
                if time.monotonic() - asked > 1.0:          # the board may still be booting
                    ser.write(b"INFO\n")
                    asked = time.monotonic()
                decoder.feed(ser.read(max(1, ser.in_waiting)) + b"")
                line = decoder.info_line
                if not line:
                    tail = bytes(decoder._tail)
                    start = tail.find(b"INFO|")
                    if start >= 0 and b"\n" in tail[start:]:
                        line = tail[start:].split(b"\n")[0].decode("ascii", "replace").strip()
                if line:
                    return line
    except (serial.SerialException, OSError):
        pass
    return ""


class SerialTransport:
    KEEPALIVE_S = 1.0

    def __init__(self, port):
        self.port = port
        self._ser = None
        self._decoder = UsbDecoder()
        self._last_command = self._last_packet = 0.0

    def open(self):
        self._ser = _open_serial(self.port, 0.01)
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass
        self._decoder = UsbDecoder()
        self._last_command = self._last_packet = 0.0
        self._ser.write(b"INFO\n")

    def read(self):
        now = time.monotonic()
        if now - self._last_command >= self.KEEPALIVE_S:
            streaming = self._last_packet and now - self._last_packet < self.KEEPALIVE_S
            self._ser.write(b"USBPING\n" if streaming else b"USBSTART\n")
            self._last_command = now
        # a block read with a short timeout: socket:// reports in_waiting as 0 or 1
        packets = self._decoder.feed(self._ser.read(max(4096, self._ser.in_waiting)))
        if packets:
            self._last_packet = time.monotonic()
        return packets

    @property
    def bad_frames(self):
        return self._decoder.bad

    @property
    def info(self):
        return self._decoder.info_line

    def close(self):
        if self._ser is not None:
            try:
                self._ser.write(b"USBSTOP\n")
                self._ser.flush()
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


def parse_info(line):
    """INFO|id|name|imu_ready|wifi_saved|firmware[|rate] -> dict, or None."""
    p = line.split("|")
    if len(p) < 6 or p[0] != "INFO":
        return None
    return {"id": p[1], "name": p[2], "imu_ready": p[3] == "1", "wifi_saved": p[4] == "1", "firmware": p[5]}


def provision(port, ssid, password, timeout=10.0):
    """Store Wi-Fi credentials on the board over USB (it then restarts)."""
    line = f"PROVISION|{quote(ssid, safe='')}|{quote(password, safe='')}\n".encode()
    if len(line) > 255:
        raise RuntimeError("Wi-Fi name and password are too long for the firmware.")
    with _open_serial(port, 0.3) as ser:
        time.sleep(1.5)
        ser.reset_input_buffer()
        ser.write(line)
        ser.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reply = ser.readline().decode("utf-8", "replace").strip()
            if reply.startswith("ACK|PROVISIONED"):
                return
            if reply.startswith("ERR|"):
                raise RuntimeError(f"The board rejected the credentials: {reply}")
    raise RuntimeError("The board did not answer. Check the port and try again.")


def current_ssid() -> str:
    if sys.platform != "win32":
        return ""
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True,
                             errors="replace", timeout=8, creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    for row in out.splitlines():
        row = row.strip()
        if row.startswith("SSID") and ":" in row:
            return row.split(":", 1)[1].strip()
    return ""


# ---------------------------------------------------------------- Wi-Fi
class AuthError(RuntimeError):
    """The board refused the access key. Retrying with the same key cannot help."""


def key_problem(key) -> str:
    key = str(key or "").strip()
    if not key:
        return "Enter the device access key."
    if key == "CHANGE_THIS_TO_A_LONG_RANDOM_KEY":
        return "That is the placeholder text, not a key."
    if len(key) < 16:
        return "The access key has at least 16 characters."
    return ""


def load_access_key(path=None) -> str:
    try:
        with open(path or config.DEVICE_SECRET_PATH, "r", encoding="utf-8") as fh:
            return str(json.load(fh).get("device_access_key", "")).strip()
    except (OSError, ValueError, AttributeError):
        return ""


def save_access_key(key, path=None):
    with open(path or config.DEVICE_SECRET_PATH, "w", encoding="utf-8") as fh:
        json.dump({"device_access_key": key}, fh)


def forget_access_key(path=None):
    try:
        os.remove(path or config.DEVICE_SECRET_PATH)
    except OSError:
        pass


def sign(key, *parts) -> str:
    return hmac.new(key.encode(), "|".join(parts).encode(), hashlib.sha256).hexdigest()


def parse_hello(line):
    """HELLO|id|name|mode|ip|imu_ready|streaming|firmware[|rate] -> dict, or None."""
    p = line.split("|")
    if len(p) < 8 or p[0] != "HELLO":
        return None
    return {"id": p[1], "name": p[2], "imu_ready": p[5] == "1", "streaming": p[6] == "1", "firmware": p[7]}


def discover(timeout=2.0, extra_targets=()):
    """[(ip, hello_line)] of devices answering a LAN broadcast from every adapter."""
    local = set()
    try:
        local.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    socks = []
    for ip in [i for i in local if not i.startswith(("127.", "169.254."))] or [""]:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(0.05)
        try:
            s.bind((ip, 0))
            socks.append((ip, s))
        except OSError:
            s.close()
    found, start, last_send = {}, time.monotonic(), 0.0
    try:
        while time.monotonic() - start < timeout:
            resend = time.monotonic() - last_send > timeout / 2
            for ip, s in socks:
                if resend:
                    targets = {"255.255.255.255", *extra_targets}
                    if ip:
                        targets.add(ip.rsplit(".", 1)[0] + ".255")
                    for target in targets:
                        try:
                            s.sendto(b"DISCOVER", (target, config.WIFI_CONTROL_PORT))
                        except OSError:
                            pass
                try:
                    data, addr = s.recvfrom(2048)
                    line = data.decode("utf-8", "replace").strip()
                    if line.startswith("HELLO|"):
                        found[addr[0]] = line
                except OSError:
                    pass
            if resend:
                last_send = time.monotonic()
    finally:
        for _, s in socks:
            s.close()
    return sorted(found.items())


def _text_reply(sock, timeout):
    """The next control reply on a socket that may also be receiving stream packets."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = sock.recvfrom(2048)[0]
        if data[:2] != b"BW":
            return data.decode("utf-8", "replace").strip()
    raise socket.timeout("no reply")


def command(ip, key, name, *payload, attempts=3, timeout=0.8, sock=None):
    """Challenge/response command, exactly as the firmware verifies it."""
    last = None
    dest = (ip, config.WIFI_CONTROL_PORT)
    own = sock is None
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if own else sock
    try:
        for _ in range(attempts):
            try:
                s.settimeout(timeout)
                s.sendto(b"CHALLENGE", dest)
                parts = _text_reply(s, timeout).split("|")
                if len(parts) != 2 or parts[0] != "CHALLENGE":
                    raise RuntimeError("no challenge from the device")
                auth = sign(key, name, parts[1], *payload)
                s.sendto("|".join([name, parts[1], *payload, auth]).encode(), dest)
                reply = _text_reply(s, timeout)
                if reply.startswith("ACK|"):
                    return reply
                if reply == "ERR|AUTH_FAILED":
                    raise AuthError("The board rejected the access key.")
                raise RuntimeError(f"device replied {reply}")
            except AuthError:
                raise
            except (OSError, RuntimeError) as exc:
                last = exc
    finally:
        if own:
            s.close()
    raise RuntimeError(f"No answer from {ip} ({name}: {last}).")


class WifiTransport:
    """Commands and data share one socket, so replies and stream packets arrive on a
    flow this PC opened itself, which Windows Firewall lets through."""
    KEEPALIVE_S = 3.0
    bad_frames = 0

    def __init__(self, ip, key):
        self.ip, self.key = ip, key
        self._sock = None
        self._last_ping = 0.0
        self.info = ""

    def open(self):
        problem = key_problem(self.key)
        if problem:
            raise AuthError(problem)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((self.ip, 1))
            local_ip = probe.getsockname()[0]
        finally:
            probe.close()
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        try:
            s.bind(("", config.WIFI_STREAM_PORT))
        except OSError:
            s.bind(("", 0))
        self._sock = s
        command(self.ip, self.key, "START", local_ip, str(s.getsockname()[1]), sock=s)
        s.settimeout(0.05)
        self._last_ping = time.monotonic()

    def read(self):
        dest = (self.ip, config.WIFI_CONTROL_PORT)
        if time.monotonic() - self._last_ping >= self.KEEPALIVE_S:
            self._last_ping = time.monotonic()
            self._sock.sendto(b"CHALLENGE", dest)            # signed PING follows when it arrives
        try:
            data, addr = self._sock.recvfrom(2048)
        except (socket.timeout, ConnectionResetError):
            return []
        if addr[0] != self.ip:
            return []
        if data[:2] != b"BW":
            parts = data.decode("utf-8", "replace").strip().split("|")
            if parts[0] == "CHALLENGE" and len(parts) == 2:
                self._sock.sendto(f"PING|{parts[1]}|{sign(self.key, 'PING', parts[1])}".encode(), dest)
            return []
        packet = parse_packet(data)
        if packet is None:
            self.bad_frames += 1
            return []
        return [packet]

    def close(self):
        if self._sock is not None:
            try:
                command(self.ip, self.key, "STOP", attempts=1, timeout=0.3, sock=self._sock)
            except (RuntimeError, OSError):
                pass
            self._sock.close()
            self._sock = None


def make_transport(target: str, key: str = ""):
    """"COM5", "socket://host:port" (test device) or "wifi://192.168.x.y"."""
    if target.startswith("wifi://"):
        return WifiTransport(target[7:], key or load_access_key())
    return SerialTransport(target)
