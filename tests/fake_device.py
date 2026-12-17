"""TEST ONLY. A pretend ESP32-S3 on socket://127.0.0.1:<port> speaking the USB protocol.

The app marks everything recorded from a socket:// source as SIMULATED.
Set ``pose`` to "UP"/"DOWN"/"LEFT"/"RIGHT"/"REST"; the pose is approached smoothly.

    python tests/fake_device.py            # cycles through poses on port 7000
"""
import math
import os
import random
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connection.protocol import HEADER_V2, encode_usb_frame  # noqa: E402

# roll, pitch, yaw change in degrees for each pose
POSES = {"REST": (0, 0, 0), "UP": (0, -30, 0), "DOWN": (0, 30, 0), "LEFT": (0, 0, 32), "RIGHT": (0, 0, -32)}


def bwim_packet(sequence, frames):
    """frames: [(imu_id, imu_ts_us, (roll, pitch, yaw))]. Bytes the app ignores are left zero."""
    body = b""
    for imu_id, ts, rpy in frames:
        frame = bytearray(56)
        struct.pack_into("<IQ", frame, 12, imu_id, ts)
        struct.pack_into("<3f", frame, 40, *rpy)
        body += bytes(frame)
    return HEADER_V2.pack(b"BWIM", 2, len(frames), 56, sequence, 0, 0, 0, 0, 0) + body


def bwio_packet(sequence, frames):
    """frames: [(id, ts_us, rpy, acc, gyro)]."""
    body = b"".join(struct.pack("<IQ9f", i, ts, *rpy, *acc, *gyro) for i, ts, rpy, acc, gyro in frames)
    return HEADER_V2.pack(b"BWIO", 1, len(frames), 48, sequence, 0, 0, 0, 0, 0) + body


class FakeDevice:
    def __init__(self, port=0, family="BWIM", base_yaw=170.0):
        self.family, self.base_yaw = family, base_yaw
        self.pose = "REST"
        self._current = [0.0, 0.0, 0.0]
        self._server = socket.socket()
        self._server.bind(("127.0.0.1", port))
        self._server.listen(1)
        self._server.settimeout(0.2)
        self.url = f"socket://127.0.0.1:{self._server.getsockname()[1]}"
        self._stop = threading.Event()
        self._drop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def drop_link(self):
        """Simulate a pulled cable; the app should reconnect."""
        self._drop.set()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._server.close()

    def _run(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                continue
            with conn:
                try:
                    self._serve(conn)
                except OSError:
                    pass

    def _serve(self, conn):
        conn.settimeout(0.0)
        self._drop.clear()
        streaming, sequence, sample = False, 0, 0
        start = next_t = time.monotonic()
        while not self._stop.is_set() and not self._drop.is_set():
            try:
                command = conn.recv(256)
                if not command:
                    return
                if b"INFO" in command:
                    conn.sendall(b"INFO|FAKE|Simulated|1|0|simulator|500\n\x00")
                if b"USBSTART" in command:
                    streaming = True
                if b"USBSTOP" in command:
                    streaming = False
            except BlockingIOError:
                pass
            next_t += 0.02
            time.sleep(max(0.0, next_t - time.monotonic()))
            frames = []
            for k in range(4):                      # 200 IMU samples per second
                sample += 1
                ts = int((next_t - start + k * 0.005) * 1e6)
                target = POSES[self.pose]
                before = list(self._current)
                self._current = [c + (g - c) * 0.035 for c, g in zip(self._current, target)]
                rpy = [c + random.gauss(0, 0.25) for c in self._current]
                rpy[1] += 4.0
                rpy[2] = (rpy[2] + self.base_yaw + 180) % 360 - 180
                if self.family == "BWIM":
                    frames.append((sample, ts, rpy))
                else:
                    gyro = [(c - b) / 0.005 for c, b in zip(self._current, before)]
                    p = math.radians(rpy[1])
                    frames.append((sample, ts, rpy, (-9.81 * math.sin(p), 0.0, 9.81 * math.cos(p)), gyro))
            if streaming:
                build = bwim_packet if self.family == "BWIM" else bwio_packet
                conn.sendall(encode_usb_frame(build(sequence, frames)))
                sequence += 1


if __name__ == "__main__":
    device = FakeDevice(7000)
    print(f"SIMULATED device at {device.url} - Ctrl+C to stop")
    try:
        while True:
            for pose in ("REST", "UP", "REST", "DOWN", "REST", "LEFT", "REST", "RIGHT"):
                device.pose = pose
                print(pose)
                time.sleep(2)
    except KeyboardInterrupt:
        device.close()
