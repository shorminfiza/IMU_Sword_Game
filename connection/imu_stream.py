"""Acquisition thread: keeps the link alive, de-duplicates IMU samples, buffers them."""
import logging
import threading
import time
from collections import deque

import numpy as np

import config
from connection.imu_connection import AuthError, is_simulated, make_transport

LOG = logging.getLogger("biowave_imu.stream")

DISCONNECTED, CONNECTING, CONNECTED, NO_IMU, RECONNECTING = (
    "DISCONNECTED", "CONNECTING", "STREAMING", "LINK OK - NO IMU DATA", "RECONNECTING")


class RingBuffer:
    """Time + field values of the newest samples. Thread safe."""
    def __init__(self, capacity):
        self.capacity = capacity
        self._t = np.zeros(capacity)
        self._v = np.zeros((capacity, len(config.ALL_FIELDS)))
        self._count = 0
        self._lock = threading.Lock()

    def clear(self):
        with self._lock:
            self._count = 0

    def extend(self, t, v):
        with self._lock:
            for ti, vi in zip(t, v):
                i = self._count % self.capacity
                self._t[i], self._v[i] = ti, vi
                self._count += 1

    def last(self, seconds):
        """(t, values) covering the newest ``seconds``, oldest first."""
        with self._lock:
            n = min(self._count, self.capacity)
            if not n:
                return np.empty(0), np.empty((0, len(config.ALL_FIELDS)))
            idx = np.arange(self._count - n, self._count) % self.capacity
            t, v = self._t[idx], self._v[idx]
        keep = t >= t[-1] - seconds
        return t[keep], v[keep]

    @property
    def total(self):
        return self._count


class IMUStream:
    def __init__(self):
        self.buffer = RingBuffer(int(config.BUFFER_SECONDS * 450))
        self.state = DISCONNECTED
        self.error = ""
        self.target = ""
        self.key = ""
        self.fields = []            # fields the connected device really supplies
        self.firmware = ""
        self.lost_packets = 0
        self.bad_frames = 0
        self.device_restarts = 0
        self.generation = 0         # bumps on every (re)connect or device restart
        self._listeners = []
        self._thread = None
        self._stop = threading.Event()
        self._rate_points = deque()
        self._last_packet = 0.0
        self._last_sample = 0.0

    # ---- public -------------------------------------------------------
    @property
    def simulated(self):
        return is_simulated(self.target)

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def streaming(self):
        return self.state == CONNECTED

    def add_listener(self, fn):
        """fn(t_seconds, values) is called from the acquisition thread."""
        self._listeners.append(fn)

    def remove_listener(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)

    def connect(self, target, key=""):
        """``key`` is the device access key, needed for wifi:// only. Kept in memory."""
        self.disconnect()
        self.key = key
        self.target, self.error = target, ""
        self.fields, self.firmware = [], ""
        self.lost_packets = self.bad_frames = self.device_restarts = 0
        self.buffer.clear()
        self._stop = threading.Event()
        self.state = CONNECTING
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True, name="imu-acquisition")
        self._thread.start()

    def disconnect(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=3.0)
            self._thread = None
        self.state = DISCONNECTED

    def rates(self):
        """(IMU samples per second, packets per second) over the last ~2 s."""
        points = list(self._rate_points)
        if len(points) < 2 or time.monotonic() - self._last_packet > 1.0:
            return 0.0, 0.0
        dt = points[-1][0] - points[0][0]
        if dt <= 0:
            return 0.0, 0.0
        return sum(p[1] for p in points[1:]) / dt, (len(points) - 1) / dt

    def latest(self):
        t, v = self.buffer.last(0.0)
        if not len(t) or not self.streaming:
            return {}
        return {name: float(v[-1, i]) for i, name in enumerate(config.ALL_FIELDS) if name in self.fields}

    # ---- thread -------------------------------------------------------
    def _run(self, stop):
        while not stop.is_set():
            transport = None
            try:
                transport = make_transport(self.target, self.key)
                transport.open()
                if stop.is_set():                          # replaced while opening: leave the new link alone
                    return
                self._session(transport, stop)
            except AuthError as exc:                       # a wrong key stays wrong: do not retry
                if stop.is_set():
                    return
                self.error = str(exc)
                LOG.warning("access refused: %s", exc)
                self.state = DISCONNECTED
                return
            except Exception as exc:                       # any transport failure means reconnect
                if not stop.is_set():
                    self.error = str(exc)
                    LOG.warning("link problem: %s", exc)
            finally:
                if transport is not None:
                    transport.close()
            if not stop.is_set():
                self.state = RECONNECTING
                stop.wait(config.RECONNECT_EVERY_S)

    def _session(self, transport, stop):
        last_seq = last_id = None
        clock = None                                       # (device seconds, output seconds)
        last_t = self.buffer.last(0.0)[0]
        out_t = float(last_t[-1]) + 1.0 if len(last_t) else 0.0
        self.generation += 1
        self._rate_points.clear()
        self._last_packet = self._last_sample = time.monotonic()
        bad_before = self.bad_frames
        while not stop.is_set():
            packets = transport.read()
            now = time.monotonic()
            self.bad_frames = bad_before + transport.bad_frames
            if transport.info and not self.firmware:
                parts = transport.info.split("|")
                self.firmware = parts[5] if len(parts) > 5 else ""
            # before the first packet, allow for a board that is still booting
            if now - self._last_packet > (config.STALE_AFTER_S if last_seq is not None else config.FIRST_PACKET_S):
                raise RuntimeError("no data from the device")
            if self.state == CONNECTED and now - self._last_sample > 1.0:
                self.state = NO_IMU
            for p in packets:
                self._last_packet = now
                if last_seq is not None:
                    delta = (p.sequence - last_seq) & 0xFFFFFFFF
                    if delta == 0:
                        continue
                    if delta > 0x7FFFFFFF:
                        # a late datagram is only slightly old; a board that restarted has a young clock
                        restarted = clock is not None and p.imu_ts_us.max() / 1e6 < clock[0] - 2.0
                        if 0x100000000 - delta <= 1000 and not restarted:
                            continue
                        self.device_restarts += 1
                        self.generation += 1
                        last_id = clock = None
                    else:
                        self.lost_packets += delta - 1
                last_seq = p.sequence
                keep = []
                for i, imu_id in enumerate(p.imu_id):
                    # the existing firmware repeats the newest IMU sample in several frames
                    if imu_id != last_id and imu_id != 0:
                        keep.append(i)
                    last_id = imu_id
                fresh_count = len(keep)
                if fresh_count:
                    ts = p.imu_ts_us[keep] / 1e6
                    if clock is None or ts[0] < clock[0] - 0.001:
                        clock = (ts[0], out_t + 0.01)
                    t = clock[1] + (ts - clock[0])
                    values = p.values[keep]
                    finite = np.isfinite(values)
                    ok = finite[:, :3].all(axis=1)
                    t, values = t[ok], values[ok]
                    if len(t):
                        self.fields = [f for i, f in enumerate(config.ALL_FIELDS) if finite[ok][-1, i]]
                        out_t = float(t[-1])
                        self.buffer.extend(t, values)
                        self._last_sample = now
                        self.state = CONNECTED
                        self.error = ""
                        for fn in list(self._listeners):
                            try:
                                fn(t, values)
                            except Exception:
                                LOG.exception("listener failed")
                        fresh_count = len(t)
                self._rate_points.append((now, fresh_count))
                while self._rate_points and now - self._rate_points[0][0] > 2.0:
                    self._rate_points.popleft()
            if self.state == CONNECTING and now - self._last_sample > 1.5 and last_seq is not None:
                self.state = NO_IMU
