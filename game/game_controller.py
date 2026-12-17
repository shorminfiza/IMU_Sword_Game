"""Runs the game in its own process and feeds it from the live pipeline.

The game only ever sees classifier output; it has no way to read the sensor.
"""
import multiprocessing as mp
import queue
import time

import numpy as np

from data_collection import preprocessing as pp


def sensitivity_to_deadzone(sensitivity):
    """0..100 -> neutral dead zone in degrees (higher sensitivity = smaller zone)."""
    return 20.0 - 0.16 * float(sensitivity)


def deadzone_to_sensitivity(deadzone):
    return int(round((20.0 - deadzone) / 0.16))


def make_state(stream, classifier, seconds=4.0, points=200):
    t, v = stream.buffer.last(seconds)
    t, graphs = pp.plot_series(t, v, classifier.neutral, stream.fields)
    step = max(1, len(t) // points)
    result = classifier.result
    return {
        "link": stream.state, "streaming": stream.streaming, "simulated": stream.simulated,
        "sample_rate": stream.rates()[0],
        "gesture": result["gesture"], "confidence": result["confidence"], "valid": result["valid"],
        "offset": result["offset"], "predict_rate": result["rate"], "latency_ms": result["latency_ms"],
        "classifying": classifier.running, "message": classifier.error,
        "model": classifier.artifact["model_name"] if classifier.artifact else "",
        "sensitivity": deadzone_to_sensitivity(classifier.deadzone),
        "graph_t": np.asarray(t[::step] - (t[-1] if len(t) else 0), dtype=np.float32),
        "graphs": [(title, unit, np.asarray(data[::step], dtype=np.float32)) for title, unit, data in graphs],
    }


class GameController:
    def __init__(self, stream, classifier):
        self.stream, self.classifier = stream, classifier
        self._process = self._to_game = self._from_game = None
        self.status = {}
        self._notice, self._notice_until = "", 0.0

    def recenter(self):
        """Takes the current pose as neutral. Returns (worked, message), also shown in the game."""
        try:
            self.classifier.set_neutral()
            ok, message = True, "Neutral pose captured."
        except RuntimeError as exc:
            ok, message = False, f"Cannot recenter: {exc}."
        self._notice, self._notice_until = message.upper(), time.monotonic() + 1.5
        return ok, message

    @property
    def running(self):
        return self._process is not None and self._process.is_alive()

    def launch(self, speed=360, debug_keys=False):
        if self.running:
            return
        from game.imu_game import run_game
        self.status = {}
        context = mp.get_context("spawn")
        self._to_game = context.Queue(maxsize=3)
        self._from_game = context.Queue()
        self._process = context.Process(target=run_game, daemon=True,
                                        args=(self._to_game, self._from_game, speed, debug_keys))
        self._process.start()

    def set_speed(self, speed):
        self._send({"speed": speed})

    def _send(self, message):
        if not self.running:
            return
        try:
            self._to_game.put_nowait(message)
        except queue.Full:
            pass                                   # the game is behind: drop, never block

    def pump(self):
        """Call from the GUI timer: pushes the newest state, handles requests from the game."""
        if not self.running:
            return
        while True:
            try:
                event = self._from_game.get_nowait()
            except (queue.Empty, OSError):
                break
            if event.get("recenter"):
                self.recenter()
            if "sensitivity" in event:
                s = min(100, max(0, event["sensitivity"]))
                self.classifier.deadzone = sensitivity_to_deadzone(s)
            if "status" in event:
                self.status = event["status"]
        state = make_state(self.stream, self.classifier)
        state["notice"] = self._notice if time.monotonic() < self._notice_until else ""
        self._send(state)

    def stop(self):
        if self._process is None:
            return
        self._send({"quit": True})
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
        self._process = None
