"""Real-time classification thread with temporal filtering."""
import logging
import threading
import time
from collections import deque

import numpy as np

import config
from data_collection import preprocessing as pp

LOG = logging.getLogger("biowave_imu.predict")


class Decider:
    """Smoothed probabilities + confidence gate + neutral dead zone + debounce."""
    def __init__(self, classes, confidence=config.DEFAULT_CONFIDENCE, deadzone=config.DEFAULT_DEADZONE_DEG):
        self.classes = list(classes)
        self.confidence, self.deadzone = confidence, deadzone
        self.reset()

    def reset(self):
        self._proba = None
        self._candidate, self._count = config.REST, 0
        self.current = config.REST

    def update(self, proba, offset_deg):
        proba = np.asarray(proba, float)
        a = config.PROBA_SMOOTHING
        self._proba = proba if self._proba is None else a * proba + (1 - a) * self._proba
        best = int(np.argmax(self._proba))
        label, conf = self.classes[best], float(self._proba[best])
        if offset_deg < self.deadzone:
            label = config.REST
            self._proba = None                  # stop at once, no leftover momentum
            self._candidate, self._count, self.current = label, 0, label
            return label, 1.0 - min(1.0, offset_deg / max(self.deadzone, 1e-6)) * 0.5
        if conf < self.confidence:
            label = config.REST
        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1
        if self._count >= config.CONSECUTIVE_TO_SWITCH:
            self.current = label
        return self.current, conf


class LiveClassifier:
    def __init__(self, stream):
        self.stream = stream
        self.artifact = None
        self.decider = None
        self.neutral = None
        self.error = ""
        self.result = {"gesture": config.REST, "confidence": 0.0, "proba": {}, "rate": 0.0, "latency_ms": 0.0,
                       "offset": 0.0, "valid": False, "time": 0.0}
        self.confidence, self.deadzone = config.DEFAULT_CONFIDENCE, config.DEFAULT_DEADZONE_DEG
        self._thread = None
        self._stop = threading.Event()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def load(self, artifact):
        self.stop()
        self.artifact = artifact
        self.prep = pp.PrepConfig(**artifact["prep"])
        self.decider = Decider(list(artifact["model"].classes_), self.confidence, self.deadzone)
        # single-thread inference: spawning workers for one row costs more than it saves
        estimator = artifact["model"].steps[-1][1]
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1

    def set_neutral(self, seconds=0.5):
        """Takes the pose held during the last ``seconds`` as neutral."""
        t, v = self.stream.buffer.last(seconds)
        if len(t) < 5 or not self.stream.streaming:
            raise RuntimeError("no live IMU data to take a neutral pose from")
        self.neutral = pp.mean_quat(v[:, :3])
        self._generation = self.stream.generation
        if self.decider:
            self.decider.reset()

    def compatibility_problem(self):
        if self.artifact is None:
            return "load a trained model first"
        if not self.stream.streaming:
            return "connect the sensor first"
        missing = [c for c in self.artifact["channels"]
                   if c not in pp.DERIVED and c not in self.stream.fields]
        if missing:
            return f"this model needs {missing}, which the connected firmware does not send"
        return ""

    def start(self):
        problem = self.compatibility_problem()
        if problem:
            raise RuntimeError(problem)
        self.stop()
        self.set_neutral()
        self.error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True, name="imu-inference")
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        self.result = dict(self.result, gesture=config.REST, confidence=0.0, valid=False, rate=0.0)

    def classify_once(self):
        """One prediction from the newest samples, or None."""
        t, v = self.stream.buffer.last(self.prep.window_s + 0.3)
        channels = self.artifact["channels"]
        window = pp.live_window(t, v, self.neutral, channels, self.prep)
        if window is None:
            return None
        offset = float(pp.offset_magnitude(window[-max(1, len(window) // 5):], channels).mean())
        model = self.artifact["model"]
        proba = model.predict_proba(pp.features(window)[None, :])[0]
        gesture, conf = self.decider.update(proba, offset)
        return {"gesture": gesture, "confidence": conf, "offset": offset,
                "proba": {c: float(p) for c, p in zip(model.classes_, proba)}}

    def _run(self, stop):
        period, times = 1.0 / config.PREDICT_HZ, deque(maxlen=20)
        start = 0.0
        while not stop.wait(max(0.005, start + period - time.monotonic())):    # inference time counts
            start = time.monotonic()
            self.decider.confidence, self.decider.deadzone = self.confidence, self.deadzone
            try:
                fresh = self.stream.streaming and self.stream.generation == self._generation
                out = self.classify_once() if fresh else None
                if self.stream.streaming and self.stream.generation != self._generation:
                    self.error = "sensor reconnected: hold neutral and press RECENTER"
            except Exception as exc:
                LOG.exception("inference failed")
                self.error = str(exc)
                out = None
            if out is None:
                self.decider.reset()
                self.result = dict(self.result, gesture=config.REST, confidence=0.0, valid=False, proba={}, rate=0.0)
                continue
            self.error = ""
            now = time.monotonic()
            times.append(now)
            rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            self.result = dict(out, rate=rate, latency_ms=(now - start) * 1000.0, valid=True, time=now)
