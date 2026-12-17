"""Cued recording of a whole session, following the BioWave task protocol.

One session runs every gesture, ``reps`` times, in list order:

    PREPARE (hold neutral) -> PERFORM (move and hold) -> RETURN -> REST

and writes ONE file in which every row carries its own label. RETURN is the stroke
back to neutral (it looks like the opposite gesture) and is never trained on.

A session can be paused; resuming restarts the interrupted cycle from PREPARE and
marks its partial rows "aborted". Losing the link pauses the session by itself.
"""
import os
import threading
import time

import config
from data_collection import dataset_manager as dm

IDLE, COUNTDOWN, RECORDING, PAUSED = "IDLE", "COUNTDOWN", "RECORDING", "PAUSED"


def build_steps(labels, reps, prepare_s, perform_s, return_s, rest_s):
    """Flat list of timed steps; ``cycle`` numbers each single gesture trial."""
    steps, cycle = [], 0
    for rep in range(1, reps + 1):
        for label in labels:
            cycle += 1
            for phase, seconds in (("neutral", prepare_s), ("active", perform_s),
                                   ("return", return_s), ("rest", rest_s)):
                if seconds > 0:
                    steps.append({"cycle": cycle, "rep": rep, "label": label, "phase": phase,
                                  "seconds": float(seconds)})
    start = 0.0
    for step in steps:
        step["start"] = start
        start += step["seconds"]
    return steps


class Collector:
    def __init__(self, stream):
        self.stream = stream
        self.state = IDLE
        self.message = ""
        self.last_saved = ""
        self.steps = []
        self.cycles_total = 0
        self._rows = []
        self._lock = threading.RLock()
        stream.add_listener(self._on_samples)

    # ---- control ------------------------------------------------------
    def start(self, dataset, labels, reps=config.DEFAULT_REPS, prepare_s=config.PREPARE_S,
              perform_s=config.PERFORM_S, return_s=config.RETURN_S, rest_s=config.REST_S,
              record_rest=True, countdown=config.COUNTDOWN_S, meta=None):
        if self.state != IDLE:
            raise RuntimeError("a recording is already running")
        if not self.stream.streaming:
            raise RuntimeError("connect the sensor first: no IMU data is arriving")
        labels = dm.parse_labels(labels)
        if not labels:
            raise ValueError("enter at least one gesture label")
        if prepare_s < 0.5 or perform_s < 1.0:
            raise ValueError("prepare must be at least 0.5 s and perform at least 1 s")
        self.dataset, self.labels, self.reps = dataset, labels, max(1, int(reps))
        self.record_rest, self.countdown = bool(record_rest), float(countdown)
        self.meta = dict(meta or {})
        self.meta.update(labels=labels, reps=self.reps, prepare_s=prepare_s, perform_s=perform_s,
                         return_s=return_s, rest_s=rest_s, record_rest=self.record_rest,
                         simulated=self.stream.simulated, source=self.stream.target, firmware=self.stream.firmware)
        self.steps = build_steps(labels, self.reps, prepare_s, perform_s, return_s, rest_s)
        self.total_s = self.steps[-1]["start"] + self.steps[-1]["seconds"]
        self.cycles_total = self.steps[-1]["cycle"]
        with self._lock:
            self._rows = []
            self._last_t, self._t_shift = None, 0.0
        self.path = ""
        self.pauses = 0
        self._elapsed = 0.0
        self._saved_cycles = 0
        self.message = ""
        self._t0 = time.monotonic()
        self.state = COUNTDOWN

    def pause(self, reason=""):
        if self.state not in (COUNTDOWN, RECORDING):
            return
        with self._lock:
            self._elapsed = time.monotonic() - self._start if self.state == RECORDING else 0.0
            self.state = PAUSED
        self.pauses += 1
        self.message = reason or "Paused. RESUME restarts the current gesture from PREPARE."

    def resume(self):
        if self.state != PAUSED:
            return
        if not self.stream.streaming:
            raise RuntimeError("no IMU data yet: wait for the sensor to stream again, then resume")
        step = self.step_at(self._elapsed)
        cycle = step["cycle"] if step else self.cycles_total
        restart = next(s["start"] for s in self.steps if s["cycle"] == cycle)
        with self._lock:
            self._abort_cycle(cycle)
            self._start = time.monotonic() - restart
            self.state = RECORDING
        self.message = ""

    def stop(self, discard=False):
        """End the session now. Complete gesture cycles are kept unless ``discard``."""
        if self.state == IDLE:
            return ""
        complete = self.completed_cycles()
        with self._lock:
            self.state = IDLE
            for i, row in enumerate(self._rows):
                if row[5] > complete and row[3] != "aborted":
                    self._rows[i] = (row[0], row[1], row[2], "aborted", row[4], row[5])
        if discard or not complete:
            self._remove_checkpoint()
            self.message = ("Session discarded." if discard
                            else "No gesture was completed: nothing saved.")
            return ""
        return self._save(complete, complete < self.cycles_total)

    # ---- progress -----------------------------------------------------
    def step_at(self, elapsed):
        for step in self.steps:
            if elapsed < step["start"] + step["seconds"]:
                return step
        return None

    def elapsed(self):
        if self.state == RECORDING:
            return time.monotonic() - self._start
        return self._elapsed if self.state == PAUSED else 0.0

    def completed_cycles(self):
        if self.state not in (RECORDING, PAUSED):
            return 0
        step = self.step_at(self.elapsed())
        if step is None:
            return self.cycles_total
        # the rest after a gesture is a bonus: the trial is complete once the hand is held and returned
        return step["cycle"] if step["phase"] == "rest" else step["cycle"] - 1

    def tick(self):
        """Advance the state machine (call often from the GUI). Returns a status dict."""
        now = time.monotonic()
        if self.state in (COUNTDOWN, RECORDING) and not self.stream.streaming:
            self.pause("Sensor link lost: session paused. Press RESUME when it streams again.")
        status = {"state": self.state, "samples": len(self._rows), "elapsed": 0.0, "total": 0.0, "step": None,
                  "left": 0.0, "message": self.message}
        if self.state == IDLE:
            return status
        status["total"] = self.total_s
        if self.state == COUNTDOWN:
            left = self.countdown - (now - self._t0)
            if left <= 0:
                with self._lock:
                    self._start = now
                    self.state = RECORDING
            status.update(state=self.state, left=max(0.0, left), step=self.steps[0])
            return status
        elapsed = self.elapsed()
        step = self.step_at(elapsed)
        if step is None:
            complete = self.cycles_total
            with self._lock:
                self.state = IDLE
            self._save(complete, False)
            status.update(state=IDLE, message=self.message, elapsed=self.total_s)
            return status
        status.update(elapsed=elapsed, step=step, left=step["start"] + step["seconds"] - elapsed)
        done = self.completed_cycles()
        if (self.state == RECORDING and done >= self._saved_cycles + config.CHECKPOINT_EVERY_CYCLES):
            self._save(done, True)                      # protect the data of a long session
        return status

    # ---- data ---------------------------------------------------------
    def _on_samples(self, t, values):
        with self._lock:
            if self.state != RECORDING:
                return
            step = self.step_at(time.monotonic() - self._start)
            if step is None or (step["phase"] == "rest" and not self.record_rest):
                return
            label = config.REST if step["phase"] == "rest" else step["label"]
            for ti, v in zip(t, values):
                ti = float(ti) + self._t_shift
                if self._last_t is not None and ti <= self._last_t:   # the stream clock restarted
                    self._t_shift += self._last_t + 1.0 - ti
                    ti = self._last_t + 1.0
                self._last_t = ti
                self._rows.append((ti, v.copy(), step["rep"], step["phase"], label, step["cycle"]))

    def _abort_cycle(self, cycle):
        self._rows = [(r[0], r[1], r[2], "aborted", r[4], r[5]) if r[5] == cycle else r for r in self._rows]

    def _save(self, cycles, partial):
        with self._lock:
            rows = list(self._rows)
        self._saved_cycles = cycles
        if not any(r[3] == "active" for r in rows):
            self.message = "No gesture data was captured: nothing saved."
            return ""
        meta = dict(self.meta, interrupted=partial, completed_cycles=cycles, planned_cycles=self.cycles_total,
                    pauses=self.pauses)
        try:
            self.path = dm.save_session(self.dataset, rows, self.stream.fields, meta, path=self.path or None)
        except OSError as exc:
            self.message = f"Could not save the recording: {exc}"
            return ""
        if self.state == IDLE:
            self.last_saved = self.path
            self.message = f"Saved {cycles} of {self.cycles_total} gesture trials ({len(rows)} samples)."
        return self.path

    def _remove_checkpoint(self):
        if self.path:
            dm.delete_recording(self.path)
            self.path = ""
