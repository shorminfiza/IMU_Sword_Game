"""Recordings on disk.

Session files (current):  datasets/<dataset>/sessions/session_<who>_<stamp>.csv (+ .json)
    every row has its own label; ``cycle`` numbers each single gesture trial.
Older files:              datasets/<dataset>/<LABEL>/<LABEL>_<stamp>.csv
    one gesture per file; still listed, reviewed and trained on.

Overlapping windows of one trial are never split between train and test.
"""
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd

import config
from data_collection import preprocessing as pp

SESSION_DIR = "sessions"


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name).strip()).strip("_")


def parse_labels(labels):
    """"up, down" or a list -> ['UP', 'DOWN']. REST is added by the protocol itself."""
    if isinstance(labels, str):
        labels = labels.split(",")
    out = []
    for label in labels:
        name = safe_name(label).upper()
        if name and name != config.REST and name not in out:
            out.append(name)
    return out


def order_labels(labels):
    """The four directions first, then custom gestures, REST last."""
    found = set(labels)
    head = [g for g in config.GESTURES if g in found]
    tail = sorted(found - set(config.GESTURES) - {config.REST})
    return head + tail + ([config.REST] if config.REST in found else [])


def dataset_path(name):
    return os.path.join(config.DATASETS_DIR, safe_name(name) or "default")


def list_datasets():
    if not os.path.isdir(config.DATASETS_DIR):
        return []
    return sorted(d for d in os.listdir(config.DATASETS_DIR)
                  if not d.startswith("_") and os.path.isdir(os.path.join(config.DATASETS_DIR, d)))


def read_meta(csv_path):
    try:
        with open(os.path.splitext(csv_path)[0] + ".json", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def list_recordings(name):
    """Every recording of a dataset, oldest first."""
    root = dataset_path(name)
    if not os.path.isdir(root):
        return []
    out = []
    for folder in sorted(os.listdir(root)):
        full = os.path.join(root, folder)
        if folder.startswith("_") or not os.path.isdir(full):
            continue
        for file in sorted(os.listdir(full)):
            if not file.endswith(".csv"):
                continue
            path = os.path.join(full, file)
            meta = read_meta(path)
            labels = meta.get("labels") or [meta.get("label", folder)]
            stamp = meta.get("created", "")
            out.append({"dataset": os.path.basename(root), "file": file, "path": path, "labels": labels,
                        "samples": meta.get("samples", 0), "duration_s": meta.get("duration_s", 0.0),
                        "trials": meta.get("completed_cycles", meta.get("reps", "")), "created": stamp,
                        "participant": meta.get("participant", ""), "hand": meta.get("hand", ""),
                        "session_day": meta.get("session_day", ""), "simulated": meta.get("simulated", False),
                        "interrupted": meta.get("interrupted", False)})
    return sorted(out, key=lambda r: (r["created"], r["file"]))


def save_session(name, rows, fields, meta, path=None):
    """rows: (timestamp, values[len(ALL_FIELDS)], rep, phase, label, cycle). ``path`` overwrites a checkpoint."""
    if not rows:
        raise ValueError("no samples to save")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if path is None:
        folder = os.path.join(dataset_path(name), SESSION_DIR)
        who = safe_name(meta.get("participant", ""))
        stem = f"session_{who + '_' if who else ''}{stamp}"
        path, n = os.path.join(folder, stem + ".csv"), 1
        while os.path.exists(path):
            n += 1
            path = os.path.join(folder, f"{stem}_{n}.csv")
    else:
        stamp = read_meta(path).get("created", stamp)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    values = np.array([r[1] for r in rows])
    frame = pd.DataFrame({"timestamp": [r[0] for r in rows]})
    for f in config.ALL_FIELDS:
        if f in fields:
            frame[f] = values[:, config.ALL_FIELDS.index(f)]
    for column, i in (("rep", 2), ("phase", 3), ("label", 4), ("cycle", 5)):
        frame[column] = [r[i] for r in rows]
    frame.to_csv(path + ".tmp", index=False, float_format="%.6f")
    os.replace(path + ".tmp", path)
    meta = dict(meta, samples=len(rows), fields=list(fields),
                duration_s=round(float(rows[-1][0] - rows[0][0]), 3), created=stamp)
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return path


def delete_recording(path):
    """Moves the recording to datasets/_trash so that it can be recovered."""
    trash = os.path.join(config.DATASETS_DIR, "_trash")
    os.makedirs(trash, exist_ok=True)
    for p in (path, os.path.splitext(path)[0] + ".json"):
        if os.path.exists(p):
            shutil.move(p, os.path.join(trash, f"{int(time.time() * 1000)}_{os.path.basename(p)}"))


def load_recording(path):
    """(DataFrame with a ``cycle`` column, t, values[n, ALL_FIELDS], fields). Rejects mislabelled files."""
    frame = pd.read_csv(path)
    folder = os.path.basename(os.path.dirname(path))
    missing = {"timestamp", "phase", "rep", "label", *config.ORIENTATION_FIELDS} - set(frame.columns)
    if missing:
        raise ValueError(f"{os.path.basename(path)}: missing columns {sorted(missing)}")
    frame = frame.dropna(subset=["timestamp", "label"])
    if folder != SESSION_DIR and set(frame["label"].unique()) != {folder}:
        raise ValueError(f"{os.path.basename(path)}: labels {sorted(frame['label'].unique())} inside {folder}/")
    if "cycle" not in frame.columns:
        frame = frame.assign(cycle=frame["rep"])
    frame = frame.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    fields = [f for f in config.ALL_FIELDS if f in frame.columns and frame[f].notna().any()]
    values = np.full((len(frame), len(config.ALL_FIELDS)), np.nan)
    for f in fields:
        values[:, config.ALL_FIELDS.index(f)] = frame[f].to_numpy(float)
    return frame, frame["timestamp"].to_numpy(float), pp.fill_missing(values), fields


def neutral_for_cycle(frame, values, cycle):
    """Neutral pose of one trial: the end of its neutral phase."""
    idx = np.where((frame["cycle"] == cycle).to_numpy() & (frame["phase"] == "neutral").to_numpy())[0]
    if not len(idx):
        idx = np.where((frame["phase"] == "neutral").to_numpy())[0]
    if not len(idx):
        return None
    t = frame["timestamp"].to_numpy(float)[idx]
    return pp.mean_quat(values[idx[t >= t[-1] - 0.4], :3])


def recording_windows(path, prep: pp.PrepConfig, channels, include_rest):
    """[(window, label, cycle)] of one recording."""
    frame, t, values, fields = load_recording(path)
    missing = [c for c in channels if c not in pp.DERIVED and c not in fields]
    if missing:
        raise ValueError(f"{os.path.basename(path)} lacks {missing}")
    out = []
    n, step = prep.window_n, max(1, int(round(prep.step_s * prep.rate)))
    for cycle in sorted(frame["cycle"].unique()):
        neutral = neutral_for_cycle(frame, values, cycle)
        if neutral is None:
            continue
        for phase in ("neutral", "active", "rest"):
            idx = np.where(((frame["cycle"] == cycle) & (frame["phase"] == phase)).to_numpy())[0]
            if len(idx) < 4:
                continue
            label = frame["label"].iloc[idx[0]]
            if phase != "active":
                label = config.REST
            if label == config.REST and not include_rest:
                continue
            seg_t, seg_v = t[idx], values[idx]
            if phase == "active":
                trim = prep.reaction_trim_s if label != config.REST else 0.0
            else:
                trim = 0.3                                   # the hand may still be settling
            keep = seg_t >= seg_t[0] + trim
            seg_t, seg_v = seg_t[keep], seg_v[keep]
            for part in pp.split_on_gaps(seg_t):
                data = pp.signal_matrix(seg_t[part], seg_v[part], neutral, channels)
                _, data = pp.resample(seg_t[part], data, prep.rate)
                for start in range(0, len(data) - n + 1, step):
                    window = pp.smooth(data[start:start + n], prep.smooth)
                    if (label != config.REST
                            and pp.offset_magnitude(window, channels).max() < prep.min_motion_deg):
                        continue
                    out.append((window, label, int(cycle)))
    return out


def common_channels(paths):
    """Channels available in every one of the recordings."""
    fields = None
    for path in paths:
        have = set(read_meta(path).get("fields") or load_recording(path)[3])
        fields = have if fields is None else fields & have
    return pp.channel_names(fields or set())


def build_windows(paths, prep: pp.PrepConfig, include_rest=True, progress=None):
    """(X windows[n, window_n, channels], y labels, trials, files, channels, info).

    ``trials`` numbers each gesture trial across all files, ``files`` the recording.
    """
    if not paths:
        raise ValueError("no recordings selected")
    channels = common_channels(paths)
    windows, labels, trials, files = [], [], [], []
    trial_ids = {}
    for i, path in enumerate(paths):
        for window, label, cycle in recording_windows(path, prep, channels, include_rest):
            windows.append(window)
            labels.append(label)
            trials.append(trial_ids.setdefault((i, cycle), len(trial_ids)))
            files.append(i)
        if progress:
            progress((i + 1) / len(paths))
    if not windows:
        raise ValueError("no usable windows: were the movements larger than the motion threshold?")
    info = {"sessions": len(paths), "trials": len(trial_ids),
            "simulated": any(read_meta(p).get("simulated", False) for p in paths)}
    return np.array(windows), np.array(labels), np.array(trials), np.array(files), channels, info
