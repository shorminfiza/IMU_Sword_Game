"""One preprocessing path for training and live use.

The existing firmware supplies fused orientation. From it, relative to a neutral
pose, two families of channels are derived:

  off_x/y/z   rotation away from neutral, degrees, heading removed
  rate_x/y/z  angular rate computed from successive orientations, deg/s

off_z is left/right (about gravity) and off_y is up/down when the sensor x axis
runs along the forearm. Accelerometer and gyroscope channels are appended only
when the device really sends them.
"""
from dataclasses import asdict, dataclass

import numpy as np

import config

DERIVED = ["off_x", "off_y", "off_z", "rate_x", "rate_y", "rate_z"]
RAW_EXTRA = config.ACCEL_FIELDS + config.GYRO_FIELDS
STATS = ["mean", "std", "min", "max", "range", "first", "last", "slope", "rms"]


@dataclass
class PrepConfig:
    rate: float = config.RESAMPLE_HZ
    window_s: float = config.WINDOW_S
    step_s: float = config.STEP_S
    smooth: int = config.SMOOTH_SAMPLES
    reaction_trim_s: float = config.REACTION_TRIM_S
    min_motion_deg: float = config.MIN_MOTION_DEG

    @property
    def window_n(self):
        return max(4, int(round(self.window_s * self.rate)))

    def to_dict(self):
        return asdict(self)


# ---- quaternions (w, x, y, z), vectorised ------------------------------
def quat_from_euler(rpy_deg):
    r, p, y = np.radians(np.atleast_2d(rpy_deg)).T / 2.0
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], axis=1)


def quat_mul(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=1)


def quat_conj(q):
    return np.atleast_2d(q) * np.array([1.0, -1.0, -1.0, -1.0])


def rotvec_deg(q):
    q = np.where(q[:, :1] < 0, -q, q)                     # shortest rotation
    s = np.linalg.norm(q[:, 1:], axis=1)
    angle = 2.0 * np.arctan2(s, q[:, 0])
    scale = np.where(s > 1e-9, angle / np.maximum(s, 1e-9), 2.0)
    return np.degrees(q[:, 1:] * scale[:, None])


def mean_quat(rpy_deg):
    """Average orientation of a short still period: the neutral pose."""
    q = quat_from_euler(rpy_deg)
    q *= np.where((q @ q[0]) < 0, -1.0, 1.0)[:, None]
    m = q.mean(axis=0)
    return m / np.linalg.norm(m)


def heading_frame(neutral):
    w, x, y, z = neutral
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def derive(t, values, neutral):
    """(n, 6) derived channels for samples relative to the neutral quaternion."""
    q = quat_from_euler(values[:, :3])
    h = heading_frame(neutral)

    def in_heading_frame(world_delta):
        return quat_mul(quat_mul(np.broadcast_to(quat_conj(h), world_delta.shape), world_delta),
                        np.broadcast_to(h, world_delta.shape))

    offset = rotvec_deg(in_heading_frame(quat_mul(q, np.broadcast_to(quat_conj(neutral), q.shape))))
    rate = np.zeros_like(offset)
    if len(q) > 1:
        dt = np.maximum(np.diff(t), 1e-3)
        rate[1:] = rotvec_deg(in_heading_frame(quat_mul(q[1:], quat_conj(q[:-1])))) / dt[:, None]
        rate[0] = rate[1]
    return np.hstack([offset, rate])


def fill_missing(values):
    """Linear fill of isolated NaNs per column; all-NaN columns stay NaN (sensor absent)."""
    out = np.array(values, dtype=float)
    idx = np.arange(len(out))
    for c in range(out.shape[1]):
        good = np.isfinite(out[:, c])
        if good.any() and not good.all():
            out[:, c] = np.interp(idx, idx[good], out[good, c])
    return out


def channel_names(fields):
    return DERIVED + [f for f in RAW_EXTRA if f in fields]


def signal_matrix(t, values, neutral, channels):
    """All requested channels at the device timestamps."""
    values = fill_missing(values)
    derived = derive(t, values, neutral)
    columns = [derived[:, DERIVED.index(c)] if c in DERIVED else values[:, config.ALL_FIELDS.index(c)]
               for c in channels]
    return np.stack(columns, axis=1)


def resample(t, data, rate):
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate)
    return grid, np.stack([np.interp(grid, t, data[:, c]) for c in range(data.shape[1])], axis=1)


def smooth(window, n):
    if n <= 1:
        return window
    padded = np.pad(window, ((n - 1, 0), (0, 0)), mode="edge")   # causal
    csum = np.cumsum(np.vstack([np.zeros((1, window.shape[1])), padded]), axis=0)
    return (csum[n:] - csum[:-n]) / n


def features(window):
    first, last = window[0], window[-1]
    lo, hi = window.min(axis=0), window.max(axis=0)
    mean = window.mean(axis=0)
    ramp = np.arange(len(window)) - (len(window) - 1) / 2.0
    slope = ramp @ window / (ramp @ ramp)
    return np.concatenate([mean, window.std(axis=0), lo, hi, hi - lo, first, last, slope,
                           np.sqrt((window ** 2).mean(axis=0))])


def feature_names(channels):
    return [f"{c}_{s}" for s in STATS for c in channels]


def offset_magnitude(window, channels):
    idx = [channels.index(c) for c in ("off_x", "off_y", "off_z")]
    return np.linalg.norm(window[:, idx], axis=1)


def split_on_gaps(t, max_gap=config.MAX_GAP_S):
    """Slices of contiguous data."""
    if not len(t):
        return []
    cuts = [0] + list(np.where((np.diff(t) > max_gap) | (np.diff(t) <= 0))[0] + 1) + [len(t)]
    return [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a > 1]


def live_window(t, values, neutral, channels, prep: PrepConfig):
    """The newest model input, or None when there is not yet enough contiguous data."""
    if len(t) < 4:
        return None
    last = split_on_gaps(t)[-1:]
    if not last or last[0].stop != len(t):
        return None
    t, values = t[last[0]], values[last[0]]
    if t[-1] - t[0] < prep.window_s:
        return None
    keep = t >= t[-1] - prep.window_s - 0.1
    t, data = t[keep], signal_matrix(t[keep], values[keep], neutral, channels)
    n = prep.window_n
    grid = t[-1] - np.arange(n - 1, -1, -1) / prep.rate
    window = np.stack([np.interp(grid, t, data[:, c]) for c in range(data.shape[1])], axis=1)
    return smooth(window, prep.smooth)


def plot_series(t, values, neutral, fields):
    """Two (title, unit, n x 3 data) graph groups for live displays.

    Real accelerometer / gyroscope data when the firmware sends it, otherwise the
    orientation-derived channels, titled as such.
    """
    empty = np.empty((0, 3))
    if len(t) < 2:
        return t, [("ORIENTATION OFFSET", "deg", empty), ("ANGULAR RATE", "deg/s", empty)]
    if neutral is None:
        neutral = mean_quat(values[: max(2, len(values) // 10), :3])
    derived = derive(t, values, neutral)
    if "acc_x" in fields:
        first = ("ACCELEROMETER  X / Y / Z", "m/s²", values[:, 3:6])
    else:
        first = ("ORIENTATION OFFSET  X / Y / Z", "deg", derived[:, 0:3])
    if "gyro_x" in fields:
        second = ("GYROSCOPE  X / Y / Z", "deg/s", values[:, 6:9])
    else:
        rate = smooth(derived[:, 3:6], 9)
        second = ("ANGULAR RATE (derived from orientation)", "deg/s", rate)
    skip = 10 if len(t) > 40 else 0          # the rate filter needs a few samples to settle
    return t[skip:], [(title, unit, data[skip:]) for title, unit, data in (first, second)]
