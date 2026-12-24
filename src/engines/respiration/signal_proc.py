"""Irregular samples to a uniform velocity waveform. Never extrapolate."""
from functools import lru_cache

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

FS = 5
BAND = (0.1, 0.6)


@lru_cache(maxsize=16)
def _get_sos(fs, low_hz, high_hz):
    return butter(3, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos")


SOS = _get_sos(FS, BAND[0], BAND[1])


def filter_window(samples, max_gap, fs=FS, band=BAND, min_coverage=0.8, integrate=False):
    if samples is None or len(samples) < 2:
        return None

    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None

    timestamps = arr[:, 0]
    velocity = arr[:, 1]
    valid = np.isfinite(velocity)
    t = timestamps[valid]
    v = velocity[valid]
    if len(t) < 2:
        return None

    # Reject if the latest end of the window is stale beyond max_gap
    if timestamps[-1] - t[-1] > max_gap + 1e-8:
        return None

    dt = np.diff(t)
    if np.any(dt <= 0) or np.any(dt > max_gap + 1e-8):
        return None

    count = int((t[-1] - t[0]) * fs + 1e-6) + 1
    sos = _get_sos(fs, band[0], band[1])
    min_len = 3 * (2 * len(sos) + 1) + 1  # SciPy sosfiltfilt minimum safe length (22)
    if count < min_len:
        return None

    # A series of short dropouts must not produce a mostly interpolated trace.
    if len(t) < min_coverage * count:
        return None

    grid = t[-1] - np.arange(count - 1, -1, -1) / fs
    uniform = np.interp(grid, t, v)
    signal = detrend(uniform)

    if integrate:
        # Optional: convert velocity to relative chest displacement to reduce 2x harmonic lock-on
        signal = detrend(np.cumsum(signal) / fs)

    return sosfiltfilt(sos, signal)