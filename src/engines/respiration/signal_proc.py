"""Irregular samples to a uniform velocity waveform. Never extrapolate."""
import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

FS = 5
BAND = (0.1, 0.6)
SOS = butter(3, BAND, btype="bandpass", fs=FS, output="sos")


def filter_window(samples, max_gap):
    timestamps, velocity, _, _ = np.asarray(samples, dtype=float).T
    valid = np.isfinite(velocity)
    t = timestamps[valid]
    if len(t) < 2 or np.any(np.diff(t) > max_gap + 1e-8):
        return None
    count = int((t[-1] - t[0]) * FS + 1e-6) + 1
    # A series of short dropouts must not produce a mostly interpolated trace.
    if len(t) < 0.8 * count:
        return None
    grid = t[-1] - np.arange(count - 1, -1, -1) / FS
    uniform = np.interp(grid, t, velocity[valid])
    return sosfiltfilt(SOS, detrend(uniform))
