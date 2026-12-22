import numpy as np
from .signal_proc import BAND, FS


def estimate(wave, min_purity, min_rms):
    # Padding interpolates the spectral peak, not the recording duration.
    if wave is None or np.sqrt(np.mean(wave ** 2)) < min_rms:
        return None, 0.0
    freq = np.fft.rfftfreq(1024, 1 / FS)
    power = np.abs(np.fft.rfft(wave * np.hanning(len(wave)), 1024)) ** 2
    mask = (freq >= BAND[0]) & (freq <= BAND[1])
    freq, power = freq[mask], power[mask]
    peak = freq[np.argmax(power)]
    purity = float(power[np.abs(freq - peak) <= 0.05].sum() / max(power.sum(), 1e-12))
    return (float(60 * peak) if purity >= min_purity else None), purity
