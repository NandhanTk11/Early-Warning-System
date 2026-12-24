import numpy as np
from .signal_proc import BAND, FS


def estimate(wave, min_purity, min_rms, fs=FS, band=BAND, n_fft=1024, peak_half_width=0.05):
    # Padding interpolates the spectral peak, not the recording duration.
    if wave is None or len(wave) == 0:
        return None, 0.0

    wave = np.asarray(wave, dtype=float)
    if not np.all(np.isfinite(wave)):
        return None, 0.0

    rms = float(np.sqrt(np.mean(wave ** 2)))
    if not np.isfinite(rms) or rms < min_rms:
        return None, 0.0

    freq = np.fft.rfftfreq(n_fft, 1 / fs)
    power = np.abs(np.fft.rfft(wave * np.hanning(len(wave)), n_fft)) ** 2

    low_hz, high_hz = band
    peak_mask = (freq >= low_hz) & (freq <= high_hz)
    if not np.any(peak_mask):
        return None, 0.0

    band_freq = freq[peak_mask]
    band_power = power[peak_mask]
    peak = band_freq[np.argmax(band_power)]

    # Include full +-peak_half_width peak lobe even near 6-9 BrPM or 33-36 BrPM edges
    denom_mask = (freq >= max(0.0, low_hz - peak_half_width)) & (freq <= high_hz + peak_half_width)
    peak_power = power[np.abs(freq - peak) <= peak_half_width].sum()
    total_power = max(power[denom_mask].sum(), 1e-12)
    purity = float(min(1.0, peak_power / total_power))

    return (float(60 * peak) if purity >= min_purity else None), purity