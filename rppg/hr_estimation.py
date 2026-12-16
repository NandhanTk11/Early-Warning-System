import numpy as np
from scipy.signal import find_peaks


class HREstimator:
    """
    Single-pass dual-domain Heart Rate estimator and Signal Quality analyzer.

    Computes in one pass per update:
    - Frequency-domain HR via Hann-windowed real FFT (rfft) over [min_hz, max_hz].
    - Time-domain HR via median Inter-Beat Interval (IBI) on z-scored peaks.
    - Harmonic-inclusive Signal Quality metrics (SPR, SNR in dB, normalized SNR,
      Peak Stability, composite SQ_k).
    - Quality-weighted fused HR observation (z_k) and rBCG fallback trigger flag.
    """

    def __init__(
        self,
        fps=30.0,
        min_hz=0.75,
        max_hz=2.5,
        n_padded=2048,
        peak_prominence=0.45,
        snr_half_width_hz=0.12,
        snr_norm_scale=2.5,
        snr_fallback_db=0.0,
        max_snr_linear=100.0,
    ):
        self.fps = float(fps)
        self.min_hz = float(min_hz)
        self.max_hz = float(max_hz)
        self.min_bpm = self.min_hz * 60.0
        self.max_bpm = self.max_hz * 60.0

        self.n_padded = int(n_padded)
        self.peak_prominence = float(peak_prominence)
        self.snr_half_width_hz = float(snr_half_width_hz)
        self.snr_norm_scale = float(snr_norm_scale)
        self.snr_fallback_db = float(snr_fallback_db)
        self.max_snr_linear = float(max_snr_linear)

        # Cache Hann window for constant sliding-window lengths
        self._hann_len = 0
        self._hann_window = None

    def _get_hann_window(self, n):
        if n != self._hann_len:
            self._hann_window = np.hanning(n)
            self._hann_len = n
        return self._hann_window

    def _empty_result(self):
        return {
            "hr_fused": None,
            "hr_time": None,
            "hr_freq": None,
            "sq_time": 0.2,
            "sq_freq": 0.0,
            "sq_k": 0.1,
            "spr": 0.0,
            "snr_db": -20.0,
            "needs_fallback": True,
        }

    @staticmethod
    def weighted_fusion(hr_time, hr_freq, sq_time, sq_freq):
        if hr_time is None:
            return hr_freq
        if hr_freq is None:
            return hr_time

        total_sq = sq_time + sq_freq
        if total_sq <= 1e-12:
            return 0.5 * (hr_time + hr_freq)

        return ((sq_time * hr_time) + (sq_freq * hr_freq)) / total_sq

    def estimate(self, signal, fs=None):
        """
        Estimates fused HR, signal quality components, and dB SNR in a single pass.

        Parameters
        ----------
        signal : array-like
            Bandpass-filtered 1D rPPG waveform.
        fs : float or None
            Effective sampling rate in Hz (defaults to self.fps).

        Returns
        -------
        dict
            Keys: `hr_fused`, `hr_time`, `hr_freq`, `sq_time`, `sq_freq`,
            `sq_k`, `spr`, `snr_db`, `needs_fallback`.
        """
        if signal is None:
            return self._empty_result()

        x = np.asarray(signal, dtype=np.float64)
        n = x.size
        if x.ndim != 1 or n < 4 or not np.all(np.isfinite(x)):
            return self._empty_result()

        eff_fs = self.fps if fs is None else float(fs)
        if not np.isfinite(eff_fs) or eff_fs <= 2.0 * self.max_hz:
            return self._empty_result()

        # Mean-center once for both spectral and time-domain analysis
        x_centered = x - np.mean(x)
        std = float(np.std(x_centered))
        if std <= 1e-12:
            return self._empty_result()

        # --- 1. Frequency-Domain Estimation & Spectral Quality (Single Real FFT) ---
        n_fft = max(self.n_padded, 1 << (n - 1).bit_length())
        windowed = x_centered * self._get_hann_window(n)

        spectrum = np.fft.rfft(windowed, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_fs)

        valid_mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        if not np.any(valid_mask):
            return self._empty_result()

        valid_freqs = freqs[valid_mask]
        power = np.abs(spectrum[valid_mask]) ** 2
        total_power = float(np.sum(power))
        if total_power <= 1e-12:
            return self._empty_result()

        peak_idx = int(np.argmax(power))
        peak_freq = float(valid_freqs[peak_idx])
        hr_freq = peak_freq * 60.0

        # Include fundamental peak (+/- snr_half_width_hz) AND its 2nd harmonic
        signal_mask = np.abs(valid_freqs - peak_freq) <= self.snr_half_width_hz
        harmonic_freq = 2.0 * peak_freq
        if harmonic_freq <= self.max_hz:
            signal_mask |= np.abs(valid_freqs - harmonic_freq) <= self.snr_half_width_hz

        signal_power = float(np.sum(power[signal_mask]))
        noise_power = max(0.0, total_power - signal_power)

        spr = signal_power / total_power
        if noise_power <= 1e-12:
            snr_linear = self.max_snr_linear
        else:
            snr_linear = min(signal_power / noise_power, self.max_snr_linear)

        snr_db = float(10.0 * np.log10(max(snr_linear, 1e-12)))
        norm_snr = float(min(snr_linear / self.snr_norm_scale, 1.0))
        sq_freq = 0.5 * (spr + norm_snr)

        # --- 2. Time-Domain Estimation & Peak Stability (Single Peak Pass) ---
        norm_signal = x_centered / std
        min_distance = max(1, int(eff_fs / self.max_hz))
        peaks, _ = find_peaks(
            norm_signal,
            distance=min_distance,
            prominence=self.peak_prominence,
        )

        hr_time = None
        ps = 0.2
        if peaks.size >= 2:
            intervals = np.diff(peaks) / eff_fs
            median_ibi = float(np.median(intervals))
            if median_ibi > 0.0:
                candidate_hr = 60.0 / median_ibi
                if self.min_bpm <= candidate_hr <= self.max_bpm:
                    hr_time = float(candidate_hr)

            if peaks.size >= 3:
                mean_ibi = float(np.mean(intervals))
                if mean_ibi > 0.0:
                    cv = float(np.std(intervals)) / mean_ibi
                    ps = float(np.clip(1.0 - cv, 0.2, 1.0))
            elif hr_time is not None:
                ps = 0.5

        sq_time = ps
        sq_k = float(np.clip((0.3 * spr) + (0.4 * norm_snr) + (0.3 * ps), 0.1, 1.0))

        # --- 3. Quality-Weighted Fusion & Fallback Flag ---
        hr_fused = self.weighted_fusion(hr_time, hr_freq, sq_time, sq_freq)
        needs_fallback = snr_db < self.snr_fallback_db

        return {
            "hr_fused": None if hr_fused is None else float(hr_fused),
            "hr_time": hr_time,
            "hr_freq": hr_freq,
            "sq_time": float(sq_time),
            "sq_freq": float(sq_freq),
            "sq_k": sq_k,
            "spr": float(spr),
            "snr_db": snr_db,
            "needs_fallback": bool(needs_fallback),
        }