import numpy as np


class RBCGFeatureExtractor:
    """
    Spectral feature extractor and mechanical quality gate for rBCG.

    Converts the selected 1D PCA recoil waveform from `RBCGSignalProcessor` into:
    - A fixed-length 53-bin Relative Power Density (RPD) vector over [0.75, 2.50] Hz
      (invariant to window duration and FPS jitter for k-means centroid matching).
    - Dominant FFT heart rate (used by training-free mode and sanity checks).
    - Harmonic-inclusive SNR (dB), periodicity, normalized spectral entropy,
      confidence score, and the `rbcg_valid` mechanical gate for arbitration.
    """

    def __init__(
        self,
        min_hz=0.75,
        max_hz=2.5,
        n_bins=53,
        n_padded=4096,
        snr_half_width_hz=0.12,
        max_snr_linear=100.0,
        min_window_seconds=10.0,
        min_periodicity=0.25,
        min_snr_db=-3.0,
        min_motion_rms_px=1e-4,
        max_motion_rms_px=6.0,
        max_peak_motion_px=15.0,
    ):
        self.min_hz = float(min_hz)
        self.max_hz = float(max_hz)
        self.n_bins = int(n_bins)
        self.n_padded = int(n_padded)
        self.snr_half_width_hz = float(snr_half_width_hz)
        self.max_snr_linear = float(max_snr_linear)

        # Mechanical validity gate thresholds
        self.min_window_seconds = float(min_window_seconds)
        self.min_periodicity = float(min_periodicity)
        self.min_snr_db = float(min_snr_db)
        self.min_motion_rms_px = float(min_motion_rms_px)
        self.max_motion_rms_px = float(max_motion_rms_px)
        self.max_peak_motion_px = float(max_peak_motion_px)

        # Fixed canonical frequency bins over [0.75, 2.50] Hz (~0.033 Hz / ~2 BPM per bin)
        self.bin_edges = np.linspace(self.min_hz, self.max_hz, self.n_bins + 1)
        self.bin_centers = 0.5 * (self.bin_edges[:-1] + self.bin_edges[1:])
        self.bin_width_hz = float(self.bin_edges[1] - self.bin_edges[0])

        self._hann_len = 0
        self._hann_window = None

    def _get_hann_window(self, n):
        if n != self._hann_len:
            self._hann_window = np.hanning(n)
            self._hann_len = n
        return self._hann_window

    def _empty_result(self, reason="no_signal"):
        return {
            "rpd": None,
            "bin_centers_hz": self.bin_centers,
            "fft_hr_bpm": None,
            "dominant_hz": None,
            "periodicity": 0.0,
            "snr_db": -20.0,
            "spectral_entropy": 1.0,
            "confidence": 0.0,
            "rbcg_valid": False,
            "invalid_reason": str(reason),
        }

    def extract_from_signal(
        self,
        signal,
        fs,
        window_duration=None,
        motion_rms=None,
        peak_motion_px=None,
    ):
        """
        Extracts the 53-bin RPD vector and mechanical quality metrics from a 1D rBCG signal.

        Parameters
        ----------
        signal : array-like (T,)
            Selected 1D PCA waveform from `RBCGSignalProcessor`.
        fs : float
            Effective sampling rate in Hz.
        window_duration : float or None
            Elapsed duration of the signal window in seconds.
        motion_rms : float or None
            Median per-frame cardiac-band pixel RMS displacement.
        peak_motion_px : float or None
            95th-percentile per-frame pixel displacement.

        Returns
        -------
        dict
            Keys: `rpd`, `bin_centers_hz`, `fft_hr_bpm`, `dominant_hz`, `periodicity`,
            `snr_db`, `spectral_entropy`, `confidence`, `rbcg_valid`, `invalid_reason`.
        """
        if signal is None or fs is None:
            return self._empty_result("missing_input")

        x = np.asarray(signal, dtype=np.float64)
        eff_fs = float(fs)
        n = x.size

        if x.ndim != 1 or n < 16 or not np.all(np.isfinite(x)):
            return self._empty_result("invalid_signal")

        if not np.isfinite(eff_fs) or eff_fs <= 2.0 * self.max_hz:
            return self._empty_result("invalid_fs")

        duration = (n - 1) / eff_fs if window_duration is None else float(window_duration)

        x_centered = x - np.mean(x)
        if float(np.std(x_centered)) <= 1e-12:
            return self._empty_result("flat_signal")

        # --- 1. High-Resolution Hann-Windowed Real FFT ---
        # Guarantee at least ~2 FFT bins inside every RPD bin regardless of camera FPS
        min_fft_for_bins = int(np.ceil((2.0 * eff_fs) / self.bin_width_hz))
        min_n = max(self.n_padded, n, min_fft_for_bins)
        n_fft = 1 << (min_n - 1).bit_length()

        windowed = x_centered * self._get_hann_window(n)
        spectrum = np.fft.rfft(windowed, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_fs)

        valid_mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        if not np.any(valid_mask):
            return self._empty_result("empty_band")

        valid_freqs = freqs[valid_mask]
        power = np.abs(spectrum[valid_mask]) ** 2
        total_power = float(np.sum(power))
        if total_power <= 1e-12:
            return self._empty_result("zero_band_power")

        # --- 2. Dominant Frequency, Periodicity & Harmonic-Inclusive SNR ---
        peak_idx = int(np.argmax(power))
        dominant_hz = float(valid_freqs[peak_idx])
        fft_hr_bpm = dominant_hz * 60.0

        sig_mask = np.abs(valid_freqs - dominant_hz) <= self.snr_half_width_hz
        harmonic_hz = 2.0 * dominant_hz
        if harmonic_hz <= self.max_hz:
            sig_mask |= np.abs(valid_freqs - harmonic_hz) <= self.snr_half_width_hz

        signal_power = float(np.sum(power[sig_mask]))
        noise_power = max(0.0, total_power - signal_power)

        periodicity = signal_power / total_power
        if noise_power <= 1e-12:
            snr_linear = self.max_snr_linear
        else:
            snr_linear = min(signal_power / noise_power, self.max_snr_linear)
        snr_db = float(10.0 * np.log10(max(snr_linear, 1e-12)))

        # --- 3. Fixed 53-Bin Relative Power Density (RPD) Vector ---
        # Integrate PSD power into the 53 canonical sub-bands covering [0.75, 2.50] Hz
        binned_power, _ = np.histogram(valid_freqs, bins=self.bin_edges, weights=power)
        binned_sum = float(np.sum(binned_power))
        if binned_sum <= 1e-12:
            return self._empty_result("zero_rpd_power")

        rpd = (binned_power / binned_sum).astype(np.float64)

        # Normalized spectral entropy in [0, 1] (lower = sharper cardiac peak)
        nz = rpd[rpd > 0.0]
        spectral_entropy = float(-np.sum(nz * np.log(nz)) / np.log(self.n_bins))

        # --- 4. Mechanical Quality Gate (`rbcg_valid`) ---
        invalid_reason = None
        if duration < self.min_window_seconds:
            invalid_reason = "short_window"
        elif motion_rms is not None and motion_rms < self.min_motion_rms_px:
            invalid_reason = "frozen_video"
        elif motion_rms is not None and motion_rms > self.max_motion_rms_px:
            invalid_reason = "excessive_motion"
        elif peak_motion_px is not None and peak_motion_px > self.max_peak_motion_px:
            invalid_reason = "motion_spike"
        elif periodicity < self.min_periodicity:
            invalid_reason = "low_periodicity"
        elif snr_db < self.min_snr_db:
            invalid_reason = "low_snr"

        rbcg_valid = invalid_reason is None

        # Composite confidence in [0, 1] for telemetry / downstream weighting
        norm_snr = float(np.clip((snr_db + 5.0) / 15.0, 0.0, 1.0))
        sharpness = float(np.clip(1.0 - spectral_entropy, 0.0, 1.0))
        if motion_rms is not None and self.max_motion_rms_px > 0.0:
            motion_score = float(np.clip(1.0 - (motion_rms / self.max_motion_rms_px), 0.0, 1.0))
        else:
            motion_score = 1.0

        confidence = float(
            np.clip(
                (0.40 * periodicity + 0.35 * norm_snr + 0.25 * sharpness) * motion_score,
                0.0,
                1.0,
            )
        )
        if not rbcg_valid:
            confidence *= 0.25

        return {
            "rpd": rpd,
            "bin_centers_hz": self.bin_centers,
            "fft_hr_bpm": float(fft_hr_bpm),
            "dominant_hz": dominant_hz,
            "periodicity": float(periodicity),
            "snr_db": snr_db,
            "spectral_entropy": spectral_entropy,
            "confidence": confidence,
            "rbcg_valid": bool(rbcg_valid),
            "invalid_reason": invalid_reason,
        }

    def extract(self, proc_result):
        """Convenience wrapper that consumes the dict returned by `RBCGSignalProcessor.process()`."""
        if not proc_result or proc_result.get("signal") is None:
            return self._empty_result("no_pca_signal")

        return self.extract_from_signal(
            signal=proc_result["signal"],
            fs=proc_result["eff_fs"],
            window_duration=proc_result.get("window_duration"),
            motion_rms=proc_result.get("motion_rms"),
            peak_motion_px=proc_result.get("peak_motion_px"),
        )