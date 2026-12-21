import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt


class RBCGSignalProcessor:
    """
    Signal conditioning and PCA decomposition stage for remote Ballistocardiography (rBCG):
    Uniform Resampling -> Kinematic Pre-Emphasis (Velocity dy/dt) -> Linear Detrend
    -> 4th-Order SOS Bandpass (0.75–5.0 Hz) -> L2 Motion-Outlier Frame Rejection
    -> 5-Component PCA -> Fair Harmonic Periodicity Selection.

    Using vertical velocity (`signal_mode="velocity"`) suppresses slow 1/f^2 postural
    sway near 0.75–1.0 Hz without amplifying high-frequency KLT quantization noise.
    """

    def __init__(
        self,
        fps=30.0,
        low_hz=0.75,
        high_hz=2.5,
        filter_high_hz=5.0,
        filter_order=4,
        n_components=5,
        outlier_fraction=0.25,
        n_padded=2048,
        harmonic_half_width_hz=0.12,
        fs_tolerance=0.5,
        signal_mode="velocity",
    ):
        if signal_mode not in ("position", "velocity", "acceleration"):
            raise ValueError(
                f"Unsupported signal_mode '{signal_mode}'. "
                "Use 'position', 'velocity', or 'acceleration'."
            )

        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.filter_high_hz = float(max(filter_high_hz, 2.0 * high_hz))
        self.filter_order = int(filter_order)
        self.n_components = int(n_components)
        self.outlier_fraction = float(np.clip(outlier_fraction, 0.0, 0.5))
        self.n_padded = int(n_padded)
        self.harmonic_half_width_hz = float(harmonic_half_width_hz)
        self.fs_tolerance = float(fs_tolerance)
        self.signal_mode = signal_mode

        self._cached_fs = None
        self._eff_filter_high_hz = self.filter_high_hz
        self._sos = None
        self._min_filter_len = 0
        self._hann_len = 0
        self._hann_window = None

        self._ensure_filter(float(fps))

    def _ensure_filter(self, fs):
        """Builds or reuses cached 4th-order SOS bandpass coefficients."""
        if fs is None or not np.isfinite(fs):
            return self._sos is not None

        fs = float(fs)
        nyquist = 0.5 * fs
        if nyquist <= self.high_hz * 1.05 or self.low_hz <= 0.0:
            return False

        eff_high = min(self.filter_high_hz, 0.90 * nyquist)
        if eff_high <= self.high_hz:
            return False

        if self._sos is None or abs(fs - self._cached_fs) > self.fs_tolerance:
            wn = [self.low_hz / nyquist, eff_high / nyquist]
            self._sos = butter(N=self.filter_order, Wn=wn, btype="bandpass", output="sos")
            self._cached_fs = fs
            self._eff_filter_high_hz = eff_high
            self._min_filter_len = 3 * (2 * self._sos.shape[0] + 1) + 1

        return True

    def _get_hann_window(self, n):
        if n != self._hann_len:
            self._hann_window = np.hanning(n)
            self._hann_len = n
        return self._hann_window

    @staticmethod
    def _empty_result():
        return {
            "signal": None,
            "eff_fs": 0.0,
            "window_duration": 0.0,
            "periodicity": 0.0,
            "dominant_hz": None,
            "selected_idx": -1,
            "num_tracks": 0,
            "num_components": 0,
            "motion_rms": 0.0,
            "peak_motion_px": 0.0,
            "all_periodicities": [],
        }

    def _score_periodicity(self, component, fs):
        """
        Finds the dominant fundamental peak inside [low_hz, high_hz] (0.75–2.5 Hz)
        and scores (fundamental + 2nd harmonic) power divided by total power across
        [low_hz, eff_filter_high_hz] (0.75–5.0 Hz).
        """
        x = component - np.mean(component)
        if np.std(x) <= 1e-12:
            return 0.0, None

        n = x.size
        n_fft = max(self.n_padded, 1 << (n - 1).bit_length())
        windowed = x * self._get_hann_window(n)

        spectrum = np.fft.rfft(windowed, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

        band_mask = (freqs >= self.low_hz) & (freqs <= self._eff_filter_high_hz)
        if not np.any(band_mask):
            return 0.0, None

        band_freqs = freqs[band_mask]
        band_power = np.abs(spectrum[band_mask]) ** 2
        total_power = float(np.sum(band_power))
        if total_power <= 1e-12:
            return 0.0, None

        hr_mask = band_freqs <= self.high_hz
        if not np.any(hr_mask):
            return 0.0, None

        hr_freqs = band_freqs[hr_mask]
        hr_power = band_power[hr_mask]
        peak_freq = float(hr_freqs[int(np.argmax(hr_power))])

        sig_mask = np.abs(band_freqs - peak_freq) <= self.harmonic_half_width_hz
        harmonic_freq = 2.0 * peak_freq
        if harmonic_freq <= self._eff_filter_high_hz:
            sig_mask |= np.abs(band_freqs - harmonic_freq) <= self.harmonic_half_width_hz

        periodicity = float(np.sum(band_power[sig_mask]) / total_power)
        return periodicity, peak_freq

    def process(self, timestamps, y_matrix):
        """Extracts the best 1D cardiac ballistocardiogram component from KLT vertical tracks."""
        if timestamps is None or y_matrix is None:
            return self._empty_result()

        t = np.asarray(timestamps, dtype=np.float64)
        y = np.asarray(y_matrix, dtype=np.float64)
        if t.ndim != 1 or y.ndim != 2 or t.size != y.shape[0]:
            return self._empty_result()

        n_samples, n_tracks = y.shape
        if n_samples < 4 or n_tracks < 2:
            return self._empty_result()

        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            return self._empty_result()

        duration = float(t[-1] - t[0])
        if duration <= 0.0:
            return self._empty_result()

        eff_fs = (n_samples - 1) / duration
        if not self._ensure_filter(eff_fs) or n_samples < self._min_filter_len:
            return self._empty_result()

        # --- 1. Resample every track onto a uniform time grid ---
        t_uniform = np.linspace(t[0], t[-1], n_samples)
        dt = duration / (n_samples - 1)
        y_uniform = np.empty_like(y)
        for col in range(n_tracks):
            y_uniform[:, col] = np.interp(t_uniform, t, y[:, col])

        # --- 2. Kinematic pre-emphasis (suppresses 1/f^2 low-frequency head sway) ---
        if self.signal_mode == "velocity":
            y_kin = np.gradient(y_uniform, dt, axis=0)
            motion_scale = dt  # convert px/s -> px/frame for motion gate consistency
        elif self.signal_mode == "acceleration":
            y_kin = np.gradient(np.gradient(y_uniform, dt, axis=0), dt, axis=0)
            motion_scale = dt * dt
        else:
            y_kin = y_uniform
            motion_scale = 1.0

        # --- 3. Linear detrend + 4th-order SOS bandpass (0.75–5.0 Hz) ---
        y_detrended = detrend(y_kin, axis=0, type="linear")
        y_filt = sosfiltfilt(self._sos, y_detrended, axis=0)

        track_stds = np.std(y_filt, axis=0)
        valid_cols = track_stds > 1e-9
        if int(np.count_nonzero(valid_cols)) < 2:
            return self._empty_result()

        y_filt = y_filt[:, valid_cols]
        n_valid_tracks = y_filt.shape[1]

        frame_rms = np.sqrt(np.mean((y_filt * motion_scale) ** 2, axis=1))
        motion_rms = float(np.median(frame_rms))
        peak_motion_px = float(np.percentile(frame_rms, 95))

        # --- 4. L2-norm motion-outlier pruning before fitting PCA ---
        l2_norms = np.linalg.norm(y_filt, axis=1)
        keep_count = int(round(n_samples * (1.0 - self.outlier_fraction)))
        keep_count = max(keep_count, min(n_samples, max(self.n_components + 2, 30)))

        if keep_count < n_samples:
            cutoff = np.partition(l2_norms, keep_count - 1)[keep_count - 1]
            clean_mask = l2_norms <= cutoff
            if int(np.count_nonzero(clean_mask)) < self.n_components + 2:
                clean_mask = np.ones(n_samples, dtype=bool)
        else:
            clean_mask = np.ones(n_samples, dtype=bool)

        x_clean = y_filt[clean_mask]
        col_mean = np.mean(x_clean, axis=0, keepdims=True)
        x_clean_centered = x_clean - col_mean

        # --- 5. Fast SVD-based PCA (top 5 components) ---
        try:
            _, _, vt = np.linalg.svd(x_clean_centered, full_matrices=False)
        except np.linalg.LinAlgError:
            return self._empty_result()

        k = min(self.n_components, vt.shape[0], n_valid_tracks)
        if k < 1:
            return self._empty_result()

        pcs = (y_filt - col_mean) @ vt[:k].T  # shape: (T, k)

        # --- 6. Select the single most periodic PCA component ---
        periodicities = []
        best_idx = -1
        best_periodicity = -1.0
        best_freq = None

        for idx in range(k):
            p_score, dom_hz = self._score_periodicity(pcs[:, idx], eff_fs)
            periodicities.append(p_score)
            if dom_hz is not None and p_score > best_periodicity:
                best_periodicity = p_score
                best_idx = idx
                best_freq = dom_hz

        if best_idx < 0:
            return self._empty_result()

        selected_signal = pcs[:, best_idx].copy()
        selected_signal -= np.mean(selected_signal)

        return {
            "signal": selected_signal,
            "eff_fs": float(eff_fs),
            "window_duration": duration,
            "periodicity": float(best_periodicity),
            "dominant_hz": float(best_freq),
            "selected_idx": int(best_idx),
            "num_tracks": int(n_valid_tracks),
            "num_components": int(k),
            "motion_rms": motion_rms,
            "peak_motion_px": peak_motion_px,
            "all_periodicities": periodicities,
        }