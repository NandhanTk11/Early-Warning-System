import numpy as np
import pywt
from scipy.signal import butter, detrend, sosfiltfilt


class SignalFilter:
    """
    Signal conditioning stage for the rPPG pipeline:
    Linear Detrending -> DWT (db4) Soft-Thresholding -> Cached SOS Bandpass (0.75–2.5 Hz).

    Features:
    - Numerically stable Second-Order Sections (SOS) zero-phase filtering.
    - Cached SOS coefficients that rebuild only when effective FPS drifts beyond tolerance.
    - Dynamic wavelet depth clamping and short-buffer guards (no warm-up crashes).
    - Fast NumPy MAD noise estimator (avoids SciPy validation overhead at 30 Hz).
    """

    def __init__(
        self,
        fps=30.0,
        low_hz=0.75,
        high_hz=2.5,
        order=4,
        wavelet="db4",
        level=4,
        fs_tolerance=0.5,
    ):
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.order = int(order)
        self.wavelet = str(wavelet)
        self.level = int(level)
        self.fs_tolerance = float(fs_tolerance)

        self._wavelet_obj = pywt.Wavelet(self.wavelet)
        self._cached_fs = None
        self._sos = None
        self._min_filter_len = 0

        self._ensure_filter(float(fps))

    def _ensure_filter(self, fs):
        """Builds or reuses cached SOS bandpass coefficients for the active sampling rate."""
        if fs is None or not np.isfinite(fs):
            return self._sos is not None

        fs = float(fs)
        nyquist = 0.5 * fs

        # Guard against Nyquist violations if capture FPS drops severely
        if nyquist <= self.high_hz * 1.05 or self.low_hz <= 0.0:
            return False

        if self._sos is None or abs(fs - self._cached_fs) > self.fs_tolerance:
            wn = [self.low_hz / nyquist, self.high_hz / nyquist]
            self._sos = butter(N=self.order, Wn=wn, btype="bandpass", output="sos")
            self._cached_fs = fs
            # Upper bound on SciPy sosfiltfilt default padlen: 3 * (2 * n_sections + 1)
            self._min_filter_len = 3 * (2 * self._sos.shape[0] + 1) + 1

        return True

    def dwt_denoise(self, signal, wavelet=None, level=None):
        """
        Applies Discrete Wavelet Transform (DWT) with Donoho-Johnstone universal
        VisuShrink soft thresholding using fast NumPy MAD noise estimation.
        """
        x = np.asarray(signal, dtype=np.float64)
        n = x.size
        if n < 4 or not np.all(np.isfinite(x)):
            return None

        w_name = self.wavelet if wavelet is None else str(wavelet)
        w_obj = self._wavelet_obj if w_name == self.wavelet else pywt.Wavelet(w_name)
        target_level = self.level if level is None else int(level)

        max_level = pywt.dwt_max_level(n, w_obj)
        eff_level = min(target_level, max_level)
        if eff_level < 1:
            return x.copy()

        coeffs = pywt.wavedec(x, w_obj, level=eff_level)

        # Fast NumPy MAD on finest-scale detail coefficients (coeffs[-1])
        d1 = coeffs[-1]
        mad = np.median(np.abs(d1 - np.median(d1)))
        sigma = mad / 0.6745

        if sigma <= 1e-12:
            return x.copy()

        threshold = sigma * np.sqrt(2.0 * np.log(n))

        denoised_coeffs = [coeffs[0]]
        for detail in coeffs[1:]:
            denoised_coeffs.append(pywt.threshold(detail, value=threshold, mode="soft"))

        reconstructed = pywt.waverec(denoised_coeffs, w_obj)
        return reconstructed[:n]

    def bandpass(self, signal, fs=None, remove_trend=True):
        """
        Applies cached zero-phase SOS Butterworth bandpass filtering (0.75–2.5 Hz).
        Returns None if the buffer is too short or fs violates Nyquist bounds.
        """
        x = np.asarray(signal, dtype=np.float64)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            return None

        if not self._ensure_filter(self._cached_fs if fs is None else fs):
            return None

        if x.size < self._min_filter_len:
            return None

        if remove_trend:
            x = detrend(x, type="linear")
        else:
            x = x - np.mean(x)

        return sosfiltfilt(self._sos, x)

    def process(self, signal, fs=None):
        """
        Full conditioning pipeline for a causal sliding window:
        Linear Detrend -> DWT Denoising -> Narrow SOS Bandpass (0.75–2.5 Hz).
        """
        x = np.asarray(signal, dtype=np.float64)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            return None

        if not self._ensure_filter(self._cached_fs if fs is None else fs):
            return None

        if x.size < self._min_filter_len:
            return None

        # 1. Strip slow illumination/exposure ramps before wavelet decomposition
        detrended = detrend(x, type="linear")

        # 2. DWT VisuShrink denoising (preserves broadband noise floor in D1 for accurate MAD)
        denoised = self.dwt_denoise(detrended)
        if denoised is None:
            return None

        # 3. Single zero-phase SOS bandpass pass over cardiac band (45–150 BPM)
        return self.bandpass(denoised, fs=fs, remove_trend=False)