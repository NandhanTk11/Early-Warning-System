import numpy as np
import pywt
from scipy.signal import butter, detrend, sosfiltfilt


class SignalFilter:
    """
    Signal conditioning stage for the rPPG pipeline:
    Linear Detrending -> Optional High-Frequency DWT Guard -> Cached SOS Bandpass (0.75–2.5 Hz).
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
        use_dwt=False,
    ):
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.order = int(order)
        self.wavelet = str(wavelet)
        self.level = int(level)
        self.fs_tolerance = float(fs_tolerance)
        self.use_dwt = bool(use_dwt)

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

        if nyquist <= self.high_hz * 1.05 or self.low_hz <= 0.0:
            return False

        if self._sos is None or abs(fs - self._cached_fs) > self.fs_tolerance:
            wn = [self.low_hz / nyquist, self.high_hz / nyquist]
            self._sos = butter(N=self.order, Wn=wn, btype="bandpass", output="sos")
            self._cached_fs = fs
            self._min_filter_len = 3 * (2 * self._sos.shape[0] + 1) + 1

        return True

    def dwt_denoise(self, signal, wavelet=None, level=None):
        """
        Applies DWT VisuShrink soft thresholding ONLY to out-of-band high-frequency
        detail levels (D1/D2 above ~3.75 Hz at 30 FPS), preserving cardiac bands D3/D4.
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

        d1 = coeffs[-1]
        mad = np.median(np.abs(d1 - np.median(d1)))
        sigma = mad / 0.6745

        if sigma <= 1e-12:
            return x.copy()

        threshold = sigma * np.sqrt(2.0 * np.log(n))

        # Preserve A_L and cardiac-band details; only threshold finest 2 detail levels (D2, D1)
        protect_upto = max(1, len(coeffs) - 2)
        denoised_coeffs = list(coeffs[:protect_upto])
        for detail in coeffs[protect_upto:]:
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
        Linear Detrend -> Optional HF DWT Denoising -> Narrow SOS Bandpass (0.75–2.5 Hz).
        """
        x = np.asarray(signal, dtype=np.float64)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            return None

        if not self._ensure_filter(self._cached_fs if fs is None else fs):
            return None

        if x.size < self._min_filter_len:
            return None

        conditioned = detrend(x, type="linear")
        if self.use_dwt:
            conditioned = self.dwt_denoise(conditioned)
            if conditioned is None:
                return None

        return self.bandpass(conditioned, fs=fs, remove_trend=False)