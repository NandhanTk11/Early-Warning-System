from collections import deque

import numpy as np

from .filtering import SignalFilter
from .hr_estimation import HREstimator
from .rakf import RAKF


class RPPGEngine:
    """
    Stateful causal rPPG engine consuming shared ROI telemetry from Preprocessor.
    Supports Plane-Orthogonal-to-Skin (POS) RGB projection or single green channel.
    """

    def __init__(
        self,
        fps=30.0,
        method="pos",
        pos_window_seconds=1.6,
        window_seconds=10.0,
        min_window_seconds=5.0,
        min_samples=128,
        max_gap_seconds=0.5,
        dsp_stride=5,
        low_hz=0.75,
        high_hz=2.5,
        q_per_sec=2.5,
        r0=12.0,
        beta=6.5,
        alpha=0.3,
    ):
        self.target_fps = float(fps)
        self.method = str(method).lower()
        self.pos_window_seconds = float(pos_window_seconds)
        self.window_seconds = float(window_seconds)
        self.min_window_seconds = float(min_window_seconds)
        self.min_samples = int(min_samples)
        self.max_gap_seconds = float(max_gap_seconds)
        self.dsp_stride = int(dsp_stride)

        self.sig_filter = SignalFilter(fps=self.target_fps, low_hz=low_hz, high_hz=high_hz)
        self.estimator = HREstimator(fps=self.target_fps, min_hz=low_hz, max_hz=high_hz)
        self.rakf = RAKF(q_per_sec=q_per_sec, r0=r0, beta=beta, alpha=alpha)

        self.ts_buffer = deque()
        self.rgb_buffer = deque()
        self.reset()

    def reset(self):
        self.ts_buffer.clear()
        self.rgb_buffer.clear()
        self.last_valid_ts = None
        self.last_rakf_ts = None
        self.frames_since_dsp = 0
        self.latest_hr_state = None
        self.latest_est = None
        self.rakf.reset()

    def _extract_pos(self, rgb_uniform, fs):
        """
        Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME 2017) overlap-add projection.
        Cancels specular reflection and illumination shifts before bandpass/DWT filtering.
        """
        n = rgb_uniform.shape[0]
        win_len = int(round(self.pos_window_seconds * fs))
        win_len = max(8, min(win_len, n))

        h_out = np.zeros(n, dtype=np.float64)
        for start in range(0, n - win_len + 1):
            c = rgb_uniform[start : start + win_len]
            mean_c = np.mean(c, axis=0)
            if np.any(mean_c <= 1e-6):
                continue

            cn = c / mean_c
            s1 = cn[:, 1] - cn[:, 2]                      # G - B
            s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]     # G + B - 2R

            std_s2 = float(np.std(s2))
            alpha = (float(np.std(s1)) / std_s2) if std_s2 > 1e-8 else 0.0
            h = s1 + alpha * s2
            h_out[start : start + win_len] += h - np.mean(h)

        return h_out

    def update(self, roi_info, now, cam_fps=None):
        eff_cam_fps = float(cam_fps) if (cam_fps and cam_fps > 1.0) else self.target_fps
        green_mean = roi_info.get("green_mean") if roi_info is not None else None
        rgb_mean = roi_info.get("rgb_mean") if roi_info is not None else None
        high_motion = bool(roi_info.get("high_motion", False)) if roi_info is not None else False
        updated_this_frame = False

        has_valid_sample = green_mean is not None

        if has_valid_sample:
            if self.last_valid_ts is not None and (now - self.last_valid_ts) >= self.max_gap_seconds:
                self.reset()

            if self.ts_buffer and now <= self.ts_buffer[-1]:
                now = self.ts_buffer[-1] + 1e-6

            if rgb_mean is not None:
                sample = (float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2]))
            else:
                g_val = float(green_mean)
                sample = (g_val, g_val, g_val)

            self.ts_buffer.append(now)
            self.rgb_buffer.append(sample)
            self.last_valid_ts = now
            self.frames_since_dsp += 1

            while len(self.ts_buffer) > 2 and (now - self.ts_buffer[0]) > self.window_seconds:
                self.ts_buffer.popleft()
                self.rgb_buffer.popleft()

            duration = self.ts_buffer[-1] - self.ts_buffer[0] if len(self.ts_buffer) >= 2 else 0.0
            buffer_ready = len(self.ts_buffer) >= self.min_samples and duration >= self.min_window_seconds

            if buffer_ready and self.frames_since_dsp >= self.dsp_stride:
                self.frames_since_dsp = 0
                updated_this_frame = True

                t_arr = np.fromiter(self.ts_buffer, dtype=np.float64, count=len(self.ts_buffer))
                rgb_arr = np.asarray(self.rgb_buffer, dtype=np.float64)  # (N, 3)

                t_uniform = np.linspace(t_arr[0], t_arr[-1], t_arr.size)
                eff_fs = (t_arr.size - 1) / duration

                if self.method == "pos" and rgb_mean is not None:
                    rgb_uniform = np.column_stack([
                        np.interp(t_uniform, t_arr, rgb_arr[:, 0]),
                        np.interp(t_uniform, t_arr, rgb_arr[:, 1]),
                        np.interp(t_uniform, t_arr, rgb_arr[:, 2]),
                    ])
                    pulse_raw = self._extract_pos(rgb_uniform, eff_fs)
                else:
                    pulse_raw = np.interp(t_uniform, t_arr, rgb_arr[:, 1])

                filtered_signal = self.sig_filter.process(pulse_raw, fs=eff_fs)
                est = self.estimator.estimate(filtered_signal, fs=eff_fs)
                self.latest_est = est

                dt = (
                    (now - self.last_rakf_ts)
                    if self.last_rakf_ts is not None
                    else (self.dsp_stride / eff_fs)
                )
                self.last_rakf_ts = now

                sq_for_rakf = est["sq_k"] * (0.5 if high_motion else 1.0)
                self.latest_hr_state = self.rakf.update(
                    z_k=est["hr_fused"],
                    sq_k=sq_for_rakf,
                    dt=dt,
                )
        else:
            if self.last_valid_ts is not None:
                gap = now - self.last_valid_ts
                if gap >= self.max_gap_seconds:
                    self.reset()
                elif self.latest_hr_state is not None and self.last_rakf_ts is not None:
                    dt = now - self.last_rakf_ts
                    if dt >= (self.dsp_stride / max(eff_cam_fps, 1.0)):
                        self.last_rakf_ts = now
                        self.latest_hr_state = self.rakf.update(z_k=None, dt=dt)

        cur_duration = (self.ts_buffer[-1] - self.ts_buffer[0]) if len(self.ts_buffer) >= 2 else 0.0
        sample_pct = min(100.0, (len(self.ts_buffer) / self.min_samples) * 100.0)
        time_pct = min(100.0, (cur_duration / self.min_window_seconds) * 100.0)

        hr_val = (
            float(self.latest_hr_state["hr"])
            if (self.latest_hr_state is not None and self.latest_hr_state.get("hr") is not None)
            else None
        )
        est = self.latest_est

        return {
            "hr": hr_val,
            "hr_raw": float(est["hr_fused"]) if (est and est.get("hr_fused") is not None) else None,
            "snr_db": float(est["snr_db"]) if est is not None else -20.0,
            "sq_k": float(est["sq_k"]) if est is not None else 0.0,
            "needs_fallback": bool(est["needs_fallback"]) if est is not None else True,
            "has_roi": has_valid_sample,
            "high_motion": high_motion,
            "ready": hr_val is not None,
            "warmup_pct": min(sample_pct, time_pct),
            "buffer_duration": cur_duration,
            "updated_this_frame": updated_this_frame,
        }