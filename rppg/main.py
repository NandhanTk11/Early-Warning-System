import time
from collections import deque

import cv2
import numpy as np

from filtering import SignalFilter
from hr_estimation import HREstimator
from preprocessing import Preprocessor
from rakf import RAKF


def draw_overlay(frame, roi_info, hr_state, est_info, eff_fs, warmup_pct):
    """Draws ROI polygons and live rPPG/arbitration telemetry onto the debug frame."""
    # Draw active skin patches (forehead / cheeks)
    for pts in roi_info["polygons"].values():
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 220, 0), thickness=1)

    if roi_info["bbox"] is not None:
        x1, y1, x2, y2 = roi_info["bbox"]
        box_color = (0, 165, 255) if roi_info["high_motion"] else (0, 220, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

    # Tracking status banner
    if roi_info["green_mean"] is not None:
        patches = ",".join(roi_info["active_patches"])
        status_text = f"Tracking ({patches})"
        status_color = (0, 165, 255) if roi_info["high_motion"] else (0, 255, 0)
        if roi_info["high_motion"]:
            status_text += " [MOTION]"
    else:
        status_text = f"No Valid Skin ROI (missed: {roi_info['missed_frames']})"
        status_color = (0, 0, 255)

    cv2.putText(frame, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Heart rate or warm-up progress
    hr_val = hr_state["hr"] if hr_state is not None else None
    if hr_val is not None:
        cv2.putText(
            frame,
            f"BPM: {hr_val:.1f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 255, 255),
            3,
        )
    else:
        cv2.putText(
            frame,
            f"Warming up... {int(warmup_pct)}%",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (200, 200, 200),
            2,
        )

    # Quality, SNR, effective FPS, and rBCG fallback trigger status
    if est_info is not None:
        snr_db = est_info["snr_db"]
        sq_k = est_info["sq_k"]
        fallback = est_info["needs_fallback"]

        metrics_text = f"SQI: {sq_k:.2f} | SNR: {snr_db:+.1f} dB | FPS: {eff_fs:.1f}"
        cv2.putText(frame, metrics_text, (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

        if fallback:
            cv2.putText(
                frame,
                "FALLBACK TRIGGER: rBCG (SNR < 0 dB)",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 140, 255),
                2,
            )
    else:
        cv2.putText(
            frame,
            f"FPS: {eff_fs:.1f}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
        )


def main():
    # --- 1. Pipeline Configuration ---
    target_fps = 30.0
    window_seconds = 10.0       # Rolling causal window length
    min_window_seconds = 5.0    # Minimum time span before first HR estimate
    min_samples = 128           # Safe floor for db4 (level 4) DWT + SOS bandpass
    max_gap_seconds = 0.5       # Gaps < 0.5 s are interpolated; >= 0.5 s trigger reset
    dsp_stride = 5              # Run DSP every 5 valid frames (~6 Hz at 30 FPS)

    preprocessor = Preprocessor()
    sig_filter = SignalFilter(fps=target_fps, low_hz=0.75, high_hz=2.5)
    estimator = HREstimator(fps=target_fps, min_hz=0.75, max_hz=2.5)
    rakf = RAKF(q_per_sec=2.5, r0=12.0, beta=6.5, alpha=0.3)

    # Time-stamped volatile RAM buffers (no frames saved to disk)
    ts_buffer = deque()
    val_buffer = deque()
    frame_times = deque(maxlen=60)

    # Runtime tracking state
    last_valid_ts = None
    last_rakf_ts = None
    frames_since_dsp = 0
    latest_hr_state = None
    latest_est = None

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, target_fps)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Could not open video capture source.")

    print("Starting upgraded PatientWatch rPPG pipeline... Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            frame_times.append(now)

            # Live camera FPS estimate for display
            if len(frame_times) >= 2 and (frame_times[-1] - frame_times[0]) > 0:
                cam_fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
            else:
                cam_fps = target_fps

            # --- 2. Facial ROI & Skin-Masked Green-Channel Extraction ---
            roi_info = preprocessor.extract_green_trace(frame)
            green_mean = roi_info["green_mean"]

            if green_mean is not None:
                # Check if we are recovering from a prolonged face loss
                if last_valid_ts is not None and (now - last_valid_ts) >= max_gap_seconds:
                    ts_buffer.clear()
                    val_buffer.clear()
                    rakf.reset()
                    last_rakf_ts = None
                    latest_hr_state = None
                    latest_est = None
                    frames_since_dsp = 0

                # Guarantee strictly monotonic timestamps
                if ts_buffer and now <= ts_buffer[-1]:
                    now = ts_buffer[-1] + 1e-6

                ts_buffer.append(now)
                val_buffer.append(green_mean)
                last_valid_ts = now
                frames_since_dsp += 1

                # Trim buffer to causal rolling time window
                while len(ts_buffer) > 2 and (now - ts_buffer[0]) > window_seconds:
                    ts_buffer.popleft()
                    val_buffer.popleft()

                # --- 3. Strided DSP + RAKF Execution ---
                duration = ts_buffer[-1] - ts_buffer[0] if len(ts_buffer) >= 2 else 0.0
                buffer_ready = len(ts_buffer) >= min_samples and duration >= min_window_seconds

                if buffer_ready and frames_since_dsp >= dsp_stride:
                    frames_since_dsp = 0

                    t_arr = np.fromiter(ts_buffer, dtype=np.float64, count=len(ts_buffer))
                    y_arr = np.fromiter(val_buffer, dtype=np.float64, count=len(val_buffer))

                    # Resample onto a uniform time grid:
                    # - Automatically interpolates short (< 0.5 s) face-loss gaps
                    # - Eliminates webcam frame-interval jitter before DWT/FFT
                    n_uniform = t_arr.size
                    t_uniform = np.linspace(t_arr[0], t_arr[-1], n_uniform)
                    y_uniform = np.interp(t_uniform, t_arr, y_arr)
                    eff_fs = (n_uniform - 1) / duration

                    filtered_signal = sig_filter.process(y_uniform, fs=eff_fs)
                    est = estimator.estimate(filtered_signal, fs=eff_fs)
                    latest_est = est

                    dt = (now - last_rakf_ts) if last_rakf_ts is not None else (dsp_stride / eff_fs)
                    last_rakf_ts = now

                    # Slightly dampen SQI weight during sharp head motion
                    sq_for_rakf = est["sq_k"] * (0.5 if roi_info["high_motion"] else 1.0)
                    latest_hr_state = rakf.update(
                        z_k=est["hr_fused"],
                        sq_k=sq_for_rakf,
                        dt=dt,
                    )
            else:
                # Never re-process stale buffers when face is missing
                if last_valid_ts is not None:
                    gap = now - last_valid_ts
                    if gap >= max_gap_seconds:
                        # Prolonged loss: flush stale state so old HR never lingers
                        ts_buffer.clear()
                        val_buffer.clear()
                        rakf.reset()
                        last_valid_ts = None
                        last_rakf_ts = None
                        latest_hr_state = None
                        latest_est = None
                        frames_since_dsp = 0
                    elif latest_hr_state is not None and last_rakf_ts is not None:
                        # Brief dropout (< 0.5 s): run predict-only covariance growth
                        dt = now - last_rakf_ts
                        if dt >= (dsp_stride / max(cam_fps, 1.0)):
                            last_rakf_ts = now
                            latest_hr_state = rakf.update(z_k=None, dt=dt)

            # Warm-up progress calculation
            cur_duration = (ts_buffer[-1] - ts_buffer[0]) if len(ts_buffer) >= 2 else 0.0
            sample_pct = min(100.0, (len(ts_buffer) / min_samples) * 100.0)
            time_pct = min(100.0, (cur_duration / min_window_seconds) * 100.0)
            warmup_pct = min(sample_pct, time_pct)

            # --- 4. Debug Overlay ---
            draw_overlay(frame, roi_info, latest_hr_state, latest_est, cam_fps, warmup_pct)
            cv2.imshow("PatientWatch - Upgraded rPPG Pipeline", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        preprocessor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()