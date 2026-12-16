import os
import sys
import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

from preprocessing import Preprocessor
from filtering import SignalFilter
from hr_estimation import HREstimator


def fft_peak_bpm(sig, fs, min_hz=0.75, max_hz=2.5):
    x = sig - np.mean(sig)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=2048)) ** 2
    freqs = np.fft.rfftfreq(2048, d=1.0 / fs)
    mask = (freqs >= min_hz) & (freqs <= max_hz)
    return float(freqs[mask][np.argmax(spec[mask])] * 60.0)


def main(subject_dir):
    gt = np.loadtxt(os.path.join(subject_dir, "ground_truth.txt"))
    gt_ppg, gt_hr, gt_t = gt[0], gt[1], gt[2] - gt[2, 0]

    cap = cv2.VideoCapture(os.path.join(subject_dir, "vid.avi"))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    prep = Preprocessor()
    green = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = prep.extract_green_trace(frame)
        green.append(res["green_mean"] if res["green_mean"] is not None else np.nan)
    cap.release()
    prep.close()

    n = min(len(green), len(gt_t))
    green = np.asarray(green[:n], dtype=np.float64)
    gt_ppg, gt_hr, gt_t = gt_ppg[:n], gt_hr[:n], gt_t[:n]

    # Fill any isolated NaNs for clean slicing
    valid = np.isfinite(green)
    green = np.interp(np.arange(n), np.where(valid)[0], green[valid])

    sig_filter = SignalFilter(fps=vid_fps, low_hz=0.75, high_hz=2.5)
    est = HREstimator(fps=vid_fps, min_hz=0.75, max_hz=2.5)

    print(f"Frames: {n} | Video FPS: {vid_fps:.2f} | Mean GT-time FPS: {(n-1)/gt_t[-1]:.2f}\n")
    print(f"{'t(s)':>5} | {'GT_HR':>6} | {'GT_PPG':>6} | {'DWT+BP':>6} | {'BP_Only':>7} | {'FixedFPS':>8} | {'eff_fs':>6}")
    print("-" * 64)

    win = 300  # 10s window
    errs = {"dwt": [], "bp_only": [], "fixed_fps": [], "vs_ppg_dwt": [], "vs_ppg_bp": []}

    for end in range(win, n, 75):  # every ~2.5s
        s = end - win
        t_win = gt_t[s:end]
        g_win = green[s:end]
        ppg_win = gt_ppg[s:end]
        dur = t_win[-1] - t_win[0]
        eff_fs = (win - 1) / dur

        # Uniformly resampled green & GT PPG on gt_t
        t_u = np.linspace(t_win[0], t_win[-1], win)
        g_u = np.interp(t_u, t_win, g_win)
        ppg_u = np.interp(t_u, t_win, ppg_win)

        gt_hr_mean = float(np.mean(gt_hr[s:end]))
        gt_ppg_bpm = fft_peak_bpm(sig_filter.bandpass(ppg_u, fs=eff_fs), eff_fs)

        hr_dwt = est.estimate(sig_filter.process(g_u, fs=eff_fs), fs=eff_fs)["hr_freq"]
        hr_bp = est.estimate(sig_filter.bandpass(g_u, fs=eff_fs), fs=eff_fs)["hr_freq"]
        hr_fixed = est.estimate(sig_filter.process(g_win, fs=vid_fps), fs=vid_fps)["hr_freq"]

        errs["dwt"].append(abs(hr_dwt - gt_hr_mean))
        errs["bp_only"].append(abs(hr_bp - gt_hr_mean))
        errs["fixed_fps"].append(abs(hr_fixed - gt_hr_mean))
        errs["vs_ppg_dwt"].append(abs(hr_dwt - gt_ppg_bpm))
        errs["vs_ppg_bp"].append(abs(hr_bp - gt_ppg_bpm))

        print(
            f"{t_win[-1]:5.1f} | {gt_hr_mean:6.1f} | {gt_ppg_bpm:6.1f} | "
            f"{hr_dwt:6.1f} | {hr_bp:7.1f} | {hr_fixed:8.1f} | {eff_fs:6.2f}"
        )

    print("-" * 64)
    print(f"MAE vs GT_HR  -> DWT+BP: {np.mean(errs['dwt']):.2f} | BP_Only: {np.mean(errs['bp_only']):.2f} | FixedFPS: {np.mean(errs['fixed_fps']):.2f}")
    print(f"MAE vs GT_PPG -> DWT+BP: {np.mean(errs['vs_ppg_dwt']):.2f} | BP_Only: {np.mean(errs['vs_ppg_bp']):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])