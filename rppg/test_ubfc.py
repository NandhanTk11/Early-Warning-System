import os

# Suppress verbose MediaPipe / TensorFlow Lite C++ logs before importing mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

import argparse
import csv
import time
from collections import deque

import cv2
import numpy as np

from filtering import SignalFilter
from hr_estimation import HREstimator
from preprocessing import Preprocessor
from rakf import RAKF


def load_ubfc_ground_truth(subject_dir, video_fps, total_frames):
    """
    Loads UBFC-rPPG ground truth streams for either:
    - Dataset 2 (realistic): `ground_truth.txt` -> 3 rows: [PPG, HR(bpm), Time(s)]
    - Dataset 1 (simple):    `gtdump.xmp`       -> CSV cols: [Time(ms), HR(bpm), SpO2, PPG]

    Returns
    -------
    dict
        `frame_times` : per-frame video timestamps in seconds
        `gt_times`    : raw ground-truth timestamps in seconds (zero-based)
        `gt_ppg`      : raw fingertip PPG waveform
        `gt_hr`       : raw oximeter HR trace (BPM)
    """
    gt_txt = os.path.join(subject_dir, "ground_truth.txt")
    gt_xmp = os.path.join(subject_dir, "gtdump.xmp")

    fallback_frame_times = np.arange(total_frames, dtype=np.float64) / video_fps

    if os.path.isfile(gt_txt):
        data = np.loadtxt(gt_txt)
        if data.ndim != 2 or data.shape[0] < 3:
            raise ValueError(f"Unexpected ground_truth.txt shape {data.shape} in {subject_dir}")

        gt_ppg_raw = data[0, :].astype(np.float64)
        gt_hr_raw = data[1, :].astype(np.float64)
        gt_t_raw = data[2, :].astype(np.float64)
        gt_t_raw = gt_t_raw - gt_t_raw[0]

        if gt_t_raw.size == total_frames:
            frame_times = gt_t_raw.copy()
        else:
            frame_times = np.linspace(0.0, gt_t_raw[-1], total_frames)

        return {
            "frame_times": frame_times,
            "gt_times": gt_t_raw,
            "gt_ppg": gt_ppg_raw,
            "gt_hr": gt_hr_raw,
        }

    if os.path.isfile(gt_xmp):
        data = np.loadtxt(gt_xmp, delimiter=",")
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError(f"Unexpected gtdump.xmp shape {data.shape} in {subject_dir}")

        gt_t_raw = (data[:, 0].astype(np.float64) - data[0, 0]) / 1000.0  # ms -> s
        gt_hr_raw = data[:, 1].astype(np.float64)
        gt_ppg_raw = data[:, 3].astype(np.float64)

        return {
            "frame_times": fallback_frame_times,
            "gt_times": gt_t_raw,
            "gt_ppg": gt_ppg_raw,
            "gt_hr": gt_hr_raw,
        }

    raise FileNotFoundError(
        f"No ground_truth.txt or gtdump.xmp found in {subject_dir}"
    )


def compute_gt_ppg_bpm(ppg_uniform, fs, gt_filter, min_hz=0.75, max_hz=2.5, n_padded=2048):
    """Computes ground-truth HR (BPM) from the fingertip PPG waveform over the exact window."""
    filtered = gt_filter.bandpass(ppg_uniform, fs=fs)
    if filtered is None:
        return None

    x = filtered - np.mean(filtered)
    if np.std(x) <= 1e-12:
        return None

    n = x.size
    n_fft = max(n_padded, 1 << (n - 1).bit_length())
    spectrum = np.fft.rfft(x * np.hanning(n), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    valid_mask = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(valid_mask):
        return None

    valid_freqs = freqs[valid_mask]
    power = np.abs(spectrum[valid_mask]) ** 2
    if np.sum(power) <= 1e-12:
        return None

    return float(valid_freqs[int(np.argmax(power))] * 60.0)


def find_subject_dirs(dataset_path):
    """Finds all subject folders containing `vid.avi` (supports single subject or root dir)."""
    if os.path.isfile(os.path.join(dataset_path, "vid.avi")):
        return [dataset_path]

    subjects = []
    for root, dirs, files in os.walk(dataset_path):
        dirs.sort()
        if "vid.avi" in files and (
            "ground_truth.txt" in files or "gtdump.xmp" in files
        ):
            subjects.append(root)
    return subjects


def compute_metrics(preds, gts):
    """Computes MAE, RMSE, and Pearson r for paired prediction/GT arrays."""
    if len(preds) == 0:
        return {"mae": np.nan, "rmse": np.nan, "pearson_r": np.nan}

    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    err = p - g

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    if p.size >= 2 and np.std(p) > 1e-9 and np.std(g) > 1e-9:
        pearson_r = float(np.corrcoef(p, g)[0, 1])
    else:
        pearson_r = np.nan

    return {"mae": mae, "rmse": rmse, "pearson_r": pearson_r}


def evaluate_subject(
    subject_dir,
    preprocessor,
    gt_source="ppg",
    window_seconds=10.0,
    min_window_seconds=5.0,
    min_samples=128,
    max_gap_seconds=0.5,
    dsp_stride=5,
    snr_half_width_hz=0.12,
    visualize=False,
):
    """Runs the upgraded rPPG pipeline on one UBFC subject video and returns evaluation stats."""
    video_path = os.path.join(subject_dir, "vid.avi")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(video_fps) or video_fps <= 1.0:
        video_fps = 30.0

    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gt = load_ubfc_ground_truth(subject_dir, video_fps, max(meta_frames, 1))
    frame_times = gt["frame_times"]
    gt_times = gt["gt_times"]
    gt_ppg = gt["gt_ppg"]
    gt_hr = gt["gt_hr"]

    # Reset per-subject stateful modules
    preprocessor.reset()
    sig_filter = SignalFilter(fps=video_fps, low_hz=0.75, high_hz=2.5)
    gt_filter = SignalFilter(fps=video_fps, low_hz=0.75, high_hz=2.5)
    estimator = HREstimator(
        fps=video_fps,
        min_hz=0.75,
        max_hz=2.5,
        snr_half_width_hz=snr_half_width_hz,
    )
    rakf = RAKF(q_per_sec=2.5, r0=12.0, beta=6.5, alpha=0.3)

    ts_buffer = deque()
    val_buffer = deque()

    last_valid_ts = None
    last_rakf_ts = None
    frames_since_dsp = 0
    latest_hr = None
    latest_est = None
    latest_gt_bpm = None

    # Evaluation collectors
    rakf_preds, rakf_gts = [], []
    raw_preds, raw_gts = [], []
    gated_preds, gated_gts = [], []  # Segments where SNR >= 0 dB (no fallback needed)
    frame_latencies_ms = []

    total_processed = 0
    post_warmup_steps = 0
    fallback_triggers = 0
    valid_roi_frames = 0

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_wall_start = time.perf_counter()

            # Use ground-truth timestamp for offline video accuracy
            if frame_idx < frame_times.size:
                now = float(frame_times[frame_idx])
            else:
                now = frame_idx / video_fps

            roi_info = preprocessor.extract_green_trace(frame)
            green_mean = roi_info["green_mean"]

            if green_mean is not None:
                valid_roi_frames += 1

                if last_valid_ts is not None and (now - last_valid_ts) >= max_gap_seconds:
                    ts_buffer.clear()
                    val_buffer.clear()
                    rakf.reset()
                    last_rakf_ts = None
                    latest_hr = None
                    latest_est = None
                    frames_since_dsp = 0

                if ts_buffer and now <= ts_buffer[-1]:
                    now = ts_buffer[-1] + (1.0 / video_fps)

                ts_buffer.append(now)
                val_buffer.append(green_mean)
                last_valid_ts = now
                frames_since_dsp += 1

                while len(ts_buffer) > 2 and (now - ts_buffer[0]) > window_seconds:
                    ts_buffer.popleft()
                    val_buffer.popleft()

                duration = ts_buffer[-1] - ts_buffer[0] if len(ts_buffer) >= 2 else 0.0
                buffer_ready = len(ts_buffer) >= min_samples and duration >= min_window_seconds

                if buffer_ready and frames_since_dsp >= dsp_stride:
                    frames_since_dsp = 0
                    post_warmup_steps += 1

                    t_arr = np.fromiter(ts_buffer, dtype=np.float64, count=len(ts_buffer))
                    y_arr = np.fromiter(val_buffer, dtype=np.float64, count=len(val_buffer))

                    n_uniform = t_arr.size
                    t_uniform = np.linspace(t_arr[0], t_arr[-1], n_uniform)
                    y_uniform = np.interp(t_uniform, t_arr, y_arr)
                    eff_fs = (n_uniform - 1) / duration

                    filtered = sig_filter.process(y_uniform, fs=eff_fs)
                    est = estimator.estimate(filtered, fs=eff_fs)
                    latest_est = est

                    if est["needs_fallback"]:
                        fallback_triggers += 1

                    dt = (now - last_rakf_ts) if last_rakf_ts is not None else (dsp_stride / eff_fs)
                    last_rakf_ts = now

                    sq_for_rakf = est["sq_k"] * (0.5 if roi_info["high_motion"] else 1.0)
                    hr_state = rakf.update(z_k=est["hr_fused"], sq_k=sq_for_rakf, dt=dt)
                    latest_hr = hr_state["hr"]

                    # Compute window-aligned ground-truth HR over the exact same uniform time grid
                    win_gt_hr = None
                    if gt_source == "ppg":
                        ppg_uniform = np.interp(t_uniform, gt_times, gt_ppg)
                        win_gt_hr = compute_gt_ppg_bpm(
                            ppg_uniform,
                            fs=eff_fs,
                            gt_filter=gt_filter,
                            min_hz=0.75,
                            max_hz=2.5,
                        )

                    # Fallback to oximeter HR column if requested or if PPG segment is flat
                    if win_gt_hr is None:
                        win_gt_hr = float(np.mean(np.interp(t_uniform, gt_times, gt_hr)))

                    latest_gt_bpm = win_gt_hr

                    if est["hr_fused"] is not None:
                        raw_preds.append(est["hr_fused"])
                        raw_gts.append(win_gt_hr)

                    if latest_hr is not None:
                        rakf_preds.append(latest_hr)
                        rakf_gts.append(win_gt_hr)

                        if not est["needs_fallback"]:
                            gated_preds.append(latest_hr)
                            gated_gts.append(win_gt_hr)
            else:
                if last_valid_ts is not None:
                    gap = now - last_valid_ts
                    if gap >= max_gap_seconds:
                        ts_buffer.clear()
                        val_buffer.clear()
                        rakf.reset()
                        last_valid_ts = None
                        last_rakf_ts = None
                        latest_hr = None
                        latest_est = None
                        frames_since_dsp = 0
                    elif latest_hr is not None and last_rakf_ts is not None:
                        dt = now - last_rakf_ts
                        if dt >= (dsp_stride / video_fps):
                            last_rakf_ts = now
                            hr_state = rakf.update(z_k=None, dt=dt)
                            latest_hr = hr_state["hr"]

            frame_latencies_ms.append((time.perf_counter() - t_wall_start) * 1000.0)
            total_processed += 1

            if visualize:
                for pts in roi_info["polygons"].values():
                    cv2.polylines(frame, [pts], True, (0, 220, 0), 1)
                pred_str = f"{latest_hr:.1f}" if latest_hr is not None else "--"
                gt_str = f"{latest_gt_bpm:.1f}" if latest_gt_bpm is not None else "--"
                snr_str = f"{latest_est['snr_db']:+.1f} dB" if latest_est is not None else "--"
                cv2.putText(
                    frame,
                    f"Pred: {pred_str} | GT({gt_source.upper()}): {gt_str} | SNR: {snr_str}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(f"UBFC Eval - {os.path.basename(subject_dir)}", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        if visualize:
            cv2.destroyAllWindows()

    rakf_metrics = compute_metrics(rakf_preds, rakf_gts)
    raw_metrics = compute_metrics(raw_preds, raw_gts)
    gated_metrics = compute_metrics(gated_preds, gated_gts)

    fallback_rate = (
        100.0 * fallback_triggers / post_warmup_steps if post_warmup_steps > 0 else 0.0
    )
    gated_yield = (
        100.0 * len(gated_preds) / post_warmup_steps if post_warmup_steps > 0 else 0.0
    )

    return {
        "subject": os.path.basename(os.path.normpath(subject_dir)),
        "frames": total_processed,
        "roi_detect_pct": 100.0 * valid_roi_frames / max(total_processed, 1),
        "raw_mae": raw_metrics["mae"],
        "rakf_mae": rakf_metrics["mae"],
        "rakf_rmse": rakf_metrics["rmse"],
        "rakf_r": rakf_metrics["pearson_r"],
        "gated_mae": gated_metrics["mae"],
        "gated_rmse": gated_metrics["rmse"],
        "gated_yield_pct": gated_yield,
        "fallback_trigger_pct": fallback_rate,
        "avg_latency_ms": float(np.mean(frame_latencies_ms)) if frame_latencies_ms else 0.0,
        "rakf_preds": rakf_preds,
        "rakf_gts": rakf_gts,
        "gated_preds": gated_preds,
        "gated_gts": gated_gts,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark upgraded PatientWatch rPPG on UBFC-rPPG using fingertip GT_PPG."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to UBFC root folder (e.g., data/UBFC-rPPG) or a single subject folder.",
    )
    parser.add_argument(
        "--gt-source",
        type=str,
        choices=("ppg", "hr"),
        default="ppg",
        help="Ground truth source: 'ppg' (Row 0 waveform FFT, default) or 'hr' (Row 1 oximeter readout).",
    )
    parser.add_argument("--window", type=float, default=10.0, help="Rolling window in seconds.")
    parser.add_argument("--stride", type=int, default=5, help="DSP execution stride in frames.")
    parser.add_argument(
        "--snr-width",
        type=float,
        default=0.12,
        help="Half-width (Hz) around fundamental & 2nd harmonic for SNR calculation.",
    )
    parser.add_argument("--visualize", action="store_true", help="Show live OpenCV preview window.")
    parser.add_argument("--save-csv", type=str, default=None, help="Optional CSV path for per-subject results.")
    args = parser.parse_args()

    subject_dirs = find_subject_dirs(args.dataset)
    if not subject_dirs:
        raise FileNotFoundError(f"No valid UBFC subject folders found under: {args.dataset}")

    print(
        f"Found {len(subject_dirs)} UBFC subject(s). "
        f"Evaluating against GT_{args.gt_source.upper()} (SNR width: +/-{args.snr_width:.2f} Hz)...\n"
    )
    header = (
        f"{'Subject':<12} {'Frames':>6} {'ROI%':>6} {'RawMAE':>7} "
        f"{'RAKF_MAE':>8} {'RMSE':>7} {'GatedMAE':>8} {'Yield%':>7} {'FB%':>6} {'ms/fr':>6}"
    )
    print(header)
    print("-" * len(header))

    preprocessor = Preprocessor()
    results = []
    all_rakf_preds, all_rakf_gts = [], []
    all_gated_preds, all_gated_gts = [], []

    try:
        for subj_dir in subject_dirs:
            res = evaluate_subject(
                subj_dir,
                preprocessor=preprocessor,
                gt_source=args.gt_source,
                window_seconds=args.window,
                dsp_stride=args.stride,
                snr_half_width_hz=args.snr_width,
                visualize=args.visualize,
            )
            results.append(res)
            all_rakf_preds.extend(res["rakf_preds"])
            all_rakf_gts.extend(res["rakf_gts"])
            all_gated_preds.extend(res["gated_preds"])
            all_gated_gts.extend(res["gated_gts"])

            print(
                f"{res['subject']:<12} {res['frames']:>6d} {res['roi_detect_pct']:>5.1f}% "
                f"{res['raw_mae']:>7.2f} {res['rakf_mae']:>8.2f} {res['rakf_rmse']:>7.2f} "
                f"{res['gated_mae']:>8.2f} {res['gated_yield_pct']:>6.1f}% "
                f"{res['fallback_trigger_pct']:>5.1f}% {res['avg_latency_ms']:>6.2f}"
            )
    finally:
        preprocessor.close()

    overall_rakf = compute_metrics(all_rakf_preds, all_rakf_gts)
    overall_gated = compute_metrics(all_gated_preds, all_gated_gts)
    mean_latency = float(np.mean([r["avg_latency_ms"] for r in results]))
    mean_fallback = float(np.mean([r["fallback_trigger_pct"] for r in results]))

    print("-" * len(header))
    print(f"\nOverall Pooled Metrics (vs GT_{args.gt_source.upper()}):")
    print(
        f"  All Frames (RAKF)         -> MAE: {overall_rakf['mae']:.2f} BPM | "
        f"RMSE: {overall_rakf['rmse']:.2f} BPM | r: {overall_rakf['pearson_r']:.3f}"
    )
    print(
        f"  SNR >= 0 dB (Gated rPPG)  -> MAE: {overall_gated['mae']:.2f} BPM | "
        f"RMSE: {overall_gated['rmse']:.2f} BPM | r: {overall_gated['pearson_r']:.3f}"
    )
    print(f"  Avg Fallback Trigger Rate -> {mean_fallback:.1f}% (segments handed off to rBCG)")
    print(f"  Avg Per-Frame Latency     -> {mean_latency:.2f} ms/frame")

    if args.save_csv:
        csv_fields = [
            "subject", "frames", "roi_detect_pct", "raw_mae", "rakf_mae",
            "rakf_rmse", "rakf_r", "gated_mae", "gated_rmse",
            "gated_yield_pct", "fallback_trigger_pct", "avg_latency_ms",
        ]
        with open(args.save_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in csv_fields})
        print(f"\nSaved per-subject results to {args.save_csv}")


if __name__ == "__main__":
    main()
# python test_ubfc.py --dataset "Path to UBFC Dataset Subject" --visualize