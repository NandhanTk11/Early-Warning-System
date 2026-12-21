import os
import sys
import argparse
import csv
import time

import cv2
import numpy as np

# Suppress verbose MediaPipe / TensorFlow Lite logs before importing mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.engines.rppg.filtering import SignalFilter
from src.engines.rppg.preprocessing import Preprocessor
from src.engines.rbcg.engine import RBCGEngine
from src.engines.rbcg.estimator import RBCGEstimator

def find_ubfc_subjects(dataset_path):
    """Finds all UBFC subject folders containing `vid.avi` and ground truth."""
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


def load_ubfc_ground_truth(subject_dir, video_fps, total_frames):
    """Loads UBFC-rPPG Dataset 2 (`ground_truth.txt`) or Dataset 1 (`gtdump.xmp`)."""
    gt_txt = os.path.join(subject_dir, "ground_truth.txt")
    gt_xmp = os.path.join(subject_dir, "gtdump.xmp")
    fallback_times = np.arange(total_frames, dtype=np.float64) / video_fps

    if os.path.isfile(gt_txt):
        data = np.loadtxt(gt_txt)
        if data.ndim != 2 or data.shape[0] < 3:
            raise ValueError(f"Unexpected ground_truth.txt shape {data.shape} in {subject_dir}")
        gt_ppg = data[0, :].astype(np.float64)
        gt_hr = data[1, :].astype(np.float64)
        gt_t = data[2, :].astype(np.float64)
        gt_t = gt_t - gt_t[0]
        frame_times = (
            gt_t.copy()
            if gt_t.size == total_frames
            else np.linspace(0.0, gt_t[-1], total_frames)
        )
        return {
            "frame_times": frame_times,
            "gt_times": gt_t,
            "gt_ppg": gt_ppg,
            "gt_hr": gt_hr,
        }

    if os.path.isfile(gt_xmp):
        data = np.loadtxt(gt_xmp, delimiter=",")
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError(f"Unexpected gtdump.xmp shape {data.shape} in {subject_dir}")
        gt_t = (data[:, 0].astype(np.float64) - data[0, 0]) / 1000.0
        gt_hr = data[:, 1].astype(np.float64)
        gt_ppg = data[:, 3].astype(np.float64)
        return {
            "frame_times": fallback_times,
            "gt_times": gt_t,
            "gt_ppg": gt_ppg,
            "gt_hr": gt_hr,
        }

    raise FileNotFoundError(f"No ground_truth.txt or gtdump.xmp found in {subject_dir}")


def compute_gt_ppg_bpm(ppg_uniform, fs, gt_filter, min_hz=0.75, max_hz=2.5, n_padded=4096):
    """Computes ground-truth BPM from fingertip PPG over the exact rBCG time window."""
    filtered = gt_filter.bandpass(ppg_uniform, fs=fs)
    if filtered is None:
        return None

    x = filtered - np.mean(filtered)
    if np.std(x) <= 1e-12:
        return None

    n = x.size
    n_fft = max(n_padded, 1 << (n - 1).bit_length())
    spec = np.fft.rfft(x * np.hanning(n), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    mask = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(mask):
        return None

    valid_freqs = freqs[mask]
    power = np.abs(spec[mask]) ** 2
    if np.sum(power) <= 1e-12:
        return None

    return float(valid_freqs[int(np.argmax(power))] * 60.0)


def compute_metrics(preds, gts):
    """Returns dict of MAE, RMSE, Pearson r, bias, ±5 BPM %, ±10 BPM %, and count."""
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    mask = np.isfinite(preds) & np.isfinite(gts)
    p, g = preds[mask], gts[mask]
    n = int(p.size)
    if n == 0:
        return {
            "n": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "bias": np.nan,
            "r": np.nan,
            "within_5": np.nan,
            "within_10": np.nan,
        }

    err = p - g
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    within_5 = 100.0 * float(np.mean(abs_err <= 5.0))
    within_10 = 100.0 * float(np.mean(abs_err <= 10.0))

    if n >= 2 and np.std(p) > 1e-9 and np.std(g) > 1e-9:
        r = float(np.corrcoef(p, g)[0, 1])
    else:
        r = np.nan

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "r": r,
        "within_5": within_5,
        "within_10": within_10,
    }


def fmt(val, width=7, decimals=2, suffix=""):
    if val is None or not np.isfinite(val):
        return f"{'--':>{width}}"
    return f"{val:>{width - len(suffix)}.{decimals}f}{suffix}"


def evaluate_video_subject(subject_dir, preprocessor, args, model_path):
    """Runs `RBCGEngine` end-to-end on one UBFC subject video and aligns windows to GT_PPG."""
    subject_name = os.path.basename(os.path.normpath(subject_dir))
    video_path = os.path.join(subject_dir, "vid.avi")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(video_fps) or video_fps <= 1.0:
        video_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    gt = load_ubfc_ground_truth(subject_dir, video_fps, max(total_frames, 1))
    frame_times = gt["frame_times"]
    gt_times = gt["gt_times"]
    gt_ppg = gt["gt_ppg"]
    gt_hr = gt["gt_hr"]

    preprocessor.reset()
    engine = RBCGEngine(
        fps=video_fps,
        mode="kmeans" if model_path else "fft",
        model_path=model_path,
        window_seconds=args.window,
        min_window_seconds=args.min_window,
        estimate_interval=args.step,
        min_hz=args.min_hz,
        max_hz=args.max_hz,
        n_bins=args.n_bins,
        top_k=args.top_k,
        fallback_to_fft=True,
    )
    gt_filter = SignalFilter(fps=video_fps, low_hz=args.min_hz, high_hz=args.max_hz)

    rows = []
    rpds_cache = []
    frame_idx = 0
    proc_time_sec = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = (
                float(frame_times[frame_idx])
                if frame_idx < frame_times.size
                else frame_idx / video_fps
            )

            t0 = time.perf_counter()
            roi_info = preprocessor.extract_green_trace(frame)
            out = engine.update(frame, roi_info["bbox"], now)
            proc_time_sec += time.perf_counter() - t0

            if out["updated_this_frame"] and out["rpd"] is not None:
                t_win, _ = engine.tracker.get_window_matrix()
                if t_win is not None and t_win.size >= 4 and (t_win[-1] - t_win[0]) > 0.0:
                    t_uniform = np.linspace(t_win[0], t_win[-1], t_win.size)
                    eff_fs = (t_win.size - 1) / (t_win[-1] - t_win[0])
                    ppg_u = np.interp(t_uniform, gt_times, gt_ppg)
                    gt_bpm = compute_gt_ppg_bpm(
                        ppg_u, eff_fs, gt_filter, min_hz=args.min_hz, max_hz=args.max_hz
                    )
                    if gt_bpm is None:
                        gt_bpm = float(np.mean(np.interp(t_uniform, gt_times, gt_hr)))

                    if (args.min_hz * 60.0) <= gt_bpm <= (args.max_hz * 60.0):
                        # Separate mechanical validity (FFT) vs full validity (+ OOD centroid gate for KMeans)
                        feat_valid = (
                            bool(engine._latest_features["rbcg_valid"])
                            if engine._latest_features is not None
                            else bool(out["rbcg_valid"])
                        )
                        rows.append({
                            "subject": subject_name,
                            "timestamp": now,
                            "window_duration": float(out["buffer_duration"]),
                            "gt_bpm": float(gt_bpm),
                            "hr_kmeans": float(out["hr_kmeans"]) if out["hr_kmeans"] is not None else np.nan,
                            "hr_fft": float(out["hr_fft"]) if out["hr_fft"] is not None else np.nan,
                            "km_valid": bool(out["rbcg_valid"]) if out["hr_kmeans"] is not None else False,
                            "fft_valid": feat_valid,
                            "invalid_reason": out["invalid_reason"] or "",
                            "snr_db": float(out["snr_db"]),
                            "periodicity": float(out["periodicity"]),
                            "confidence": float(out["confidence"]),
                            "cluster_id": int(out["cluster_id"]),
                            "centroid_distance": (
                                float(out["centroid_distance"])
                                if out["centroid_distance"] is not None
                                else np.nan
                            ),
                            "motion_rms": float(out["motion_rms"]),
                        })
                        rpds_cache.append(out["rpd"])

            frame_idx += 1
    finally:
        cap.release()

    ms_per_frame = (1000.0 * proc_time_sec / frame_idx) if frame_idx > 0 else np.nan
    return subject_name, frame_idx, ms_per_frame, rows, rpds_cache


def evaluate_from_cache(cache_path, args, model_path):
    """Re-evaluates a cached `.npz` feature file with the specified k-means model in < 1 s."""
    with np.load(cache_path, allow_pickle=False) as data:
        rpds = data["rpds"]
        gt_bpms = data["gt_bpms"]
        fft_bpms = data["fft_bpms"]
        valids = data["valids"]
        periodicities = data["periodicities"]
        snrs = data["snrs"]
        motion_rms = data["motion_rms"]
        subjects = data["subjects"]

    estimator = RBCGEstimator(
        mode="kmeans" if model_path else "fft",
        model_path=model_path,
        min_hz=args.min_hz,
        max_hz=args.max_hz,
        n_bins=rpds.shape[1],
        top_k=args.top_k,
        fallback_to_fft=True,
    )

    rows = []
    for i in range(gt_bpms.size):
        fft_val = float(fft_bpms[i]) if np.isfinite(fft_bpms[i]) else None
        est = estimator.estimate_from_rpd(
            rpd=rpds[i],
            fft_hr_bpm=fft_val,
            rbcg_valid=bool(valids[i]),
            confidence=1.0 if valids[i] else 0.25,
            snr_db=float(snrs[i]),
            periodicity=float(periodicities[i]),
            invalid_reason=None if valids[i] else "cached_invalid",
        )
        rows.append({
            "subject": str(subjects[i]),
            "timestamp": float(i),
            "window_duration": np.nan,
            "gt_bpm": float(gt_bpms[i]),
            "hr_kmeans": float(est["hr_kmeans"]) if est["hr_kmeans"] is not None else np.nan,
            "hr_fft": float(est["hr_fft"]) if est["hr_fft"] is not None else np.nan,
            "km_valid": bool(est["rbcg_valid"]) if est["hr_kmeans"] is not None else False,
            "fft_valid": bool(valids[i]),
            "invalid_reason": est["invalid_reason"] or "",
            "snr_db": float(snrs[i]),
            "periodicity": float(periodicities[i]),
            "confidence": float(est["confidence"]),
            "cluster_id": int(est["cluster_id"]),
            "centroid_distance": (
                float(est["centroid_distance"])
                if est["centroid_distance"] is not None
                else np.nan
            ),
            "motion_rms": float(motion_rms[i]),
        })

    return rows


def save_csv(csv_path, rows):
    fieldnames = [
        "subject", "timestamp", "window_duration", "gt_bpm",
        "hr_kmeans", "hr_fft", "km_valid", "fft_valid", "invalid_reason",
        "snr_db", "periodicity", "confidence", "cluster_id",
        "centroid_distance", "motion_rms",
    ]
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_feature_cache(cache_path, rows, rpds_list, args):
    if not rows:
        return
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez_compressed(
        cache_path,
        rpds=np.vstack(rpds_list),
        gt_bpms=np.asarray([r["gt_bpm"] for r in rows], dtype=np.float64),
        fft_bpms=np.asarray([r["hr_fft"] for r in rows], dtype=np.float64),
        valids=np.asarray([r["fft_valid"] for r in rows], dtype=bool),
        periodicities=np.asarray([r["periodicity"] for r in rows], dtype=np.float64),
        snrs=np.asarray([r["snr_db"] for r in rows], dtype=np.float64),
        motion_rms=np.asarray([r["motion_rms"] for r in rows], dtype=np.float64),
        subjects=np.asarray([r["subject"] for r in rows], dtype=str),
        min_hz=np.float64(args.min_hz),
        max_hz=np.float64(args.max_hz),
        n_bins=np.int64(args.n_bins),
    )


def print_summary_table(title, rows, has_kmeans):
    gt = np.asarray([r["gt_bpm"] for r in rows], dtype=np.float64)
    km = np.asarray([r["hr_kmeans"] for r in rows], dtype=np.float64)
    ft = np.asarray([r["hr_fft"] for r in rows], dtype=np.float64)
    km_v = np.asarray([r["km_valid"] for r in rows], dtype=bool)
    ft_v = np.asarray([r["fft_valid"] for r in rows], dtype=bool)

    print(f"\n=== {title} ===")
    header = (
        f"{'Method':<22} | {'Win':>5} | {'MAE':>7} | {'RMSE':>7} | "
        f"{'Bias':>7} | {'r':>6} | {'<=5 BPM':>8} | {'<=10 BPM':>8}"
    )
    print(header)
    print("-" * len(header))

    configs = []
    if has_kmeans:
        configs.append(("K-Means (All)", km, gt))
        configs.append(("K-Means (Valid Only)", km[km_v], gt[km_v]))
    configs.append(("FFT (All)", ft, gt))
    configs.append(("FFT (Valid Only)", ft[ft_v], gt[ft_v]))

    for label, p, g in configs:
        m = compute_metrics(p, g)
        print(
            f"{label:<22} | {m['n']:>5d} | {fmt(m['mae'], 7)} | {fmt(m['rmse'], 7)} | "
            f"{fmt(m['bias'], 7)} | {fmt(m['r'], 6, 3)} | "
            f"{fmt(m['within_5'], 8, 1, '%')} | {fmt(m['within_10'], 8, 1, '%')}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark rBCG (K-Means vs. Training-Free FFT) on UBFC-rPPG test subjects."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=str, help="Path to UBFC-rPPG test folder (or single subject).")
    source.add_argument("--load-features", type=str, help="Path to cached `.npz` feature file.")

    parser.add_argument("--model", type=str, default="weights/rbcg_kmeans.npz",
                        help="Path to trained k-means `.npz` model (optional; skips K-Means if missing).")
    parser.add_argument("--top-k", type=int, default=1, help="Nearest centroids for K-Means prediction.")
    parser.add_argument("--window", type=float, default=30.0, help="Sliding window length (s).")
    parser.add_argument("--min-window", type=float, default=15.0, help="Minimum window length (s).")
    parser.add_argument("--step", type=float, default=1.0, help="Evaluation step interval (s).")
    parser.add_argument("--min-hz", type=float, default=0.75)
    parser.add_argument("--max-hz", type=float, default=2.5)
    parser.add_argument("--n-bins", type=int, default=53)
    parser.add_argument("--cache-features", type=str, default=None,
                        help="Optional path to save extracted test features as `.npz`.")
    parser.add_argument("--save-csv", type=str, default=None,
                        help="Optional path to save per-window results as CSV.")
    args = parser.parse_args()

    model_path = args.model if (args.model and os.path.isfile(args.model)) else None
    if model_path:
        print(f"Loaded K-Means model: {model_path} (top_k={args.top_k})")
    else:
        print(f"Note: model '{args.model}' not found — benchmarking Training-Free FFT only.")

    all_rows = []
    all_rpds = []
    per_subject_latency = {}

    if args.load_features:
        print(f"Evaluating cached features: {args.load_features}\n")
        all_rows = evaluate_from_cache(args.load_features, args, model_path)
    else:
        subject_dirs = find_ubfc_subjects(args.dataset)
        if not subject_dirs:
            raise FileNotFoundError(f"No valid UBFC subject folders found under: {args.dataset}")

        print(f"Benchmarking {len(subject_dirs)} subject(s) from: {args.dataset}\n")
        preprocessor = Preprocessor()
        try:
            for sdir in subject_dirs:
                subj, n_frames, ms_pf, rows, rpds = evaluate_video_subject(
                    sdir, preprocessor, args, model_path
                )
                per_subject_latency[subj] = ms_pf
                all_rows.extend(rows)
                all_rpds.extend(rpds)
        finally:
            preprocessor.close()

        if args.cache_features and all_rows:
            save_feature_cache(args.cache_features, all_rows, all_rpds, args)
            print(f"Cached {len(all_rows)} test windows -> {args.cache_features}\n")

    if not all_rows:
        raise RuntimeError("No valid evaluation windows produced.")

    # --- Per-Subject Breakdown Table ---
    subjects_ordered = list(dict.fromkeys(r["subject"] for r in all_rows))
    has_kmeans = model_path is not None

    header = (
        f"{'Subject':<12} | {'Win':>4} | {'Valid%':>6} | {'GT_Avg':>6} | "
        f"{'KM_All':>6} | {'KM_Val':>6} | {'FFT_All':>7} | {'FFT_Val':>7} | "
        f"{'SNR':>5} | {'ms/fr':>5}"
    )
    print(header)
    print("-" * len(header))

    km_all_subj_maes, km_val_subj_maes = [], []
    fft_all_subj_maes, fft_val_subj_maes = [], []

    for subj in subjects_ordered:
        s_rows = [r for r in all_rows if r["subject"] == subj]
        gt = np.asarray([r["gt_bpm"] for r in s_rows], dtype=np.float64)
        km = np.asarray([r["hr_kmeans"] for r in s_rows], dtype=np.float64)
        ft = np.asarray([r["hr_fft"] for r in s_rows], dtype=np.float64)
        km_v = np.asarray([r["km_valid"] for r in s_rows], dtype=bool)
        ft_v = np.asarray([r["fft_valid"] for r in s_rows], dtype=bool)
        snrs = np.asarray([r["snr_db"] for r in s_rows], dtype=np.float64)

        m_km_all = compute_metrics(km, gt)
        m_km_val = compute_metrics(km[km_v], gt[km_v])
        m_ft_all = compute_metrics(ft, gt)
        m_ft_val = compute_metrics(ft[ft_v], gt[ft_v])

        if np.isfinite(m_km_all["mae"]):
            km_all_subj_maes.append(m_km_all["mae"])
        if np.isfinite(m_km_val["mae"]):
            km_val_subj_maes.append(m_km_val["mae"])
        if np.isfinite(m_ft_all["mae"]):
            fft_all_subj_maes.append(m_ft_all["mae"])
        if np.isfinite(m_ft_val["mae"]):
            fft_val_subj_maes.append(m_ft_val["mae"])

        valid_pct = 100.0 * float(np.mean(ft_v))
        ms_pf = per_subject_latency.get(subj, np.nan)

        print(
            f"{subj:<12} | {len(s_rows):>4d} | {valid_pct:>5.1f}% | {np.mean(gt):>6.1f} | "
            f"{fmt(m_km_all['mae'], 6)} | {fmt(m_km_val['mae'], 6)} | "
            f"{fmt(m_ft_all['mae'], 7)} | {fmt(m_ft_val['mae'], 7)} | "
            f"{np.median(snrs):>5.1f} | {fmt(ms_pf, 5, 1)}"
        )

    # --- Pooled Overall Summary ---
    print_summary_table(
        f"Pooled Results ({len(all_rows)} windows across {len(subjects_ordered)} subject(s))",
        all_rows,
        has_kmeans=has_kmeans,
    )

    # --- Macro Subject-Averaged MAE ---
    print("\n=== Macro Subject-Averaged MAE ===")
    if has_kmeans:
        print(
            f"K-Means -> All: {fmt(np.mean(km_all_subj_maes) if km_all_subj_maes else np.nan, 6)} BPM | "
            f"Valid Only: {fmt(np.mean(km_val_subj_maes) if km_val_subj_maes else np.nan, 6)} BPM"
        )
    print(
        f"FFT     -> All: {fmt(np.mean(fft_all_subj_maes) if fft_all_subj_maes else np.nan, 6)} BPM | "
        f"Valid Only: {fmt(np.mean(fft_val_subj_maes) if fft_val_subj_maes else np.nan, 6)} BPM"
    )

    if per_subject_latency:
        avg_ms = float(np.nanmean(list(per_subject_latency.values())))
        print(f"Mean Processing Latency (MediaPipe + rBCG): {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS)")

    if args.save_csv:
        save_csv(args.save_csv, all_rows)
        print(f"\nSaved per-window CSV -> {args.save_csv}")


if __name__ == "__main__":
    main()