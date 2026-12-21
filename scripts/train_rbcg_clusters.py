import os
import sys

# Suppress verbose MediaPipe / TensorFlow Lite logs before importing mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import time

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.engines.rbcg.estimator import RBCGEstimator
from src.engines.rbcg.features import RBCGFeatureExtractor
from src.engines.rbcg.signal_proc import RBCGSignalProcessor
from src.engines.rbcg.tracker import KLTTracker
from src.engines.rppg.filtering import SignalFilter
from src.engines.rppg.preprocessing import Preprocessor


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


def extract_subject_samples(
    subject_dir,
    preprocessor,
    window_seconds=30.0,
    min_window_seconds=15.0,
    step_seconds=1.0,
    min_hz=0.75,
    max_hz=2.5,
    n_bins=53,
):
    """Extracts paired (53-bin RPD, GT_PPG BPM, telemetry) windows from one UBFC video."""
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
    tracker = KLTTracker(
        window_seconds=window_seconds,
        min_window_seconds=min_window_seconds,
    )
    sig_proc = RBCGSignalProcessor(fps=video_fps, low_hz=min_hz, high_hz=max_hz)
    feat_ext = RBCGFeatureExtractor(
        min_hz=min_hz,
        max_hz=max_hz,
        n_bins=n_bins,
        min_window_seconds=min_window_seconds,
    )
    gt_filter = SignalFilter(fps=video_fps, low_hz=min_hz, high_hz=max_hz)

    rpds, gt_bpms, fft_bpms = [], [], []
    valids, periodicities, snrs, motion_rms_list, durations = [], [], [], [], []

    last_sample_ts = None
    frame_idx = 0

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
            roi_info = preprocessor.extract_green_trace(frame)
            status = tracker.update(frame, roi_info["bbox"], now)

            if status["ready"]:
                if last_sample_ts is None or (now - last_sample_ts) >= step_seconds:
                    last_sample_ts = now
                    t_win, y_mat = tracker.get_window_matrix()
                    if t_win is not None and y_mat is not None:
                        proc_res = sig_proc.process(t_win, y_mat)
                        feat_res = feat_ext.extract(proc_res)

                        if feat_res["rpd"] is not None:
                            t_uniform = np.linspace(t_win[0], t_win[-1], t_win.size)
                            eff_fs = (t_win.size - 1) / (t_win[-1] - t_win[0])
                            ppg_u = np.interp(t_uniform, gt_times, gt_ppg)
                            gt_bpm = compute_gt_ppg_bpm(
                                ppg_u, eff_fs, gt_filter, min_hz=min_hz, max_hz=max_hz
                            )
                            if gt_bpm is None:
                                gt_bpm = float(np.mean(np.interp(t_uniform, gt_times, gt_hr)))

                            if (min_hz * 60.0) <= gt_bpm <= (max_hz * 60.0):
                                rpds.append(feat_res["rpd"])
                                gt_bpms.append(gt_bpm)
                                fft_bpms.append(
                                    feat_res["fft_hr_bpm"]
                                    if feat_res["fft_hr_bpm"] is not None
                                    else np.nan
                                )
                                valids.append(feat_res["rbcg_valid"])
                                periodicities.append(feat_res["periodicity"])
                                snrs.append(feat_res["snr_db"])
                                motion_rms_list.append(proc_res["motion_rms"])
                                durations.append(proc_res["window_duration"])

            frame_idx += 1
    finally:
        cap.release()

    return {
        "subject": subject_name,
        "frames": frame_idx,
        "rpds": np.asarray(rpds, dtype=np.float64) if rpds else np.empty((0, n_bins)),
        "gt_bpms": np.asarray(gt_bpms, dtype=np.float64),
        "fft_bpms": np.asarray(fft_bpms, dtype=np.float64),
        "valids": np.asarray(valids, dtype=bool),
        "periodicities": np.asarray(periodicities, dtype=np.float64),
        "snrs": np.asarray(snrs, dtype=np.float64),
        "motion_rms": np.asarray(motion_rms_list, dtype=np.float64),
        "durations": np.asarray(durations, dtype=np.float64),
    }


def extract_dataset_features(args):
    """Runs feature extraction across all UBFC subjects and optionally caches to `.npz`."""
    subject_dirs = find_ubfc_subjects(args.dataset)
    if not subject_dirs:
        raise FileNotFoundError(f"No valid UBFC subject folders found under: {args.dataset}")

    print(f"Extracting rBCG RPD features from {len(subject_dirs)} subject(s)...\n")
    print(f"{'Subject':<14} {'Frames':>6} {'Windows':>8} {'Valid%':>7} {'FFT_MAE':>8} {'Time(s)':>8}")
    print("-" * 58)

    all_rpds, all_gts, all_ffts, all_valids = [], [], [], []
    all_periods, all_snrs, all_motions, all_subjects = [], [], [], []

    preprocessor = Preprocessor()
    try:
        for sdir in subject_dirs:
            t0 = time.perf_counter()
            res = extract_subject_samples(
                sdir,
                preprocessor=preprocessor,
                window_seconds=args.window,
                min_window_seconds=args.min_window,
                step_seconds=args.step,
                min_hz=args.min_hz,
                max_hz=args.max_hz,
                n_bins=args.n_bins,
            )
            elapsed = time.perf_counter() - t0
            n_win = res["gt_bpms"].size

            if n_win > 0:
                valid_pct = 100.0 * float(np.mean(res["valids"]))
                fft_mae = float(np.nanmean(np.abs(res["fft_bpms"] - res["gt_bpms"])))
                all_rpds.append(res["rpds"])
                all_gts.append(res["gt_bpms"])
                all_ffts.append(res["fft_bpms"])
                all_valids.append(res["valids"])
                all_periods.append(res["periodicities"])
                all_snrs.append(res["snrs"])
                all_motions.append(res["motion_rms"])
                all_subjects.extend([res["subject"]] * n_win)
            else:
                valid_pct = 0.0
                fft_mae = np.nan

            print(
                f"{res['subject']:<14} {res['frames']:>6d} {n_win:>8d} "
                f"{valid_pct:>6.1f}% {fft_mae:>8.2f} {elapsed:>8.1f}"
            )
    finally:
        preprocessor.close()

    if not all_rpds:
        raise RuntimeError("Zero valid rBCG windows extracted. Check video length and face visibility.")

    dataset = {
        "rpds": np.vstack(all_rpds),
        "gt_bpms": np.concatenate(all_gts),
        "fft_bpms": np.concatenate(all_ffts),
        "valids": np.concatenate(all_valids),
        "periodicities": np.concatenate(all_periods),
        "snrs": np.concatenate(all_snrs),
        "motion_rms": np.concatenate(all_motions),
        "subjects": np.asarray(all_subjects, dtype=str),
        "min_hz": np.float64(args.min_hz),
        "max_hz": np.float64(args.max_hz),
        "n_bins": np.int64(args.n_bins),
    }

    if args.cache_features:
        parent = os.path.dirname(os.path.abspath(args.cache_features))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(args.cache_features, **dataset)
        print(f"\nCached {dataset['gt_bpms'].size} windows to {args.cache_features}")

    return dataset


def load_cached_features(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def fit_kmeans_clusters(X_train, y_train, n_clusters, agg="median", seed=42):
    """Fits KMeans on RPD vectors and assigns each cluster a representative HR (BPM)."""
    k_eff = min(int(n_clusters), X_train.shape[0])
    km = KMeans(n_clusters=k_eff, n_init=10, random_state=seed)
    labels = km.fit_predict(X_train)

    centroids, cluster_hrs, cluster_stds, cluster_counts = [], [], [], []
    for cid in range(k_eff):
        mask = labels == cid
        if not np.any(mask):
            continue
        members = y_train[mask]
        hr_val = float(np.median(members)) if agg == "median" else float(np.mean(members))
        centroids.append(km.cluster_centers_[cid])
        cluster_hrs.append(hr_val)
        cluster_stds.append(float(np.std(members)))
        cluster_counts.append(int(np.count_nonzero(mask)))

    return (
        np.asarray(centroids, dtype=np.float64),
        np.asarray(cluster_hrs, dtype=np.float64),
        np.asarray(cluster_stds, dtype=np.float64),
        np.asarray(cluster_counts, dtype=np.int64),
    )


def predict_from_centroids(X, centroids, cluster_hrs, top_k=1):
    """Vectorized Euclidean nearest-centroid prediction matching `RBCGEstimator`."""
    dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)  # (N, K)
    if top_k <= 1 or centroids.shape[0] == 1:
        nearest = np.argmin(dists, axis=1)
        return cluster_hrs[nearest]

    k_use = min(top_k, centroids.shape[0])
    idx = np.argpartition(dists, k_use - 1, axis=1)[:, :k_use]
    top_d = np.take_along_axis(dists, idx, axis=1)
    top_h = cluster_hrs[idx]
    weights = 1.0 / np.maximum(top_d, 1e-6)
    return np.sum(weights * top_h, axis=1) / np.sum(weights, axis=1)


def compute_metrics(preds, gts):
    mask = np.isfinite(preds) & np.isfinite(gts)
    p, g = preds[mask], gts[mask]
    if p.size == 0:
        return np.nan, np.nan, np.nan
    err = p - g
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if p.size >= 2 and np.std(p) > 1e-9 and np.std(g) > 1e-9:
        r = float(np.corrcoef(p, g)[0, 1])
    else:
        r = np.nan
    return mae, rmse, r


def main():
    parser = argparse.ArgumentParser(
        description="Extract RPD features and train the rBCG k-means clustering model."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=str, help="Path to UBFC-rPPG root folder.")
    source.add_argument("--load-features", type=str, help="Path to cached `.npz` feature file.")

    parser.add_argument(
        "--cache-features",
        type=str,
        default="data/cache/rbcg_features_cache.npz",
        help="Where to save extracted RPD features (skipped when using --load-features).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="weights/rbcg_kmeans.npz",
        help="Output path for trained k-means `.npz` model.",
    )
    parser.add_argument("--window", type=float, default=30.0, help="Sliding window length in seconds.")
    parser.add_argument("--min-window", type=float, default=15.0, help="Minimum window length in seconds.")
    parser.add_argument("--step", type=float, default=1.0, help="Window step size in seconds.")
    parser.add_argument("--min-hz", type=float, default=0.75)
    parser.add_argument("--max-hz", type=float, default=2.5)
    parser.add_argument("--n-bins", type=int, default=53)
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[15, 25, 40, 60, 80, 100],
        help="Candidate cluster counts (K) to sweep.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="Nearest centroids used at prediction (1 = paper).",
    )
    parser.add_argument(
        "--agg",
        choices=("median", "mean"),
        default="median",
        help="How to aggregate training BPMs inside each cluster.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.20,
        help="Fraction of subjects held out for validation.",
    )
    parser.add_argument(
        "--valid-only",
        action="store_true",
        help="Train only on windows that passed the mechanical rbcg_valid gate.",
    )
    parser.add_argument(
        "--refit-all",
        action="store_true",
        help="After picking best K on validation split, refit on all subjects before saving.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.load_features:
        data = load_cached_features(args.load_features)
        print(f"Loaded {data['gt_bpms'].size} cached windows from {args.load_features}")
    else:
        data = extract_dataset_features(args)

    rpds = data["rpds"]
    gt_bpms = data["gt_bpms"]
    fft_bpms = data["fft_bpms"]
    valids = data["valids"]
    subjects = data["subjects"]

    if args.valid_only:
        keep = valids
        if int(np.count_nonzero(keep)) < 10:
            print("Warning: too few valid-only windows; falling back to all extracted windows.")
        else:
            rpds, gt_bpms, fft_bpms, valids, subjects = (
                rpds[keep], gt_bpms[keep], fft_bpms[keep], valids[keep], subjects[keep]
            )

    unique_subjects = np.unique(subjects)
    n_subjects = unique_subjects.size
    print(f"\nTotal Samples: {gt_bpms.size} windows across {n_subjects} subject(s).")
    print(f"GT_PPG HR Range: {np.min(gt_bpms):.1f} – {np.max(gt_bpms):.1f} BPM\n")

    if n_subjects < 5:
        print(
            "NOTE: Fewer than 5 subjects found. Running in smoke-test mode — "
            "for reliable generalization, train with 25–35+ UBFC subjects.\n"
        )

    # Strict subject-level train/validation split
    rng = np.random.default_rng(args.seed)
    shuffled = rng.permutation(unique_subjects)

    if n_subjects >= 2:
        n_val = max(1, int(round(n_subjects * args.val_fraction)))
        n_val = min(n_val, n_subjects - 1)
        val_subjects = set(shuffled[:n_val].tolist())
        train_subjects = set(shuffled[n_val:].tolist())
    else:
        train_subjects = set(shuffled.tolist())
        val_subjects = set()

    train_mask = np.isin(subjects, list(train_subjects))
    val_mask = np.isin(subjects, list(val_subjects))

    X_train, y_train = rpds[train_mask], gt_bpms[train_mask]
    X_val, y_val, fft_val = rpds[val_mask], gt_bpms[val_mask], fft_bpms[val_mask]

    print(f"Train subjects ({len(train_subjects)}): {sorted(train_subjects)} -> {X_train.shape[0]} windows")
    if val_subjects:
        print(f"Val subjects   ({len(val_subjects)}): {sorted(val_subjects)} -> {X_val.shape[0]} windows")
    print()

    # Sweep candidate cluster counts K
    candidate_ks = sorted(set(min(k, X_train.shape[0]) for k in args.k_values if k >= 2))
    if not candidate_ks:
        candidate_ks = [min(10, X_train.shape[0])]

    best_k = candidate_ks[0]
    best_val_mae = float("inf")
    best_model = None

    if val_subjects:
        fft_mae, fft_rmse, fft_r = compute_metrics(fft_val, y_val)
        print(
            f"Baseline (Training-Free FFT on Val) -> "
            f"MAE: {fft_mae:.2f} BPM | RMSE: {fft_rmse:.2f} BPM | r: {fft_r:.3f}\n"
        )
        print(f"{'K':>5} | {'Train MAE':>10} | {'Val MAE':>9} | {'Val RMSE':>9} | {'Val r':>7}")
        print("-" * 52)
    else:
        print(f"{'K':>5} | {'Train MAE':>10} | {'Train RMSE':>10}")
        print("-" * 34)

    for k in candidate_ks:
        centroids, cluster_hrs, cluster_stds, cluster_counts = fit_kmeans_clusters(
            X_train, y_train, n_clusters=k, agg=args.agg, seed=args.seed
        )
        train_preds = predict_from_centroids(X_train, centroids, cluster_hrs, top_k=args.top_k)
        tr_mae, tr_rmse, _ = compute_metrics(train_preds, y_train)

        if val_subjects:
            val_preds = predict_from_centroids(X_val, centroids, cluster_hrs, top_k=args.top_k)
            va_mae, va_rmse, va_r = compute_metrics(val_preds, y_val)
            print(f"{k:>5d} | {tr_mae:>10.2f} | {va_mae:>9.2f} | {va_rmse:>9.2f} | {va_r:>7.3f}")
            if va_mae < best_val_mae:
                best_val_mae = va_mae
                best_k = k
                best_model = (centroids, cluster_hrs, cluster_stds, cluster_counts)
        else:
            print(f"{k:>5d} | {tr_mae:>10.2f} | {tr_rmse:>10.2f}")
            if tr_mae < best_val_mae:
                best_val_mae = tr_mae
                best_k = k
                best_model = (centroids, cluster_hrs, cluster_stds, cluster_counts)

    # Optionally refit winning K on all subjects before saving final deployment artifact
    if args.refit_all and val_subjects:
        print(f"\nRefitting best K={best_k} on all {n_subjects} subject(s) for deployment...")
        best_model = fit_kmeans_clusters(
            rpds, gt_bpms, n_clusters=best_k, agg=args.agg, seed=args.seed
        )

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    centroids, cluster_hrs, cluster_stds, cluster_counts = best_model
    RBCGEstimator.save_model(
        model_path=args.output,
        centroids=centroids,
        cluster_hrs=cluster_hrs,
        cluster_stds=cluster_stds,
        cluster_counts=cluster_counts,
        min_hz=float(data["min_hz"]),
        max_hz=float(data["max_hz"]),
    )

    print(f"\nSaved rBCG k-means model (K={centroids.shape[0]}) -> {args.output}")
    print(f"Cluster HR coverage: {np.min(cluster_hrs):.1f} – {np.max(cluster_hrs):.1f} BPM")


if __name__ == "__main__":
    main()