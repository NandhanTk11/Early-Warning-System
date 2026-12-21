import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import csv
import time

import cv2
import numpy as np
import yaml

from src.engines.rbcg.engine import RBCGEngine
from src.engines.rppg.engine import RPPGEngine
from src.engines.rppg.filtering import SignalFilter
from src.engines.rppg.preprocessing import Preprocessor
from src.fusion.arbitrator import ModalityArbitrator


def find_ubfc_subjects(dataset_path):
    if os.path.isfile(os.path.join(dataset_path, "vid.avi")):
        return [dataset_path]
    subjects = []
    for root, dirs, files in os.walk(dataset_path):
        dirs.sort()
        if "vid.avi" in files and ("ground_truth.txt" in files or "gtdump.xmp" in files):
            subjects.append(root)
    return subjects


def load_ubfc_ground_truth(subject_dir, video_fps, total_frames):
    gt_txt = os.path.join(subject_dir, "ground_truth.txt")
    gt_xmp = os.path.join(subject_dir, "gtdump.xmp")
    fallback_times = np.arange(total_frames, dtype=np.float64) / video_fps

    if os.path.isfile(gt_txt):
        data = np.loadtxt(gt_txt)
        gt_ppg = data[0, :].astype(np.float64)
        gt_hr = data[1, :].astype(np.float64)
        gt_t = data[2, :].astype(np.float64) - data[2, 0]
        frame_times = (
            gt_t.copy() if gt_t.size == total_frames else np.linspace(0.0, gt_t[-1], total_frames)
        )
        return {"frame_times": frame_times, "gt_times": gt_t, "gt_ppg": gt_ppg, "gt_hr": gt_hr}

    if os.path.isfile(gt_xmp):
        data = np.loadtxt(gt_xmp, delimiter=",")
        gt_t = (data[:, 0].astype(np.float64) - data[0, 0]) / 1000.0
        return {
            "frame_times": fallback_times,
            "gt_times": gt_t,
            "gt_ppg": data[:, 3].astype(np.float64),
            "gt_hr": data[:, 1].astype(np.float64),
        }

    raise FileNotFoundError(f"No ground truth file found in {subject_dir}")


def compute_gt_bpm_at(now, gt_times, gt_ppg, gt_hr, gt_filter, win_s=10.0, min_hz=0.75, max_hz=2.5):
    """Computes aligned fingertip PPG ground-truth BPM over [now - win_s, now]."""
    t0 = max(float(gt_times[0]), now - win_s)
    if (now - t0) < 3.0:
        return None

    n_pts = max(90, int(round((now - t0) * 30.0)))
    t_u = np.linspace(t0, now, n_pts)
    eff_fs = (n_pts - 1) / (now - t0)
    ppg_u = np.interp(t_u, gt_times, gt_ppg)

    filtered = gt_filter.bandpass(ppg_u, fs=eff_fs)
    if filtered is not None and np.std(filtered) > 1e-12:
        x = filtered - np.mean(filtered)
        n_fft = max(4096, 1 << (x.size - 1).bit_length())
        spec = np.fft.rfft(x * np.hanning(x.size), n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_fs)
        mask = (freqs >= min_hz) & (freqs <= max_hz)
        if np.any(mask):
            power = np.abs(spec[mask]) ** 2
            if np.sum(power) > 1e-12:
                return float(freqs[mask][int(np.argmax(power))] * 60.0)

    return float(np.mean(np.interp(t_u, gt_times, gt_hr)))


def compute_metrics(preds, gts, total_eval_steps):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    mask = np.isfinite(preds) & np.isfinite(gts)
    p, g = preds[mask], gts[mask]
    n = int(p.size)
    cov = 100.0 * n / max(int(total_eval_steps), 1)
    if n == 0:
        return {"n": 0, "cov": cov, "mae": np.nan, "rmse": np.nan, "r": np.nan, "w5": np.nan, "w10": np.nan}

    err = p - g
    abs_err = np.abs(err)
    r = float(np.corrcoef(p, g)[0, 1]) if (n >= 2 and np.std(p) > 1e-9 and np.std(g) > 1e-9) else np.nan
    return {
        "n": n,
        "cov": cov,
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r": r,
        "w5": 100.0 * float(np.mean(abs_err <= 5.0)),
        "w10": 100.0 * float(np.mean(abs_err <= 10.0)),
    }


def fmt(val, width=7, decimals=2, suffix=""):
    if val is None or not np.isfinite(val):
        return f"{'--':>{width}}"
    return f"{val:>{width - len(suffix)}.{decimals}f}{suffix}"


def evaluate_subject(subject_dir, preprocessor, cfg, args):
    subject_name = os.path.basename(os.path.normpath(subject_dir))
    cap = cv2.VideoCapture(os.path.join(subject_dir, "vid.avi"))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open vid.avi in {subject_dir}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gt = load_ubfc_ground_truth(subject_dir, fps, max(total_frames, 1))

    rppg_cfg = cfg["rppg"]
    rakf_cfg = rppg_cfg["rakf"]
    rbcg_cfg = cfg["rbcg"]

    preprocessor.reset()
    rppg_engine = RPPGEngine(
        fps=fps,
        method=rppg_cfg.get("method", "pos"),
        pos_window_seconds=rppg_cfg.get("pos_window_seconds", 1.6),
        window_seconds=rppg_cfg["window_seconds"],
        min_window_seconds=rppg_cfg["min_window_seconds"],
        min_samples=rppg_cfg["min_samples"],
        max_gap_seconds=rppg_cfg["max_gap_seconds"],
        dsp_stride=rppg_cfg["dsp_stride"],
        low_hz=rppg_cfg["low_hz"],
        high_hz=rppg_cfg["high_hz"],
        q_per_sec=rakf_cfg["q_per_sec"],
        r0=rakf_cfg["r0"],
        beta=rakf_cfg["beta"],
        alpha=rakf_cfg["alpha"],
    )
    rbcg_engine = RBCGEngine(
        fps=fps,
        mode=rbcg_cfg["mode"],
        model_path=rbcg_cfg["model_path"],
        window_seconds=rbcg_cfg["window_seconds"],
        min_window_seconds=rbcg_cfg["min_window_seconds"],
        estimate_interval=rbcg_cfg["estimate_interval"],
        min_hz=rbcg_cfg["min_hz"],
        max_hz=rbcg_cfg["max_hz"],
        n_bins=rbcg_cfg["n_bins"],
        top_k=rbcg_cfg["top_k"],
        fallback_to_fft=rbcg_cfg["fallback_to_fft"],
    )
    arbitrator = ModalityArbitrator(**cfg["arbitrator"])
    gt_filter = SignalFilter(fps=fps, low_hz=rppg_cfg["low_hz"], high_hz=rppg_cfg["high_hz"])

    rng = np.random.default_rng(42)
    rows = []
    frame_idx = 0
    last_eval_ts = None
    proc_sec = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = float(gt["frame_times"][frame_idx]) if frame_idx < gt["frame_times"].size else (frame_idx / fps)
            in_dropout = (
                args.dropout is not None and args.dropout[0] <= now <= args.dropout[1]
            )

            t0 = time.perf_counter()
            roi_info = preprocessor.extract_green_trace(frame)

            # Apply optional synthetic optical fault ONLY to rPPG input (simulating dim lighting / skin washout)
            if in_dropout:
                rppg_roi = dict(roi_info)
                if args.fault_mode == "loss":
                    rppg_roi["green_mean"] = None
                    rppg_roi["rgb_mean"] = None
                elif rppg_roi["rgb_mean"] is not None:
                    noise = rng.normal(0.0, 25.0, size=3)
                    noisy_rgb = tuple(float(c + n) for c, n in zip(rppg_roi["rgb_mean"], noise))
                    rppg_roi["rgb_mean"] = noisy_rgb
                    rppg_roi["green_mean"] = noisy_rgb[1]
            else:
                rppg_roi = roi_info

            rppg_out = rppg_engine.update(rppg_roi, now, cam_fps=fps)
            rbcg_out = rbcg_engine.update(frame, roi_info["bbox"], now)
            arb_out = arbitrator.update(rppg_out, rbcg_out, now)
            proc_sec += time.perf_counter() - t0

            if now >= args.eval_start and (last_eval_ts is None or (now - last_eval_ts) >= args.step):
                last_eval_ts = now
                gt_bpm = compute_gt_bpm_at(
                    now, gt["gt_times"], gt["gt_ppg"], gt["gt_hr"], gt_filter,
                    min_hz=rppg_cfg["low_hz"], max_hz=rppg_cfg["high_hz"],
                )
                if gt_bpm is not None and (rppg_cfg["low_hz"] * 60.0) <= gt_bpm <= (rppg_cfg["high_hz"] * 60.0):
                    rppg_hr = float(rppg_out["hr"]) if rppg_out["hr"] is not None else np.nan
                    rbcg_hr = (
                        float(arb_out["rbcg_hr"])
                        if (arb_out["rbcg_hr"] is not None and arb_out["rbcg_usable"])
                        else np.nan
                    )
                    fused_hr = (
                        float(arb_out["hr_fused"])
                        if (arb_out["hr_fused"] is not None and not arb_out["is_stale"])
                        else np.nan
                    )
                    rows.append({
                        "subject": subject_name,
                        "timestamp": now,
                        "in_dropout": in_dropout,
                        "gt_bpm": gt_bpm,
                        "rppg_hr": rppg_hr,
                        "rbcg_hr": rbcg_hr,
                        "fused_hr": fused_hr,
                        "state": arb_out["state"],
                        "is_held": arb_out["is_held"],
                        "rppg_snr_db": arb_out["rppg_snr_db"],
                        "rbcg_snr_db": arb_out["rbcg_snr_db"],
                    })

            frame_idx += 1
    finally:
        cap.release()

    ms_per_frame = (1000.0 * proc_sec / frame_idx) if frame_idx > 0 else np.nan
    return subject_name, ms_per_frame, arbitrator.transition_count, rows


def print_pooled(title, rows):
    n_tot = len(rows)
    gt = [r["gt_bpm"] for r in rows]
    rppg = [r["rppg_hr"] for r in rows]
    rbcg = [r["rbcg_hr"] for r in rows]
    fused = [r["fused_hr"] for r in rows]

    print(f"\n=== {title} (n={n_tot} eval ticks) ===")
    hdr = f"{'Modality':<18} | {'Cov%':>6} | {'MAE':>7} | {'RMSE':>7} | {'r':>6} | {'<=5 BPM':>8} | {'<=10 BPM':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, preds in [("rPPG Only", rppg), ("rBCG Only (Gated)", rbcg), ("Fused (Arbitrator)", fused)]:
        m = compute_metrics(preds, gt, n_tot)
        print(
            f"{name:<18} | {fmt(m['cov'], 6, 1, '%')} | {fmt(m['mae'], 7)} | {fmt(m['rmse'], 7)} | "
            f"{fmt(m['r'], 6, 3)} | {fmt(m['w5'], 8, 1, '%')} | {fmt(m['w10'], 8, 1, '%')}"
        )

    states = [r["state"] for r in rows]
    pct = lambda s: 100.0 * sum(x == s for x in states) / max(n_tot, 1)
    print(
        f"State Mix -> RPPG_PRIMARY: {pct('RPPG_PRIMARY'):.1f}% | "
        f"RBCG_FALLBACK: {pct('RBCG_FALLBACK'):.1f}% | "
        f"HOLD_INVALID: {pct('HOLD_INVALID'):.1f}% | "
        f"WARMUP: {pct('WARMUP'):.1f}%"
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark Unified PatientWatch (rPPG + rBCG + Arbitrator).")
    parser.add_argument("--dataset", type=str, required=True, help="Path to UBFC-rPPG test folder.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--eval-start", type=float, default=15.0, help="Start scoring after both engines warm up (s).")
    parser.add_argument("--step", type=float, default=1.0, help="Evaluation tick interval (s).")
    parser.add_argument("--dropout", type=float, nargs=2, default=None, metavar=("START_S", "END_S"),
                        help="Inject synthetic optical fault between START_S and END_S (e.g., --dropout 25 45).")
    parser.add_argument("--fault-mode", choices=("loss", "noise"), default="loss",
                        help="'loss' drops skin ROI; 'noise' adds broadband optical noise to green channel.")
    parser.add_argument("--save-csv", type=str, default=None, help="Optional per-second telemetry CSV path.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    subject_dirs = find_ubfc_subjects(args.dataset)
    if not subject_dirs:
        raise FileNotFoundError(f"No valid UBFC subject folders found under: {args.dataset}")

    mode_desc = (
        f"OPTICAL DROPOUT ({args.fault_mode}) {args.dropout[0]:.0f}-{args.dropout[1]:.0f}s"
        if args.dropout else "NORMAL (no synthetic fault)"
    )
    print(f"Benchmarking {len(subject_dirs)} subject(s) | Mode: {mode_desc}\n")

    hdr = (
        f"{'Subject':<12} | {'rPPG':>6} | {'rBCG':>6} | {'Fused':>6} | "
        f"{'F_Cov%':>6} | {'%RPPG':>5} | {'%RBCG':>5} | {'%HOLD':>5} | {'Sw':>3} | {'ms/fr':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    all_rows = []
    latencies = []
    preprocessor = Preprocessor()
    try:
        for sdir in subject_dirs:
            subj, ms_pf, switches, rows = evaluate_subject(sdir, preprocessor, cfg, args)
            all_rows.extend(rows)
            latencies.append(ms_pf)

            n = len(rows)
            gt = [r["gt_bpm"] for r in rows]
            m_rp = compute_metrics([r["rppg_hr"] for r in rows], gt, n)
            m_rb = compute_metrics([r["rbcg_hr"] for r in rows], gt, n)
            m_fu = compute_metrics([r["fused_hr"] for r in rows], gt, n)
            st = [r["state"] for r in rows]
            p_rp = 100.0 * sum(x == "RPPG_PRIMARY" for x in st) / max(n, 1)
            p_rb = 100.0 * sum(x == "RBCG_FALLBACK" for x in st) / max(n, 1)
            p_hd = 100.0 * sum(x == "HOLD_INVALID" for x in st) / max(n, 1)

            print(
                f"{subj:<12} | {fmt(m_rp['mae'], 6)} | {fmt(m_rb['mae'], 6)} | {fmt(m_fu['mae'], 6)} | "
                f"{fmt(m_fu['cov'], 6, 1, '%')} | {p_rp:>5.1f} | {p_rb:>5.1f} | {p_hd:>5.1f} | "
                f"{switches:>3d} | {fmt(ms_pf, 5, 1)}"
            )
    finally:
        preprocessor.close()

    print_pooled("Pooled All Timestamps", all_rows)
    if args.dropout:
        drop_rows = [r for r in all_rows if r["in_dropout"]]
        print_pooled(f"During Optical Dropout Only ({args.dropout[0]:.0f}-{args.dropout[1]:.0f}s)", drop_rows)

    avg_ms = float(np.nanmean(latencies))
    print(f"\nMean Unified Latency (MediaPipe + rPPG + rBCG + Arbitrator): {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS)")

    if args.save_csv and all_rows:
        parent = os.path.dirname(os.path.abspath(args.save_csv))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved fusion telemetry CSV -> {args.save_csv}")


if __name__ == "__main__":
    main()