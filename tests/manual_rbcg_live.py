import os
import sys

# Suppress verbose MediaPipe / TFLite logs before importing mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RPPG_DIR = os.path.join(PROJECT_ROOT, "rppg")
for path in (PROJECT_ROOT, RPPG_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import argparse
import time

import cv2

from preprocessing import Preprocessor
from rbcg.engine import RBCGEngine


def draw_hud(frame, face_bbox, out, fps_est):
    """Draws face box, forehead/nose ROIs, KLT feature points, and rBCG telemetry."""
    # 1. Face bounding box from shared MediaPipe Preprocessor
    if face_bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # 2. Forehead & nose KLT seeding ROIs
    roi_rects = out.get("roi_rects")
    if roi_rects is not None:
        for rx1, ry1, rx2, ry2 in roi_rects:
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 200, 0), 1)

    # 3. Live tracked KLT corner points
    pts = out.get("points")
    if pts is not None and len(pts) > 0:
        dot_color = (0, 255, 0) if out["rbcg_valid"] else (0, 165, 255)
        for px, py in pts:
            cv2.circle(frame, (int(round(px)), int(round(py))), 2, dot_color, -1)

    # 4. Top-left status panel
    cv2.rectangle(frame, (10, 10), (390, 165), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (390, 165), (90, 90, 90), 1)

    mode_str = out["active_mode"].upper()
    if not out["ready"]:
        hr_text = f"WARMING UP ({out['buffer_duration']:.1f}s)"
        hr_color = (0, 215, 255)
    elif out["hr_bpm"] is not None:
        status_tag = "VALID" if out["rbcg_valid"] else f"LOW-Q ({out['invalid_reason']})"
        hr_text = f"rBCG HR: {out['hr_bpm']:.1f} BPM [{mode_str}]"
        hr_color = (0, 255, 100) if out["rbcg_valid"] else (0, 140, 255)
    else:
        hr_text = f"NO SIGNAL ({out['invalid_reason']})"
        hr_color = (0, 80, 255)

    cv2.putText(frame, hr_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hr_color, 2)

    # Side-by-side K-Means vs FFT readout for live comparison
    km_str = f"{out['hr_kmeans']:.1f}" if out["hr_kmeans"] is not None else "--"
    fft_str = f"{out['hr_fft']:.1f}" if out["hr_fft"] is not None else "--"
    cv2.putText(
        frame,
        f"KMeans: {km_str} BPM  |  FFT: {fft_str} BPM",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )

    # Quality & tracking metrics
    valid_str = "YES" if out["rbcg_valid"] else f"NO ({out['invalid_reason']})"
    cv2.putText(
        frame,
        f"Valid: {valid_str}  |  SNR: {out['snr_db']:.1f} dB  |  Per: {out['periodicity']:.2f}",
        (20, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
    )
    cv2.putText(
        frame,
        f"Tracks: {out['num_tracks']} (full: {out['full_span_tracks']})  |  Win: {out['buffer_duration']:.1f}s",
        (20, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
    )
    cv2.putText(
        frame,
        f"FPS: {fps_est:.1f}  |  Keys: [m] mode  [r] reset  [q] quit",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 160, 160),
        1,
    )


def main():
    parser = argparse.ArgumentParser(description="Live webcam test for the rBCG engine.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--mode", choices=("kmeans", "fft"), default="kmeans",
                        help="Initial HR estimation mode.")
    parser.add_argument("--model", type=str, default="rbcg/rbcg_kmeans.npz",
                        help="Path to trained k-means `.npz` model.")
    parser.add_argument("--window", type=float, default=30.0, help="Max sliding window (seconds).")
    parser.add_argument("--min-window", type=float, default=10.0, help="Warm-up window (seconds).")
    parser.add_argument("--top-k", type=int, default=1, help="Nearest centroids for k-means.")
    args = parser.parse_args()

    model_path = args.model if os.path.isfile(args.model) else None
    if args.mode == "kmeans" and model_path is None:
        print(f"Note: '{args.model}' not found yet — running with automatic fallback to FFT mode.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    preprocessor = Preprocessor()
    engine = RBCGEngine(
        fps=30.0,
        mode=args.mode,
        model_path=model_path,
        window_seconds=args.window,
        min_window_seconds=args.min_window,
        estimate_interval=1.0,
        top_k=args.top_k,
        fallback_to_fft=True,
    )

    prev_t = time.perf_counter()
    fps_est = 30.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-6)
            fps_est = 0.9 * fps_est + 0.1 * (1.0 / dt)
            prev_t = now

            # 1. Shared MediaPipe face detection (same call used by rPPG)
            roi_info = preprocessor.extract_green_trace(frame)

            # 2. Always-warm KLT tracking + 1 Hz PCA/RPD/HR estimation
            out = engine.update(frame, roi_info["bbox"], now)

            # 3. Render HUD
            draw_hud(frame, roi_info["bbox"], out, fps_est)
            cv2.imshow("PatientWatch - Live rBCG Test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                engine.reset()
                preprocessor.reset()
            elif key == ord("m"):
                next_mode = "fft" if engine.estimator.mode == "kmeans" else "kmeans"
                engine.set_mode(next_mode)
                print(f"Switched rBCG mode -> {next_mode}")
    finally:
        cap.release()
        preprocessor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()