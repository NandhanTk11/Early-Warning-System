import os

# Suppress verbose MediaPipe / TensorFlow Lite logs before importing mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

import argparse
import yaml

from src.pipeline.orchestrator import PatientWatchOrchestrator


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="PatientWatch Multimodal Patient Monitoring Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--source", type=str, default=None, help="Override webcam index or video file path.")
    parser.add_argument("--rbcg-mode", type=str, choices=["kmeans", "fft"], default=None)
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument("--rr-debug", action="store_true", help="Log respiratory samples and plot filtered flow.")
    parser.add_argument(
        "--rr-roi",
        type=str,
        choices=["pose", "face"],
        default=None,
        help="Override respiration ROI source (pose or face).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.source is not None:
        cfg["source"]["input"] = args.source
    if args.rbcg_mode is not None:
        cfg["rbcg"]["mode"] = args.rbcg_mode
    if args.no_display:
        cfg["telemetry"]["show_overlay"] = False
    if args.rr_debug:
        cfg.setdefault("respiration", {})["debug"] = True
    if args.rr_roi is not None:
        cfg.setdefault("respiration", {})["roi_source"] = args.rr_roi

    orchestrator = PatientWatchOrchestrator(cfg)
    orchestrator.run()


if __name__ == "__main__":
    main()