from collections import deque
import os
import time

import cv2

from src.engines.rbcg.engine import RBCGEngine
from src.engines.respiration.engine import RespirationEngine
from src.engines.rppg.engine import RPPGEngine
from src.engines.rppg.preprocessing import Preprocessor
from src.fusion.arbitrator import ModalityArbitrator
from src.ingestion.opencv_source import OpenCVSource
from src.telemetry.local_overlay import draw_multimodal_hud
from src.vision.pose_tracker import PoseTracker


class PatientWatchOrchestrator:
    """Connects ingestion, shared MediaPipe ROI/Pose, rPPG, rBCG, Respiration, arbitrator, and overlay."""

    def __init__(self, cfg):
        self.cfg = cfg

        src_cfg = cfg["source"]
        self.source = OpenCVSource(
            source=src_cfg["input"],
            target_fps=src_cfg["fps"],
            width=src_cfg["width"],
            height=src_cfg["height"],
        )

        self.preprocessor = None
        self.pose_tracker = None
        self.respiration = None
        self.rppg_engine = None
        self.rbcg_engine = None
        self.arbitrator = None
        self.rbcg_mode = cfg["rbcg"]["mode"]
        self.rr_roi_source = "pose"
        self.model_path = None

    def _build_engines(self, fps):
        rppg_cfg = self.cfg["rppg"]
        rakf_cfg = rppg_cfg["rakf"]
        rbcg_cfg = self.cfg["rbcg"]
        arb_cfg = self.cfg["arbitrator"]

        self.preprocessor = Preprocessor()
        self.rppg_engine = RPPGEngine(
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

        model_candidate = rbcg_cfg["model_path"]
        self.model_path = model_candidate if (model_candidate and os.path.isfile(model_candidate)) else None
        self.rbcg_mode = rbcg_cfg["mode"] if (rbcg_cfg["mode"] == "fft" or self.model_path) else "fft"

        self.rbcg_engine = RBCGEngine(
            fps=fps,
            mode=self.rbcg_mode,
            model_path=self.model_path,
            window_seconds=rbcg_cfg["window_seconds"],
            min_window_seconds=rbcg_cfg["min_window_seconds"],
            estimate_interval=rbcg_cfg["estimate_interval"],
            min_hz=rbcg_cfg["min_hz"],
            max_hz=rbcg_cfg["max_hz"],
            n_bins=rbcg_cfg["n_bins"],
            top_k=rbcg_cfg["top_k"],
            fallback_to_fft=rbcg_cfg["fallback_to_fft"],
        )

        self.arbitrator = ModalityArbitrator(**arb_cfg)

        rr_cfg = dict(self.cfg.get("respiration", {}))
        self.rr_roi_source = rr_cfg.pop("roi_source", "pose")
        self.respiration = RespirationEngine(**rr_cfg)

        vis_cfg = self.cfg.get("vision", {})
        if self.rr_roi_source == "pose":
            self.pose_tracker = PoseTracker(
                model_complexity=vis_cfg.get("pose_model_complexity", 0),
                visibility_thresh=vis_cfg.get("pose_visibility_thresh", 0.5),
                sample_hz=vis_cfg.get("pose_sample_hz", self.respiration.fs),
            )
        else:
            self.pose_tracker = None

    def run(self):
        self.source.open()
        self._build_engines(self.source.fps)

        tel_cfg = self.cfg["telemetry"]
        show_overlay = bool(tel_cfg["show_overlay"])
        window_title = tel_cfg["window_title"]

        frame_times = deque(maxlen=60)
        sim_optical_fault = False
        last_print_ts = 0.0

        print(
            f"PatientWatch started | source={self.source.source} | "
            f"rBCG={self.rbcg_mode} (top_k={self.cfg['rbcg']['top_k']}) | "
            f"RR_ROI={self.rr_roi_source}"
        )
        print("Controls: [f] Sim rPPG fault | [m] Toggle rBCG KMeans/FFT | [r] Reset | [q] Quit")

        try:
            while True:
                ok, frame, now = self.source.read()
                if not ok:
                    break

                wall_now = time.perf_counter()
                frame_times.append(wall_now)
                if len(frame_times) >= 2 and (frame_times[-1] - frame_times[0]) > 0.0:
                    cam_fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                else:
                    cam_fps = self.source.fps

                # 1. Single shared MediaPipe facial ROI pass
                roi_info = self.preprocessor.extract_green_trace(frame)

                # 2. Parallel optical (rPPG), mechanical (rBCG), and respiratory inference
                rppg_out = self.rppg_engine.update(roi_info, now, cam_fps=cam_fps)
                rbcg_out = self.rbcg_engine.update(frame, roi_info["bbox"], now)

                if self.pose_tracker is not None:
                    pose_out = self.pose_tracker.update(frame, now)
                    rr = self.respiration.update(
                        frame,
                        None,
                        now,
                        chest_box=pose_out["chest_bbox"],
                    )
                else:
                    pose_out = None
                    rr = self.respiration.update(frame, roi_info["bbox"], now)

                if sim_optical_fault:
                    arb_rppg_in = dict(rppg_out)
                    arb_rppg_in["snr_db"] = -12.0
                    arb_rppg_in["sq_k"] = 0.05
                    arb_rppg_in["needs_fallback"] = True
                else:
                    arb_rppg_in = rppg_out

                # 3. Hysteresis arbitration
                arb_out = self.arbitrator.update(arb_rppg_in, rbcg_out, now)

                if not show_overlay and (now - last_print_ts) >= 1.0:
                    last_print_ts = now
                    hr_s = f"{arb_out['hr_fused']:.1f}" if arb_out["hr_fused"] is not None else "--"
                    rate = "--" if rr["rr_brpm"] is None else f"{rr['rr_brpm']:.1f}"
                    print(
                        f"t={now:6.1f}s | RR {rate} BrPM {rr['state']}/{rr['status']} | "
                        f"{arb_out['state']:<13} | Fused: {hr_s:>5} BPM | "
                        f"rPPG SNR: {arb_out['rppg_snr_db']:+5.1f} dB | "
                        f"rBCG SNR: {arb_out['rbcg_snr_db']:+5.1f} dB"
                    )

                if show_overlay:
                    draw_multimodal_hud(
                        frame,
                        roi_info,
                        rppg_out,
                        rbcg_out,
                        arb_out,
                        cam_fps,
                        sim_fault=sim_optical_fault,
                        rbcg_mode=self.rbcg_mode,
                        rr=rr,
                        rr_debug=self.respiration.debug,
                        pose_out=pose_out,
                    )
                    cv2.imshow(window_title, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord("f"):
                        sim_optical_fault = not sim_optical_fault
                        print(f"Simulated rPPG optical fault: {'ON' if sim_optical_fault else 'OFF'}")
                    elif key == ord("m") and self.model_path is not None:
                        self.rbcg_mode = "fft" if self.rbcg_mode == "kmeans" else "kmeans"
                        if hasattr(self.rbcg_engine, "estimator"):
                            self.rbcg_engine.estimator.mode = self.rbcg_mode
                        print(f"Switched rBCG mode -> {self.rbcg_mode}")
                    elif key == ord("r"):
                        self.preprocessor.reset()
                        if self.pose_tracker is not None:
                            self.pose_tracker.reset()
                        self.respiration.reset()
                        self.rppg_engine.reset()
                        if hasattr(self.rbcg_engine, "reset"):
                            self.rbcg_engine.reset()
                        self.arbitrator.reset()
                        print("Reset all engines and arbitrator.")
        finally:
            self.source.release()
            if self.preprocessor is not None:
                self.preprocessor.close()
            if self.pose_tracker is not None:
                self.pose_tracker.close()
            if show_overlay:
                cv2.destroyAllWindows()