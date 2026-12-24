import cv2
import numpy as np

from src.fusion.arbitrator import ModalityArbitrator


STATE_COLORS = {
    ModalityArbitrator.WARMUP: (220, 220, 0),
    ModalityArbitrator.RPPG_PRIMARY: (0, 230, 0),
    ModalityArbitrator.RBCG_FALLBACK: (0, 165, 255),
    ModalityArbitrator.HOLD_INVALID: (0, 0, 255),
}


def draw_respiration(frame, rr, debug, pose_out=None):
    h, w = frame.shape[:2]
    color = {
        "VALID": (130, 240, 110),
        "HOLD": (40, 190, 255),
        "INVALID": (100, 110, 255),
    }.get(rr["state"], (255, 220, 120))

    if rr["bbox"] is not None:
        x1, y1, x2, y2 = rr["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    if debug and pose_out is not None and pose_out.get("joints"):
        joints = pose_out["joints"]
        l_sh = joints.get("left_shoulder")
        r_sh = joints.get("right_shoulder")
        if l_sh is not None:
            cv2.circle(frame, (int(round(l_sh[0])), int(round(l_sh[1]))), 4, (255, 220, 0), -1)
        if r_sh is not None:
            cv2.circle(frame, (int(round(r_sh[0])), int(round(r_sh[1]))), 4, (255, 220, 0), -1)
        if l_sh is not None and r_sh is not None:
            cv2.line(
                frame,
                (int(round(l_sh[0])), int(round(l_sh[1]))),
                (int(round(r_sh[0])), int(round(r_sh[1]))),
                (255, 220, 0),
                1,
                cv2.LINE_AA,
            )

    rate = "--" if rr["rr_brpm"] is None else f"{rr['rr_brpm']:.1f}"
    src_tag = "POSE" if pose_out is not None else "FACE"
    label = f"RR [{src_tag}] {rate} BrPM  {rr['state']}"
    if rr["status"] != rr["state"]:
        label += "  " + rr["status"]
    if rr["status"] == "STALE":
        label += " / " + rr["reason"]
    if rr["state"] == "HOLD" and rr["age_s"] is not None:
        label += f"  {rr['age_s']:.1f}s old"

    cv2.rectangle(frame, (0, h - 34), (w, h), (22, 22, 22), -1)
    cv2.putText(frame, label, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    wave = rr["waveform"]
    if debug and wave is not None and len(wave) >= 2 and h >= 290:
        # Right-aligned, fixed 30-second time axis. Amplitude auto-scales.
        cv2.rectangle(frame, (0, h - 108), (w, h - 35), (22, 22, 22), -1)
        x = w - 10 - np.arange(len(wave))[::-1] * (w - 20) / 150
        y = h - 62 - 23 * wave / max(np.max(np.abs(wave)), 0.01)
        cv2.polylines(frame, [np.column_stack((x, y)).astype(np.int32)], False, color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"Filtered flow | last estimate | purity {rr['purity']:.2f}",
            (10, h - 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
        )


def draw_multimodal_hud(
    frame,
    roi_info,
    rppg_out,
    rbcg_out,
    arb_out,
    cam_fps,
    sim_fault=False,
    rbcg_mode="kmeans",
    rr=None,
    rr_debug=False,
    pose_out=None,
):
    """Renders ROI overlays, active arbitration state, fused HR, and dual-modality telemetry."""
    _, w = frame.shape[:2]
    if rr is not None:
        draw_respiration(frame, rr, rr_debug, pose_out=pose_out)

    if roi_info is not None:
        for pts in roi_info["polygons"].values():
            poly_color = (0, 80, 255) if sim_fault else (0, 220, 0)
            cv2.polylines(frame, [pts], isClosed=True, color=poly_color, thickness=1)

        if roi_info["bbox"] is not None:
            x1, y1, x2, y2 = roi_info["bbox"]
            box_color = (0, 165, 255) if roi_info["high_motion"] else STATE_COLORS[arb_out["state"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (min(w - 10, 560), 178), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0.0, frame)

    state = arb_out["state"]
    state_color = STATE_COLORS.get(state, (220, 220, 220))

    badge = f"MODE: {state}" + ("  [SIM OPTICAL FAULT]" if sim_fault else "")
    cv2.putText(frame, badge, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, state_color, 2)
    cv2.putText(frame, f"FPS: {cam_fps:.1f}", (455, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)

    hr_fused = arb_out["hr_fused"]
    if state == ModalityArbitrator.WARMUP:
        cv2.putText(
            frame,
            f"Warming up... rPPG {int(rppg_out['warmup_pct'])}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (220, 220, 220),
            2,
        )
    elif hr_fused is not None:
        prefix = "HOLD: " if arb_out["is_held"] else "BPM: "
        cv2.putText(frame, f"{prefix}{hr_fused:.1f}", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 1.4, state_color, 3)
        if arb_out["dwell_label"]:
            pct = int(100 * arb_out["dwell_progress"])
            cv2.putText(
                frame,
                f"{arb_out['dwell_label']} ({pct}%)",
                (290, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
            )
    else:
        cv2.putText(frame, "SIGNAL INVALID", (20, 84), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    rppg_hr_str = f"{arb_out['rppg_hr']:.1f}" if arb_out["rppg_hr"] is not None else "--"
    rppg_line = (
        f"rPPG | HR: {rppg_hr_str:>5} | SNR: {arb_out['rppg_snr_db']:+5.1f} dB | "
        f"SQI: {arb_out['rppg_sqi']:.2f} | {'DEGRADED' if arb_out['rppg_degraded'] else 'OK'}"
    )
    cv2.putText(frame, rppg_line, (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1)

    rbcg_hr_str = f"{arb_out['rbcg_hr']:.1f}" if arb_out["rbcg_hr"] is not None else "--"
    rbcg_buf = float(rbcg_out.get("buffer_duration", 0.0)) if rbcg_out else 0.0
    rbcg_status = "READY" if arb_out["rbcg_usable"] else (rbcg_out.get("invalid_reason") or "WARMING")
    rbcg_line = (
        f"rBCG ({rbcg_mode}) | HR: {rbcg_hr_str:>5} | SNR: {arb_out['rbcg_snr_db']:+5.1f} dB | "
        f"Buf: {rbcg_buf:4.1f}s | {rbcg_status}"
    )
    cv2.putText(frame, rbcg_line, (20, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1)

    cv2.putText(
        frame,
        "Keys: [f] Sim rPPG Fault  [m] Toggle rBCG Mode  [r] Reset  [q] Quit",
        (20, 168),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (170, 170, 170),
        1,
    )