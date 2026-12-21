import cv2

from src.fusion.arbitrator import ModalityArbitrator


STATE_COLORS = {
    ModalityArbitrator.WARMUP: (220, 220, 0),
    ModalityArbitrator.RPPG_PRIMARY: (0, 230, 0),
    ModalityArbitrator.RBCG_FALLBACK: (0, 165, 255),
    ModalityArbitrator.HOLD_INVALID: (0, 0, 255),
}


def draw_multimodal_hud(
    frame,
    roi_info,
    rppg_out,
    rbcg_out,
    arb_out,
    cam_fps,
    sim_fault=False,
    rbcg_mode="kmeans",
):
    """Renders ROI overlays, active arbitration state, fused HR, and dual-modality telemetry."""
    _, w = frame.shape[:2]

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