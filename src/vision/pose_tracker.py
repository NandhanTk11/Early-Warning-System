"""Throttled 5 Hz MediaPipe Pose tracker for mask-resilient chest ROI and upper-body joints."""
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np


# Shared landmark indices for Respiration (shoulders/hips) and future Agitation (arms/head)
UPPER_BODY_LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}


def compute_chest_bbox(
    landmarks,
    frame_w,
    frame_h,
    vis_thresh=0.5,
    min_shoulder_px=40.0,
    min_box_w=40,
    min_box_h=30,
):
    """Build a 1.5:1 upper-chest bounding box from shoulder landmarks (hips optional).

    Returns:
        Tuple (x1, y1, x2, y2) in pixel coordinates, or None if shoulders are not reliable.
    """
    if landmarks is None or len(landmarks) <= 24 or frame_w <= 0 or frame_h <= 0:
        return None

    l_sh = landmarks[11]
    r_sh = landmarks[12]
    if l_sh.visibility < vis_thresh or r_sh.visibility < vis_thresh:
        return None

    lx, ly = float(l_sh.x) * frame_w, float(l_sh.y) * frame_h
    rx, ry = float(r_sh.x) * frame_w, float(r_sh.y) * frame_h

    sw = float(np.hypot(rx - lx, ry - ly))
    if sw < min_shoulder_px:
        return None

    mid_x = 0.5 * (lx + rx)
    mid_y = 0.5 * (ly + ry)

    # 0.84 * sw wide by 0.56 * sw tall -> exact 1.5:1 ratio matching 120x80 crop.
    # Starting at -0.12 * sw includes collarbone/neckline edges to prevent LOW_TEXTURE on plain shirts.
    x1 = int(round(mid_x - 0.42 * sw))
    x2 = int(round(mid_x + 0.42 * sw))
    y1 = int(round(mid_y - 0.12 * sw))
    y2 = int(round(mid_y + 0.44 * sw))

    # Optional lower clamp if hips are visible (safe when hips are covered by a blanket)
    l_hip = landmarks[23]
    r_hip = landmarks[24]
    if l_hip.visibility >= vis_thresh and r_hip.visibility >= vis_thresh:
        hip_mid_y = 0.5 * (float(l_hip.y) + float(r_hip.y)) * frame_h
        if hip_mid_y > mid_y:
            y2 = min(y2, int(round(mid_y + 0.55 * (hip_mid_y - mid_y))))

    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(0, min(frame_w, x2))
    y2 = max(0, min(frame_h, y2))

    if (x2 - x1) < min_box_w or (y2 - y1) < min_box_h:
        return None

    return (x1, y1, x2, y2)


def extract_upper_body_joints(landmarks, frame_w, frame_h, vis_thresh=0.5):
    """Return visible upper-body joints as {name: (x_px, y_px, visibility)}."""
    if landmarks is None or len(landmarks) <= 24:
        return {}

    joints = {}
    for name, idx in UPPER_BODY_LANDMARKS.items():
        lm = landmarks[idx]
        vis = float(lm.visibility)
        if vis >= vis_thresh:
            joints[name] = (float(lm.x) * frame_w, float(lm.y) * frame_h, vis)
    return joints


class PoseTracker:
    """Shared MediaPipe Pose runner throttled to sample_hz (default 5 Hz)."""

    def __init__(
        self,
        model_complexity=0,
        visibility_thresh=0.5,
        sample_hz=5.0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        min_shoulder_px=40.0,
    ):
        self.model_complexity = int(model_complexity)
        self.visibility_thresh = float(visibility_thresh)
        self.sample_hz = float(sample_hz)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.min_shoulder_px = float(min_shoulder_px)

        self._pose = None
        self._init_pose()
        self._reset_state()

    def _init_pose(self):
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def _reset_state(self):
        self.last_call = None
        self.next_sample = None
        self._cached_bbox = None
        self._cached_joints = {}
        self._cached_has_pose = False

    def reset(self):
        """Reset throttle phase, cached outputs, and MediaPipe internal tracking state."""
        self.close()
        self._init_pose()
        self._reset_state()

    def close(self):
        """Release MediaPipe Pose resources."""
        if self._pose is not None:
            self._pose.close()
            self._pose = None

    def update(self, frame, now, rgb_frame=None):
        """Run Pose inference on 5 Hz ticks and return cached outputs between ticks.

        Args:
            frame: BGR OpenCV frame.
            now: Monotonic timestamp in seconds.
            rgb_frame: Optional pre-converted RGB frame to avoid redundant cvtColor.

        Returns:
            dict: has_pose, chest_bbox, joints, sampled, latency_ms.
        """
        start = perf_counter()

        if self.last_call is not None and now < self.last_call:
            self.reset()
        self.last_call = now

        step = 1.0 / self.sample_hz
        due = self.next_sample is None or now >= self.next_sample - 1e-8

        if due:
            if self.next_sample is None or now - self.next_sample >= step:
                self.next_sample = now
            self.next_sample += step

            if frame is None or frame.size == 0 or self._pose is None:
                self._cached_has_pose = False
                self._cached_bbox = None
                self._cached_joints = {}
            else:
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if rgb_frame is None else rgb_frame

                rgb.flags.writeable = False
                results = self._pose.process(rgb)
                rgb.flags.writeable = True

                if results.pose_landmarks is None:
                    self._cached_has_pose = False
                    self._cached_bbox = None
                    self._cached_joints = {}
                else:
                    lms = results.pose_landmarks.landmark
                    self._cached_has_pose = True
                    self._cached_bbox = compute_chest_bbox(
                        lms,
                        w,
                        h,
                        vis_thresh=self.visibility_thresh,
                        min_shoulder_px=self.min_shoulder_px,
                    )
                    self._cached_joints = extract_upper_body_joints(
                        lms,
                        w,
                        h,
                        vis_thresh=self.visibility_thresh,
                    )

        return {
            "has_pose": self._cached_has_pose,
            "chest_bbox": self._cached_bbox,
            "joints": self._cached_joints,
            "sampled": due,
            "latency_ms": (perf_counter() - start) * 1000.0,
        }