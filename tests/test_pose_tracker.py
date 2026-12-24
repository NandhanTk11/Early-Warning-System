import unittest
from types import SimpleNamespace

import numpy as np

from src.engines.respiration.engine import RespirationEngine
from src.vision.pose_tracker import PoseTracker, compute_chest_bbox, extract_upper_body_joints


def _make_landmarks(overrides=None):
    lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)]
    if overrides:
        for idx, (x, y, vis) in overrides.items():
            lms[idx] = SimpleNamespace(x=x, y=y, visibility=vis)
    return lms


class _FakePoseRunner:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.calls = 0
        self.closed = False

    def process(self, rgb):
        self.calls += 1
        if self.landmarks is None:
            return SimpleNamespace(pose_landmarks=None)
        return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=self.landmarks))

    def close(self):
        self.closed = True


class PoseTrackerTests(unittest.TestCase):
    def test_shoulders_only_box_geometry_and_aspect_ratio(self):
        # Shoulders at x=220 and x=420 (sw=200 px), y=200 on 640x480 frame; hips invisible
        lms = _make_landmarks({
            11: (420 / 640, 200 / 480, 0.95),
            12: (220 / 640, 200 / 480, 0.92),
        })
        box = compute_chest_bbox(lms, 640, 480)
        self.assertEqual(box, (236, 176, 404, 288))
        w = box[2] - box[0]
        h = box[3] - box[1]
        self.assertAlmostEqual(w / h, 1.5, places=2)

    def test_hip_clamp_limits_bottom_edge(self):
        lms = _make_landmarks({
            11: (420 / 640, 200 / 480, 0.95),
            12: (220 / 640, 200 / 480, 0.95),
            23: (400 / 640, 320 / 480, 0.90),
            24: (240 / 640, 320 / 480, 0.90),
        })
        box = compute_chest_bbox(lms, 640, 480)
        # mid_y=200, hip_mid_y=320 -> clamp y2 = 200 + 0.55 * 120 = 266 (< 288)
        self.assertEqual(box, (236, 176, 404, 266))

    def test_low_visibility_returns_none(self):
        lms = _make_landmarks({
            11: (0.65, 0.4, 0.95),
            12: (0.35, 0.4, 0.30),
        })
        self.assertIsNone(compute_chest_bbox(lms, 640, 480, vis_thresh=0.5))

    def test_upper_body_joints_extracted(self):
        lms = _make_landmarks({
            11: (0.6, 0.4, 0.9),
            12: (0.4, 0.4, 0.9),
            15: (0.7, 0.7, 0.8),
        })
        joints = extract_upper_body_joints(lms, 640, 480, vis_thresh=0.5)
        self.assertIn("left_shoulder", joints)
        self.assertIn("right_shoulder", joints)
        self.assertIn("left_wrist", joints)
        self.assertNotIn("right_wrist", joints)

    def test_throttles_to_5hz_and_caches_between_ticks(self):
        lms = _make_landmarks({
            11: (420 / 640, 200 / 480, 0.95),
            12: (220 / 640, 200 / 480, 0.95),
        })
        tracker = PoseTracker.__new__(PoseTracker)
        tracker.model_complexity = 0
        tracker.visibility_thresh = 0.5
        tracker.sample_hz = 5.0
        tracker.min_detection_confidence = 0.5
        tracker.min_tracking_confidence = 0.5
        tracker.min_shoulder_px = 40.0
        tracker._pose = _FakePoseRunner(lms)
        tracker._reset_state()

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for i in range(30):  # 1 second at 30 FPS -> must call Pose exactly 5 times
            out = tracker.update(frame, i / 30.0)
            self.assertTrue(out["has_pose"])
            self.assertEqual(out["chest_bbox"], (236, 176, 404, 288))

        self.assertEqual(tracker._pose.calls, 5)

    def test_respiration_engine_runs_mask_resilient_with_no_face(self):
        rng = np.random.default_rng(7)
        base = rng.integers(30, 225, size=(480, 640, 3), dtype=np.uint8)
        chest_box = (236, 176, 404, 288)
        engine = RespirationEngine(min_texture=1.0)

        out = None
        for step in range(126):  # 25 s at 5 Hz, 0.25 Hz (15 BrPM) vertical motion, face_box=None
            t = step * 0.2
            shift = int(round(3.0 * np.sin(2.0 * np.pi * 0.25 * t)))
            frame = np.roll(base, shift, axis=0)
            out = engine.update(frame, None, t, chest_box=chest_box)

        self.assertEqual(out["state"], "VALID")
        self.assertEqual(out["bbox"], chest_box)
        self.assertIsNotNone(out["rr_brpm"])
        self.assertAlmostEqual(out["rr_brpm"], 15.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()