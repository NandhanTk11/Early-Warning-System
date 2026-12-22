import unittest

import cv2
import numpy as np

from src.engines.respiration.engine import RespirationEngine
from src.engines.respiration.signal_proc import filter_window
from src.telemetry.local_overlay import draw_respiration


FACE = (100, 15, 200, 95)
IMAGE = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)


def moving(t, offset=0):
    dy = 2 * np.sin(2 * np.pi * 0.25 * t) + offset
    return cv2.warpAffine(IMAGE, np.float32([[1, 0, 0], [0, 1, dy]]), (320, 240))


class RespirationTests(unittest.TestCase):
    def test_jittered_camera(self):
        for method in ("median", "trimmed_mean"):
            engine = RespirationEngine(aggregation=method)
            timings = []
            for i in range(34 * 24):
                t = i / 24 + 0.005 * np.sin(i)
                out = engine.update(moving(t), FACE, t)
                if out["sampled"]:
                    timings.append(out["latency_ms"])
                if t < 20:
                    self.assertIsNone(out["rr_brpm"])
            self.assertEqual(out["state"], "VALID")
            self.assertAlmostEqual(out["rr_brpm"], 15, delta=0.5)
            self.assertLessEqual(len(out["waveform"]), 151)
            self.assertAlmostEqual(len(timings), 170, delta=1)
            print(method, out["rr_brpm"], "BrPM, median/p95 sampled ms", np.percentile(timings, [50, 95]))
            draw_respiration(np.zeros((480, 640, 3), np.uint8), out, True)

    def test_relock(self):
        e = RespirationEngine()
        box = e.update(IMAGE, FACE, 0)["bbox"]
        self.assertEqual(box, e.update(IMAGE, (102, 16, 202, 96), .2)["bbox"])
        for i in range(2, 8):
            out = e.update(IMAGE, (160, 15, 260, 95), i / 5)
            if out["reanchored"]:
                break
        self.assertTrue(out["reanchored"])
        self.assertTrue(np.isnan(out["vy"]))
        self.assertEqual(len(e.samples), 1)

    def test_dropout_and_expiry(self):
        e = RespirationEngine()
        for i in range(112):
            out = e.update(moving(i / 5), FACE, i / 5)
        self.assertEqual(out["state"], "VALID")
        out = e.update(IMAGE, None, 22.4)
        self.assertEqual((out["state"], out["status"]), ("HOLD", "NO_TORSO"))
        for i in range(113, 119):
            out = e.update(moving(i / 5), FACE, i / 5)
        self.assertEqual(out["state"], "VALID")
        for i in range(119, 184):
            out = e.update(IMAGE, None, i / 5)
        self.assertEqual((out["state"], out["status"]), ("INVALID", "STALE"))
        self.assertIsNone(out["rr_brpm"])
        self.assertIsNone(out["waveform"])
        e.reset()
        self.assertEqual(e.update(IMAGE, FACE, 0)["state"], "WARMUP")

    def test_quality(self):
        e = RespirationEngine()
        self.assertEqual(e.update(IMAGE, (100, 120, 200, 220), 0)["status"], "NO_TORSO")
        e.reset()
        self.assertEqual(e.update(IMAGE * 0, FACE, 0)["status"], "LOW_TEXTURE")
        for i in range(1, 110):
            out = e.update(IMAGE, FACE, i / 5)
        self.assertEqual(out["status"], "LOW_CONFIDENCE")
        self.assertIsNone(out["rr_brpm"])
        for i in range(110, 125):
            out = e.update(moving(i / 5, 4 * (i % 2)), FACE, i / 5)
        self.assertEqual(out["reason"], "MOTION")
        self.assertIsNone(out["waveform"])

    def test_gap_boundary(self):
        samples = [(i / 5, np.sin(i / 5), 0, 30) for i in range(130)]
        self.assertIsNotNone(filter_window(samples[:41] + samples[50:], 2))
        self.assertIsNone(filter_window(samples[:40] + samples[50:], 2))
        self.assertIsNone(filter_window(samples[::2], 2))


if __name__ == "__main__":
    unittest.main()
