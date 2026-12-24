"""Face-relative (or external Pose) chest ROI with fixed pixel anchor until relock."""
import cv2
import numpy as np


class ChestROI:
    def __init__(self, width_ratio, shift_threshold):
        self.width_ratio = width_ratio
        self.shift_threshold = shift_threshold
        self.reset()

    def reset(self):
        self.anchor = self.smoothed = self.box = self.shape = None

    def crop(self, frame, face, chest_box=None):
        height, width = frame.shape[:2]

        if chest_box is not None:
            x1, y1, x2, y2 = chest_box
            if x2 - x1 < 20 or y2 - y1 < 20:
                return None, False
            pose = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)
            from_pose = True
        else:
            if face is None:
                return None, False
            x1, y1, x2, y2 = face
            if x2 - x1 < 20 or y2 - y1 < 20:
                return None, False
            # Track face center instead of chin so talking/jaw motion causes fewer false relocks
            pose = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)
            from_pose = False

        if self.smoothed is None or self.shape != frame.shape:
            self.smoothed = pose
        else:
            self.smoothed += 0.3 * (pose - self.smoothed)

        relock = False
        if self.anchor is not None:
            scale = np.tile(self.anchor[2:], 2)
            relock = (
                self.shape != frame.shape
                or np.max(np.abs(self.smoothed - self.anchor) / scale) >= self.shift_threshold
            )

        if self.anchor is None or relock:
            cx, cy, bw, bh = self.smoothed
            if from_pose:
                half_w = bw / 2
                half_h = bh / 2
                left = max(0, round(cx - half_w))
                right = min(width, round(cx + half_w))
                top = max(0, round(cy - half_h))
                bottom = min(height, round(cy + half_h))
                min_w = 0.75 * bw
                min_h = 0.75 * bh
            else:
                chin = cy + 0.5 * bh
                half_w = self.width_ratio * bw / 2
                # Start slightly higher below the chin to include collar/neckline edges
                top = round(chin + 0.15 * bh)
                left = max(0, round(cx - half_w))
                right = min(width, round(cx + half_w))
                bottom = min(height, round(top + bh))
                min_w = 0.75 * (self.width_ratio * bw)
                min_h = 0.75 * bh

            self.anchor = self.smoothed.copy()
            self.shape = frame.shape
            self.box = None
            if (
                top >= 0
                and right > left
                and bottom > top
                and (right - left) >= max(20, min_w)
                and (bottom - top) >= max(20, min_h)
            ):
                self.box = (left, top, right, bottom)

        if self.box is None:
            # Retry when the chest comes back into view.
            self.anchor = None
            return None, relock

        left, top, right, bottom = self.box
        gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (120, 80), interpolation=cv2.INTER_AREA), relock