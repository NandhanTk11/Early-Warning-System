"""Face-relative initialization, with a fixed pixel rectangle until relock."""
import cv2
import numpy as np


class ChestROI:
    def __init__(self, width_ratio, shift_threshold):
        self.width_ratio = width_ratio
        self.shift_threshold = shift_threshold
        self.reset()

    def reset(self):
        self.anchor = self.smoothed = self.box = self.shape = None

    def crop(self, frame, face):
        height, width = frame.shape[:2]
        if face is None:
            return None, False
        x1, y1, x2, y2 = face
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None, False
        pose = np.array([(x1 + x2) / 2, y2, x2 - x1, y2 - y1], dtype=float)
        if self.smoothed is None or self.shape != frame.shape:
            self.smoothed = pose
        else:
            self.smoothed += 0.3 * (pose - self.smoothed)

        relock = False
        if self.anchor is not None:
            scale = np.tile(self.anchor[2:], 2)
            relock = (self.shape != frame.shape or
                      np.max(np.abs(self.smoothed - self.anchor) / scale) >= self.shift_threshold)
        if self.anchor is None or relock:
            cx, chin, fw, fh = self.smoothed
            half = self.width_ratio * fw / 2
            top = chin + 0.25 * fh
            left, right = round(cx - half), round(cx + half)
            bottom = min(height, round(top + fh))
            self.anchor = self.smoothed.copy()
            self.shape = frame.shape
            self.box = None
            if left >= 0 and right <= width and top >= 0 and bottom - top >= 0.75 * fh:
                self.box = (left, round(top), right, bottom)
        if self.box is None:
            # Retry when the chest comes back into view.
            self.anchor = None
            return None, relock
        left, top, right, bottom = self.box
        gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (120, 80), interpolation=cv2.INTER_AREA), relock
