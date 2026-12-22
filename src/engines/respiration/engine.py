"""Independent respiratory-rate channel for seated frontal video."""
from collections import deque
from time import perf_counter

import numpy as np

from .estimator import estimate
from .optical_flow import measure, texture_score
from .roi import ChestROI
from .signal_proc import FS, filter_window


class RespirationEngine:
    def __init__(self, width_ratio=1.15, shift_threshold=0.20, aggregation="median",
                 max_motion=2.2, min_texture=10.0, min_purity=0.35, min_rms=0.01,
                 debug=False):
        if aggregation not in ("median", "trimmed_mean"):
            raise ValueError("aggregation must be median or trimmed_mean")
        self.roi = ChestROI(width_ratio, shift_threshold)
        self.aggregation = aggregation
        self.max_motion = max_motion
        self.min_texture = min_texture
        self.min_purity = min_purity
        self.min_rms = min_rms
        self.debug = debug
        self.reset()

    def reset(self):
        self.roi.reset()
        self.last_good = self.rr = self.last_call = self.next_sample = None
        self.state, self.status = "WARMUP", "WARMUP"
        self._clear_window()

    def _clear_window(self):
        self.samples = deque()
        self.prev = self.prev_ts = self.last_clean = self.last_estimate = None
        self.wave = None
        self.purity = 0.0

    def _reject(self, reason):
        self.status = reason
        if self.last_good is not None:
            self.state = "HOLD"
        elif reason != "WARMUP" or self.state == "INVALID":
            self.state = "INVALID"

    def _sample(self, frame, face, now):
        gray, self.reanchored = self.roi.crop(frame, face)
        if self.reanchored:
            self._clear_window()
            self._reject("MOTION")
        elif self.last_clean is not None and now - self.last_clean > 2.0 + 1e-8:
            self._clear_window()
            self._reject("GAP")

        texture = texture_score(gray) if gray is not None else 0.0
        previous, previous_ts = self.prev, self.prev_ts
        self.prev = self.prev_ts = None
        motion = velocity = np.nan
        reason = None
        if gray is None:
            reason = "NO_TORSO"
        elif texture < self.min_texture:
            reason = "LOW_TEXTURE"
        else:
            self.prev, self.prev_ts = gray, now
            if previous is None or now - previous_ts > 0.45:
                reason = self.status if self.state != "VALID" else "GAP"
            else:
                dy, motion = measure(previous, gray, self.aggregation)
                # Express displacement in pixels per nominal 200 ms interval.
                factor = 1 / (FS * (now - previous_ts))
                motion *= factor
                if motion > self.max_motion:
                    reason = "MOTION"
                else:
                    velocity = dy * factor

        self.samples.append((now, velocity, motion, texture))
        while self.samples and now - self.samples[0][0] > 30.0 + 1e-8:
            self.samples.popleft()
        if reason:
            self._reject(reason)
            return
        self.last_clean = now
        while not np.isfinite(self.samples[0][1]):
            self.samples.popleft()
        if now - self.samples[0][0] < 20.0 - 1e-8:
            self.status = "WARMUP"
            if self.last_good is None:
                self.state = "WARMUP"
            return
        if self.last_estimate is not None and now - self.last_estimate < 1.0 - 1e-8:
            return
        if self.last_estimate is None or now - self.last_estimate >= 1.2:
            self.last_estimate = now
        else:
            self.last_estimate += 1.0
        self.wave = filter_window(self.samples, max_gap=2.0)
        rr, self.purity = estimate(self.wave, self.min_purity, self.min_rms)
        if rr is None:
            self._reject("LOW_CONFIDENCE")
            return
        self.rr, self.last_good = rr, now
        self.state, self.status = "VALID", "OK"

    def update(self, frame, face_box, now):
        start = perf_counter()
        if self.last_call is not None and now < self.last_call:
            self.reset()
        self.last_call = now
        self.reanchored = False
        due = self.next_sample is None or now >= self.next_sample - 1e-8
        if due:
            # Advance the phase without computing catch-up flows on a single frame.
            if self.next_sample is None or now - self.next_sample >= 1 / FS:
                self.next_sample = now
            self.next_sample += 1 / FS
            self._sample(frame, face_box, now)
        age = None if self.last_good is None else now - self.last_good
        if age is not None and age >= 12.0:
            self.rr = None
            self.state = "INVALID"
        status = "STALE" if self.state == "INVALID" and age is not None else self.status
        _, vy, mag, texture = self.samples[-1]
        out = dict(state=self.state, status=status, reason=self.status, rr_brpm=self.rr,
                   age_s=age, bbox=self.roi.box if face_box is not None else None,
                   reanchored=self.reanchored, sampled=due, vy=vy, motion_mag=mag,
                   texture_score=texture, purity=self.purity, waveform=self.wave)
        out["latency_ms"] = (perf_counter() - start) * 1000
        if self.debug and due:
            print(f"RR t={now:.3f} {self.state}/{status} reason={self.status} "
                  f"ms={out['latency_ms']:.3f} vy={vy:.4f} motion={mag:.3f} "
                  f"texture={texture:.2f} purity={self.purity:.3f} relock={self.reanchored}")
        return out
