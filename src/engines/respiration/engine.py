"""Independent respiratory-rate channel for seated frontal video."""
from collections import deque
from time import perf_counter

import numpy as np

from .estimator import estimate
from .optical_flow import measure, texture_score
from .roi import ChestROI
from .signal_proc import BAND, FS, filter_window


class RespirationEngine:
    def __init__(
        self,
        width_ratio=1.15,
        shift_threshold=0.20,
        aggregation="median",
        max_motion=2.2,
        min_texture=10.0,
        min_purity=0.35,
        min_rms=0.01,
        debug=False,
        fs=FS,
        band=BAND,
        window_seconds=30.0,
        min_window_seconds=20.0,
        estimate_interval=1.0,
        max_gap_seconds=2.0,
        max_frame_gap_seconds=0.45,
        hold_max_seconds=12.0,
        integrate_velocity=False,
    ):
        if aggregation not in ("median", "trimmed_mean"):
            raise ValueError("aggregation must be median or trimmed_mean")
        self.roi = ChestROI(width_ratio, shift_threshold)
        self.aggregation = aggregation
        self.max_motion = max_motion
        self.min_texture = min_texture
        self.min_purity = min_purity
        self.min_rms = min_rms
        self.debug = debug

        self.fs = float(fs)
        self.band = tuple(band)
        self.window_seconds = float(window_seconds)
        self.min_window_seconds = float(min_window_seconds)
        self.estimate_interval = float(estimate_interval)
        self.max_gap_seconds = float(max_gap_seconds)
        self.max_frame_gap_seconds = float(max_frame_gap_seconds)
        self.hold_max_seconds = float(hold_max_seconds)
        self.integrate_velocity = bool(integrate_velocity)

        self.reset()

    def reset(self):
        self.roi.reset()
        self.last_good = self.rr = self.last_call = self.next_sample = None
        self.state, self.status = "WARMUP", "WARMUP"
        self.expired = False
        self._clear_window()

    def _clear_window(self):
        self.samples = deque()
        self.prev = self.prev_ts = self.last_clean = self.last_estimate = None
        self.wave = None
        self.purity = 0.0

    def _reject(self, reason):
        self.status = reason
        if self.last_good is not None and not self.expired:
            self.state = "HOLD"
        elif reason != "WARMUP" or self.state == "INVALID":
            self.state = "INVALID"

    def _sample(self, frame, face, now, chest_box=None):
        gray, self.reanchored = self.roi.crop(frame, face, chest_box=chest_box)
        if self.reanchored:
            self._clear_window()
            self._reject("MOTION")
        elif self.last_clean is not None and now - self.last_clean > self.max_gap_seconds + 1e-8:
            self._clear_window()
            self._reject("GAP")

        texture = texture_score(gray) if gray is not None else 0.0
        motion = velocity = np.nan
        reason = None

        if gray is None:
            reason = "NO_TORSO"
        elif texture < self.min_texture:
            reason = "LOW_TEXTURE"
        else:
            # Keep previous valid frame across a single missed tick so <=0.45s gaps bridge cleanly
            previous, previous_ts = self.prev, self.prev_ts
            self.prev, self.prev_ts = gray, now
            if previous is None or now - previous_ts > self.max_frame_gap_seconds:
                reason = self.status if self.state != "VALID" else "GAP"
            else:
                dt = now - previous_ts
                if dt <= 0.0:
                    reason = "GAP"
                else:
                    dy, motion = measure(previous, gray, self.aggregation)
                    # Express displacement in pixels per nominal 1/fs interval.
                    factor = 1.0 / (self.fs * dt)
                    motion *= factor
                    if motion > self.max_motion:
                        reason = "MOTION"
                    else:
                        velocity = dy * factor

        self.samples.append((now, velocity, motion, texture))
        while self.samples and now - self.samples[0][0] > self.window_seconds + 1e-8:
            self.samples.popleft()

        if reason:
            self._reject(reason)
            return

        self.last_clean = now
        while self.samples and not np.isfinite(self.samples[0][1]):
            self.samples.popleft()

        if now - self.samples[0][0] < self.min_window_seconds - 1e-8:
            # Exit INVALID/STALE into WARMUP cleanly once valid breathing samples resume
            if self.expired:
                self.last_good = None
                self.expired = False
            self.status = "WARMUP"
            if self.last_good is None:
                self.state = "WARMUP"
            return

        if self.last_estimate is not None and now - self.last_estimate < self.estimate_interval - 1e-8:
            return
        if self.last_estimate is None or now - self.last_estimate >= self.estimate_interval + 0.2:
            self.last_estimate = now
        else:
            self.last_estimate += self.estimate_interval

        self.wave = filter_window(
            self.samples,
            max_gap=self.max_gap_seconds,
            fs=self.fs,
            band=self.band,
            integrate=self.integrate_velocity,
        )
        if self.wave is None:
            self.purity = 0.0
            self._reject("GAP")
            return

        rr, self.purity = estimate(
            self.wave,
            self.min_purity,
            self.min_rms,
            fs=self.fs,
            band=self.band,
        )
        if rr is None:
            self._reject("LOW_CONFIDENCE")
            return

        self.rr, self.last_good = rr, now
        self.expired = False
        self.state, self.status = "VALID", "OK"

    def update(self, frame, face_box, now, chest_box=None):
        start = perf_counter()
        if self.last_call is not None and now < self.last_call:
            self.reset()
        self.last_call = now
        self.reanchored = False

        step = 1.0 / self.fs
        due = self.next_sample is None or now >= self.next_sample - 1e-8
        if due:
            # Advance the phase without computing catch-up flows on a single frame.
            if self.next_sample is None or now - self.next_sample >= step:
                self.next_sample = now
            self.next_sample += step
            self._sample(frame, face_box, now, chest_box=chest_box)

        age = None if self.last_good is None else now - self.last_good
        if age is not None and age >= self.hold_max_seconds:
            self.rr = None
            self.state = "INVALID"
            self.expired = True

        status = "STALE" if self.expired else self.status
        if self.samples:
            _, vy, mag, texture = self.samples[-1]
        else:
            vy = mag = np.nan
            texture = 0.0

        active_bbox = self.roi.box if (face_box is not None or chest_box is not None) else None
        out = dict(
            state=self.state,
            status=status,
            reason=self.status,
            rr_brpm=self.rr,
            age_s=age,
            bbox=active_bbox,
            reanchored=self.reanchored,
            sampled=due,
            vy=vy,
            motion_mag=mag,
            texture_score=texture,
            purity=self.purity,
            waveform=self.wave,
        )
        out["latency_ms"] = (perf_counter() - start) * 1000
        if self.debug and due:
            print(
                f"RR t={now:.3f} {self.state}/{status} reason={self.status} "
                f"ms={out['latency_ms']:.3f} vy={vy:.4f} motion={mag:.3f} "
                f"texture={texture:.2f} purity={self.purity:.3f} relock={self.reanchored}"
            )
        return out