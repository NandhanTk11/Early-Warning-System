from collections import deque
from itertools import islice

import cv2
import numpy as np


class KLTTracker:
    """
    Always-warm sparse KLT vertical trajectory tracker for remote Ballistocardiography (rBCG).

    Tracks high-contrast corner points inside expression-resistant forehead and nose ROIs
    using forward-backward verified pyramidal Lucas-Kanade optical flow, maintaining a
    timestamped sliding window of vertical (y) trajectories for downstream PCA/RPD analysis.

    Features:
    - Reuses MediaPipe's `face_bbox` (no redundant face detector).
    - Expression-resistant forehead + nose ROI masking (avoids eyes, mouth, and hair).
    - Forward-backward KLT verification + bbox boundary checks to reject background drift.
    - Non-destructive incremental point re-seeding (tops up lost points without wiping
      surviving 30-second trajectories).
    - Automatic sub-window fallback (`min_window_seconds` -> `window_seconds`) so rBCG
      becomes ready early and degrades gracefully during moderate head motion.
    """

    def __init__(
        self,
        window_seconds=30.0,
        min_window_seconds=10.0,
        max_points=60,
        min_points=25,
        min_pca_tracks=8,
        reseed_interval=15,
        gftt_quality=0.01,
        gftt_min_distance=5,
        gftt_block_size=5,
        lk_win_size=(15, 15),
        lk_max_level=3,
        fb_error_threshold=1.0,
        max_step_px=25.0,
        max_gap_seconds=0.5,
        bbox_margin_ratio=0.10,
    ):
        self.window_seconds = float(window_seconds)
        self.min_window_seconds = float(min_window_seconds)
        self.max_points = int(max_points)
        self.min_points = int(min_points)
        self.min_pca_tracks = int(min_pca_tracks)
        self.reseed_interval = int(reseed_interval)

        self.gftt_quality = float(gftt_quality)
        self.gftt_min_distance = int(gftt_min_distance)
        self.gftt_block_size = int(gftt_block_size)

        self.lk_params = dict(
            winSize=tuple(lk_win_size),
            maxLevel=int(lk_max_level),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.fb_error_threshold = float(fb_error_threshold)
        self.max_step_px = float(max_step_px)
        self.max_gap_seconds = float(max_gap_seconds)
        self.bbox_margin_ratio = float(bbox_margin_ratio)

        # Runtime state
        self._prev_gray = None
        self._last_bbox = None
        self._last_valid_face_ts = None
        self._seq = -1
        self._next_track_id = 0
        self._frames_since_reseed = 0

        # Synchronized global frame sequence & timestamps
        self._frame_seqs = deque()
        self._timestamps = deque()

        # Active tracks: {track_id: {"pt": (x, y), "start_seq": int, "ys": deque}}
        self._tracks = {}

    def reset(self):
        """Clears all tracked points and buffered trajectories."""
        self._prev_gray = None
        self._last_bbox = None
        self._last_valid_face_ts = None
        self._seq = -1
        self._frames_since_reseed = 0
        self._frame_seqs.clear()
        self._timestamps.clear()
        self._tracks.clear()

    @staticmethod
    def _to_gray(frame):
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _compute_roi_rects(frame_shape, face_bbox):
        """
        Computes expression-resistant forehead and nose rectangles inside `face_bbox`:
        - Forehead: middle 50% width, top 2–20% height (avoids hairline and eyebrows)
        - Nose:     middle 40% width, 35–60% height (rigid nasal bridge/tip, avoids eyes/mouth)
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = face_bbox
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w))
        y2 = max(0, min(int(y2), h))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 20 or bh < 20:
            return None

        forehead = (
            x1 + int(0.25 * bw),
            y1 + int(0.02 * bh),
            x1 + int(0.75 * bw),
            y1 + int(0.20 * bh),
        )
        nose = (
            x1 + int(0.30 * bw),
            y1 + int(0.35 * bh),
            x1 + int(0.70 * bw),
            y1 + int(0.60 * bh),
        )
        return forehead, nose

    def _build_roi_mask(self, frame_shape, face_bbox, existing_pts=None):
        """Builds a uint8 mask covering forehead and nose, excluding zones around existing points."""
        rects = self._compute_roi_rects(frame_shape, face_bbox)
        if rects is None:
            return None, None

        forehead, nose = rects
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)

        for rx1, ry1, rx2, ry2 in (forehead, nose):
            if (rx2 - rx1) >= 4 and (ry2 - ry1) >= 4:
                mask[ry1:ry2, rx1:rx2] = 255

        # Suppress circles around already-tracked points so newly seeded points don't overlap
        if existing_pts is not None and len(existing_pts) > 0:
            radius = max(3, self.gftt_min_distance)
            for px, py in existing_pts:
                cv2.circle(mask, (int(round(px)), int(round(py))), radius, 0, -1)

        return mask, rects

    def _detect_new_points(self, gray, face_bbox, max_to_add, existing_pts=None):
        if max_to_add <= 0 or face_bbox is None:
            return np.empty((0, 2), dtype=np.float32), None

        mask, rects = self._build_roi_mask(gray.shape, face_bbox, existing_pts=existing_pts)
        if mask is None or not np.any(mask):
            return np.empty((0, 2), dtype=np.float32), rects

        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=int(max_to_add),
            qualityLevel=self.gftt_quality,
            minDistance=self.gftt_min_distance,
            mask=mask,
            blockSize=self.gftt_block_size,
        )
        if corners is None:
            return np.empty((0, 2), dtype=np.float32), rects

        return corners.reshape(-1, 2).astype(np.float32), rects

    def _trim_window(self, now):
        """Drops samples older than `window_seconds` and keeps all track deques aligned."""
        while len(self._timestamps) > 2 and (now - self._timestamps[0]) > self.window_seconds:
            self._timestamps.popleft()
            self._frame_seqs.popleft()

        if not self._frame_seqs:
            return

        oldest_seq = self._frame_seqs[0]
        for track in self._tracks.values():
            while track["start_seq"] < oldest_seq and track["ys"]:
                track["ys"].popleft()
                track["start_seq"] += 1

    def _is_inside_bbox(self, pts, bbox, frame_shape):
        """Checks which points remain inside the active face bounding box (+ small margin)."""
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        margin_x = (x2 - x1) * self.bbox_margin_ratio
        margin_y = (y2 - y1) * self.bbox_margin_ratio

        min_x = max(0.0, x1 - margin_x)
        max_x = min(float(w - 1), x2 + margin_x)
        min_y = max(0.0, y1 - margin_y)
        max_y = min(float(h - 1), y2 + margin_y)

        return (
            (pts[:, 0] >= min_x)
            & (pts[:, 0] <= max_x)
            & (pts[:, 1] >= min_y)
            & (pts[:, 1] <= max_y)
        )

    def _status_dict(self, median_motion_px=0.0, roi_rects=None):
        duration = (
            float(self._timestamps[-1] - self._timestamps[0])
            if len(self._timestamps) >= 2
            else 0.0
        )
        total_frames = len(self._timestamps)
        full_span = sum(1 for tr in self._tracks.values() if len(tr["ys"]) == total_frames)

        pts = (
            np.array([tr["pt"] for tr in self._tracks.values()], dtype=np.float32)
            if self._tracks
            else np.empty((0, 2), dtype=np.float32)
        )

        # Quick readiness check without building the full matrix
        ready = False
        if len(self._tracks) >= self.min_pca_tracks and duration >= self.min_window_seconds:
            lengths = sorted((len(tr["ys"]) for tr in self._tracks.values()), reverse=True)
            nth_len = lengths[self.min_pca_tracks - 1]
            if nth_len >= 2 and (self._timestamps[-1] - self._timestamps[-nth_len]) >= self.min_window_seconds:
                ready = True

        return {
            "num_tracks": len(self._tracks),
            "full_span_tracks": full_span,
            "buffer_duration": duration,
            "ready": ready,
            "median_motion_px": float(median_motion_px),
            "points": pts,
            "roi_rects": roi_rects,
        }

    def update(self, frame, face_bbox, timestamp):
        """
        Processes one video frame, updates KLT tracks, and maintains the rolling buffer.

        Parameters
        ----------
        frame : np.ndarray
            BGR or grayscale video frame.
        face_bbox : tuple (x1, y1, x2, y2) or None
            Face bounding box from `Preprocessor` (MediaPipe Face Mesh).
        timestamp : float
            Monotonic frame timestamp in seconds.

        Returns
        -------
        dict
            Tracking telemetry (`num_tracks`, `full_span_tracks`, `buffer_duration`,
            `ready`, `median_motion_px`, `points`, `roi_rects`).
        """
        if frame is None or frame.size == 0:
            return self._status_dict()

        now = float(timestamp)
        if self._timestamps and now <= self._timestamps[-1]:
            now = self._timestamps[-1] + 1e-6

        # Handle face presence / prolonged dropout
        if face_bbox is not None:
            if (
                self._last_valid_face_ts is not None
                and (now - self._last_valid_face_ts) >= self.max_gap_seconds
            ):
                self.reset()
            self._last_bbox = face_bbox
            self._last_valid_face_ts = now
        else:
            if (
                self._last_valid_face_ts is None
                or (now - self._last_valid_face_ts) >= self.max_gap_seconds
            ):
                self.reset()
                return self._status_dict()

        active_bbox = face_bbox if face_bbox is not None else self._last_bbox
        gray = self._to_gray(frame)
        roi_rects = self._compute_roi_rects(gray.shape, active_bbox)

        # --- Case 1: Active tracking step ---
        median_motion_px = 0.0
        if self._prev_gray is not None and self._tracks:
            track_ids = list(self._tracks.keys())
            p0 = np.array(
                [self._tracks[tid]["pt"] for tid in track_ids], dtype=np.float32
            ).reshape(-1, 1, 2)

            # Forward optical flow
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, p0, None, **self.lk_params
            )

            # Backward optical flow for drift rejection
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                gray, self._prev_gray, p1, None, **self.lk_params
            )

            p0_flat = p0.reshape(-1, 2)
            p1_flat = p1.reshape(-1, 2)
            fb_err = np.linalg.norm(p0_flat - p0_back.reshape(-1, 2), axis=1)
            step_dist = np.linalg.norm(p1_flat - p0_flat, axis=1)
            in_bounds = self._is_inside_bbox(p1_flat, active_bbox, gray.shape)

            valid = (
                (st_fwd.reshape(-1) == 1)
                & (st_bwd.reshape(-1) == 1)
                & (fb_err <= self.fb_error_threshold)
                & (step_dist <= self.max_step_px)
                & in_bounds
                & np.all(np.isfinite(p1_flat), axis=1)
            )

            surviving_tracks = {}
            valid_steps = []
            for idx, is_ok in enumerate(valid):
                if is_ok:
                    tid = track_ids[idx]
                    tr = self._tracks[tid]
                    nx, ny = float(p1_flat[idx, 0]), float(p1_flat[idx, 1])
                    tr["pt"] = (nx, ny)
                    tr["ys"].append(ny)
                    surviving_tracks[tid] = tr
                    valid_steps.append(step_dist[idx])

            if surviving_tracks:
                self._tracks = surviving_tracks
                self._seq += 1
                self._frame_seqs.append(self._seq)
                self._timestamps.append(now)
                self._trim_window(now)
                median_motion_px = float(np.median(valid_steps))

                # Non-destructive incremental re-seeding to replace lost corners
                self._frames_since_reseed += 1
                need_reseed = (
                    face_bbox is not None
                    and len(self._tracks) < self.max_points
                    and (
                        len(self._tracks) < self.min_points
                        or self._frames_since_reseed >= self.reseed_interval
                    )
                )
                if need_reseed:
                    self._frames_since_reseed = 0
                    existing = [tr["pt"] for tr in self._tracks.values()]
                    new_pts, _ = self._detect_new_points(
                        gray,
                        face_bbox,
                        max_to_add=self.max_points - len(self._tracks),
                        existing_pts=existing,
                    )
                    for px, py in new_pts:
                        self._tracks[self._next_track_id] = {
                            "pt": (float(px), float(py)),
                            "start_seq": self._seq,
                            "ys": deque([float(py)]),
                        }
                        self._next_track_id += 1

                self._prev_gray = gray
                return self._status_dict(
                    median_motion_px=median_motion_px, roi_rects=roi_rects
                )
            else:
                # All tracks lost (e.g., violent shake); reset and re-seed cleanly below
                self.reset()
                self._last_bbox = active_bbox
                self._last_valid_face_ts = now

        # --- Case 2: Cold-start seed ---
        if face_bbox is None:
            return self._status_dict()

        init_pts, roi_rects = self._detect_new_points(
            gray, face_bbox, max_to_add=self.max_points
        )
        if init_pts.shape[0] == 0:
            self._prev_gray = gray
            return self._status_dict(roi_rects=roi_rects)

        self._seq = 0
        self._frame_seqs.append(self._seq)
        self._timestamps.append(now)
        self._frames_since_reseed = 0

        for px, py in init_pts:
            self._tracks[self._next_track_id] = {
                "pt": (float(px), float(py)),
                "start_seq": self._seq,
                "ys": deque([float(py)]),
            }
            self._next_track_id += 1

        self._prev_gray = gray
        return self._status_dict(median_motion_px=0.0, roi_rects=roi_rects)

    def get_window_matrix(self):
        """
        Extracts a contiguous `(timestamps, Y)` matrix of vertical trajectories for PCA.

        Prefers full-window tracks (up to `window_seconds`). If moderate motion reduced
        full-window survivors below `min_pca_tracks`, gracefully falls back to the longest
        recent sub-window (`>= min_window_seconds`) that has at least `min_pca_tracks`.

        Returns
        -------
        timestamps : np.ndarray (T,) or None
            Monotonic timestamps in seconds.
        y_matrix : np.ndarray (T, M) or None
            Vertical (y) pixel trajectories for M surviving feature points.
        """
        total_frames = len(self._timestamps)
        if total_frames < 2 or len(self._tracks) < self.min_pca_tracks:
            return None, None

        t_all = np.fromiter(self._timestamps, dtype=np.float64, count=total_frames)
        if (t_all[-1] - t_all[0]) < self.min_window_seconds:
            return None, None

        # Sort tracks longest-first
        tracks_by_len = sorted(
            self._tracks.values(), key=lambda tr: len(tr["ys"]), reverse=True
        )

        # Target length: full window if enough tracks span it, else longest common length for top N tracks
        full_count = sum(1 for tr in tracks_by_len if len(tr["ys"]) == total_frames)
        if full_count >= self.min_pca_tracks:
            target_len = total_frames
        else:
            target_len = len(tracks_by_len[self.min_pca_tracks - 1]["ys"])

        if target_len < 2:
            return None, None

        t_win = t_all[-target_len:]
        if (t_win[-1] - t_win[0]) < self.min_window_seconds:
            return None, None

        selected = [tr["ys"] for tr in tracks_by_len if len(tr["ys"]) >= target_len]
        y_matrix = np.empty((target_len, len(selected)), dtype=np.float64)

        for col, ys in enumerate(selected):
            offset = len(ys) - target_len
            y_matrix[:, col] = np.fromiter(
                islice(ys, offset, None), dtype=np.float64, count=target_len
            )

        return t_win, y_matrix