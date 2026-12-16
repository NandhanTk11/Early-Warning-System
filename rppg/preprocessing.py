import cv2
import mediapipe as mp
import numpy as np


# MediaPipe 468-point Face Mesh anatomical skin patches (clockwise, non-intersecting)
# Forehead stays above eyebrows and below hairline; cheeks stay on malar tissue (avoiding eyes/mouth/beard)
FOREHEAD_LANDMARKS = (67, 109, 10, 338, 297, 299, 337, 151, 108, 69)
LEFT_CHEEK_LANDMARKS = (117, 118, 119, 100, 36, 205, 187, 123, 116)
RIGHT_CHEEK_LANDMARKS = (346, 347, 348, 329, 266, 425, 411, 352, 345)


class Preprocessor:
    """
    MediaPipe Face Mesh ROI extractor with per-patch YCbCr skin masking and
    zero-concatenation green-channel spatial averaging.

    Features:
    - Multi-face patient tracking (closest-to-previous / largest-on-init) with
      automatic re-lock after real movement (no permanent bounding-box deadlock).
    - Immediate None output on face loss or full occlusion (no stale background reads).
    - Independent per-patch occlusion dropping (forehead, left cheek, right cheek).
    - Cropped-ROI YCbCr skin segmentation (avoids full-frame color conversion).
    - Motion and missed-frame telemetry flags for downstream gating.
    """

    def __init__(
        self,
        max_num_faces=3,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        cb_range=(80, 127),
        cr_range=(133, 173),
        min_patch_pixels=40,
        min_skin_ratio=0.20,
        motion_threshold_px=15.0,
        jump_threshold_px=80.0,
        relock_frames=5,
        max_missed_frames=10,
    ):
        self.cb_min, self.cb_max = int(cb_range[0]), int(cb_range[1])
        self.cr_min, self.cr_max = int(cr_range[0]), int(cr_range[1])
        self.min_patch_pixels = int(min_patch_pixels)
        self.min_skin_ratio = float(min_skin_ratio)

        self.motion_threshold_px = float(motion_threshold_px)
        self.jump_threshold_px = float(jump_threshold_px)
        self.relock_frames = int(relock_frames)
        self.max_missed_frames = int(max_missed_frames)

        self._patch_defs = {
            "forehead": FOREHEAD_LANDMARKS,
            "left_cheek": LEFT_CHEEK_LANDMARKS,
            "right_cheek": RIGHT_CHEEK_LANDMARKS,
        }

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=int(max_num_faces),
            refine_landmarks=False,
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )

        # Tracking state
        self._prev_centroid = None
        self._jump_counter = 0
        self.missed_frames = 0

    def reset(self):
        """Resets patient lock and tracking counters."""
        self._prev_centroid = None
        self._jump_counter = 0
        self.missed_frames = 0

    def close(self):
        """Releases MediaPipe resources."""
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def _empty_result(self, high_motion=False, motion_px=0.0):
        return {
            "green_mean": None,
            "valid_pixels": 0,
            "active_patches": [],
            "missed_frames": self.missed_frames,
            "motion_px": float(motion_px),
            "high_motion": bool(high_motion),
            "bbox": None,
            "polygons": {},
        }

    @staticmethod
    def _face_bounds(landmarks, frame_w, frame_h):
        """Computes pixel bbox, centroid, and area for a detected face mesh."""
        xs = [lm.x for lm in landmarks.landmark]
        ys = [lm.y for lm in landmarks.landmark]

        x1 = max(0, int(min(xs) * frame_w))
        y1 = max(0, int(min(ys) * frame_h))
        x2 = min(frame_w, int(max(xs) * frame_w))
        y2 = min(frame_h, int(max(ys) * frame_h))

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        return (x1, y1, x2, y2), (cx, cy), area

    def _select_patient_face(self, multi_face_landmarks, frame_w, frame_h):
        """
        Selects the primary patient face instead of blindly taking index 0:
        - Initial lock: chooses the largest face in frame.
        - Tracked state: chooses the face closest to the previous centroid.
        """
        candidates = []
        for face_lms in multi_face_landmarks:
            bbox, centroid, area = self._face_bounds(face_lms, frame_w, frame_h)
            candidates.append((face_lms, bbox, centroid, area))

        if self._prev_centroid is None:
            return max(candidates, key=lambda item: item[3])

        px, py = self._prev_centroid
        return min(
            candidates,
            key=lambda item: (item[2][0] - px) ** 2 + (item[2][1] - py) ** 2,
        )

    def _extract_patch_stats(self, frame, landmarks, indices, frame_w, frame_h):
        """
        Extracts green-channel sum and valid skin pixel count for a single facial patch.
        Converts only the tight bounding crop to YCrCb and avoids array concatenation.
        """
        pts = np.empty((len(indices), 2), dtype=np.int32)
        for i, idx in enumerate(indices):
            lm = landmarks.landmark[idx]
            pts[i, 0] = np.clip(int(round(lm.x * frame_w)), 0, frame_w - 1)
            pts[i, 1] = np.clip(int(round(lm.y * frame_h)), 0, frame_h - 1)

        x1 = int(pts[:, 0].min())
        y1 = int(pts[:, 1].min())
        x2 = min(frame_w, int(pts[:, 0].max()) + 1)
        y2 = min(frame_h, int(pts[:, 1].max()) + 1)

        if (x2 - x1) < 4 or (y2 - y1) < 4:
            return 0.0, 0, pts

        roi_bgr = frame[y1:y2, x1:x2]

        # Rasterize polygon strictly within the small patch crop
        local_pts = pts - np.array([x1, y1], dtype=np.int32)
        poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [local_pts], 1)

        poly_area = int(np.count_nonzero(poly_mask))
        if poly_area < self.min_patch_pixels:
            return 0.0, 0, pts

        # OpenCV YCrCb channel order: [0]=Y, [1]=Cr, [2]=Cb
        roi_ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        cr = roi_ycrcb[:, :, 1]
        cb = roi_ycrcb[:, :, 2]

        skin_mask = (
            (poly_mask > 0)
            & (cr >= self.cr_min)
            & (cr <= self.cr_max)
            & (cb >= self.cb_min)
            & (cb <= self.cb_max)
        )

        valid_count = int(np.count_nonzero(skin_mask))
        if valid_count < self.min_patch_pixels or (valid_count / poly_area) < self.min_skin_ratio:
            return 0.0, 0, pts

        green_sum = float(roi_bgr[:, :, 1][skin_mask].sum(dtype=np.float64))
        return green_sum, valid_count, pts

    def extract_green_trace(self, frame):
        """
        Detects the primary patient face, masks valid skin pixels across forehead and
        cheeks, and computes the spatial green-channel mean without array concatenation.

        Returns
        -------
        dict
            Keys: `green_mean`, `valid_pixels`, `active_patches`, `missed_frames`,
            `motion_px`, `high_motion`, `bbox`, `polygons`.
        """
        if frame is None or frame.size == 0:
            self.missed_frames += 1
            return self._empty_result()

        frame_h, frame_w = frame.shape[:2]

        # MediaPipe expects contiguous RGB; marking non-writeable avoids an internal copy
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._face_mesh.process(rgb_frame)

        # --- No face detected: never read stale coordinates ---
        if not results.multi_face_landmarks:
            self.missed_frames += 1
            if self.missed_frames >= self.max_missed_frames:
                self._prev_centroid = None
                self._jump_counter = 0
            return self._empty_result()

        face_lms, bbox, centroid, _ = self._select_patient_face(
            results.multi_face_landmarks, frame_w, frame_h
        )

        # --- Motion tracking & re-lock gate (prevents both glitch spikes and permanent lock) ---
        motion_px = 0.0
        if self._prev_centroid is not None:
            dx = centroid[0] - self._prev_centroid[0]
            dy = centroid[1] - self._prev_centroid[1]
            motion_px = float(np.hypot(dx, dy))

            if motion_px > self.jump_threshold_px:
                self._jump_counter += 1
                if self._jump_counter < self.relock_frames:
                    self.missed_frames += 1
                    return self._empty_result(high_motion=True, motion_px=motion_px)
                # Shifted position persisted: re-lock cleanly to the new head location
                self._jump_counter = 0
            else:
                self._jump_counter = 0

        self._prev_centroid = centroid
        high_motion = motion_px > self.motion_threshold_px

        # --- Independent per-patch skin filtering & zero-copy green accumulation ---
        total_green_sum = 0.0
        total_valid_pixels = 0
        active_patches = []
        polygons = {}

        for name, indices in self._patch_defs.items():
            g_sum, count, pts = self._extract_patch_stats(
                frame, face_lms, indices, frame_w, frame_h
            )
            if count > 0:
                total_green_sum += g_sum
                total_valid_pixels += count
                active_patches.append(name)
                polygons[name] = pts

        if total_valid_pixels == 0:
            self.missed_frames += 1
            return {
                "green_mean": None,
                "valid_pixels": 0,
                "active_patches": [],
                "missed_frames": self.missed_frames,
                "motion_px": motion_px,
                "high_motion": high_motion,
                "bbox": bbox,
                "polygons": {},
            }

        self.missed_frames = 0
        return {
            "green_mean": float(total_green_sum / total_valid_pixels),
            "valid_pixels": total_valid_pixels,
            "active_patches": active_patches,
            "missed_frames": 0,
            "motion_px": motion_px,
            "high_motion": high_motion,
            "bbox": bbox,
            "polygons": polygons,
        }