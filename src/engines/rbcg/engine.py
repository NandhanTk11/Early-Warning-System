try:
    from .estimator import RBCGEstimator
    from .features import RBCGFeatureExtractor
    from .signal_proc import RBCGSignalProcessor
    from .tracker import KLTTracker
except ImportError:
    from estimator import RBCGEstimator
    from features import RBCGFeatureExtractor
    from signal_proc import RBCGSignalProcessor
    from tracker import KLTTracker


class RBCGEngine:
    """
    Unified always-warm rBCG engine wrapping:
        KLTTracker (every frame) -> RBCGSignalProcessor (~1 Hz)
        -> RBCGFeatureExtractor (~1 Hz) -> RBCGEstimator (~1 Hz)

    Keeps KLT tracking running continuously at camera FPS (~30 Hz) while throttling
    the heavier PCA/FFT/k-means pass to `estimate_interval` seconds (default 1.0 s),
    or running immediately when `force_estimate=True` (e.g., on rPPG SNR drop).
    """

    def __init__(
        self,
        fps=30.0,
        mode="kmeans",
        model_path=None,
        window_seconds=30.0,
        min_window_seconds=10.0,
        estimate_interval=1.0,
        min_hz=0.75,
        max_hz=2.5,
        n_bins=53,
        n_components=5,
        outlier_fraction=0.25,
        top_k=1,
        fallback_to_fft=True,
    ):
        self.estimate_interval = float(estimate_interval)

        self.tracker = KLTTracker(
            window_seconds=window_seconds,
            min_window_seconds=min_window_seconds,
        )
        self.signal_proc = RBCGSignalProcessor(
            fps=fps,
            low_hz=min_hz,
            high_hz=max_hz,
            n_components=n_components,
            outlier_fraction=outlier_fraction,
        )
        self.feature_extractor = RBCGFeatureExtractor(
            min_hz=min_hz,
            max_hz=max_hz,
            n_bins=n_bins,
            min_window_seconds=min_window_seconds,
        )
        self.estimator = RBCGEstimator(
            mode=mode,
            model_path=model_path,
            min_hz=min_hz,
            max_hz=max_hz,
            n_bins=n_bins,
            top_k=top_k,
            fallback_to_fft=fallback_to_fft,
        )

        self._last_estimate_ts = None
        self._latest_proc = None
        self._latest_features = None
        self._latest_estimate = self.estimator._empty_result("warming_up")

    def reset(self):
        """Resets tracker trajectories and cached estimates."""
        self.tracker.reset()
        self._last_estimate_ts = None
        self._latest_proc = None
        self._latest_features = None
        self._latest_estimate = self.estimator._empty_result("warming_up")

    def set_mode(self, mode):
        """Switches estimation mode between 'kmeans' and 'fft'."""
        self.estimator.set_mode(mode)

    def load_model(self, model_path):
        """Loads a trained `.npz` k-means model into the estimator."""
        self.estimator.load_model(model_path)

    def run_estimation(self):
        """
        Forces an immediate PCA -> RPD -> HR pass on the current tracker buffer.
        Returns `(proc_result, feat_result, est_result)`.
        """
        t_win, y_mat = self.tracker.get_window_matrix()
        if t_win is None or y_mat is None:
            self._latest_proc = None
            self._latest_features = None
            self._latest_estimate = self.estimator._empty_result("warming_up")
            return None, None, self._latest_estimate

        proc_res = self.signal_proc.process(t_win, y_mat)
        feat_res = self.feature_extractor.extract(proc_res)
        est_res = self.estimator.estimate(feat_res)

        self._latest_proc = proc_res
        self._latest_features = feat_res
        self._latest_estimate = est_res
        return proc_res, feat_res, est_res

    def update(self, frame, face_bbox, timestamp, force_estimate=False):
        """
        Ingests one video frame using the shared MediaPipe `face_bbox`.

        Parameters
        ----------
        frame : np.ndarray
            Current BGR or grayscale video frame.
        face_bbox : tuple (x1, y1, x2, y2) or None
            Face bounding box from shared `Preprocessor` / vision layer.
        timestamp : float
            Monotonic frame timestamp in seconds.
        force_estimate : bool
            If True, runs PCA/RPD/estimation immediately even before `estimate_interval`.

        Returns
        -------
        dict
            Combined tracking status and latest HR/validity telemetry.
        """
        now = float(timestamp)
        track_status = self.tracker.update(frame, face_bbox, now)

        updated_this_frame = False
        if not track_status["ready"]:
            self._last_estimate_ts = None
            self._latest_proc = None
            self._latest_features = None
            self._latest_estimate = self.estimator._empty_result("warming_up")
        else:
            due = (
                force_estimate
                or self._last_estimate_ts is None
                or (now - self._last_estimate_ts) >= self.estimate_interval
            )
            if due:
                self.run_estimation()
                self._last_estimate_ts = now
                updated_this_frame = True

        est = self._latest_estimate
        feat = self._latest_features
        proc = self._latest_proc

        return {
            "hr_bpm": est["hr_bpm"],
            "hr_kmeans": est["hr_kmeans"],
            "hr_fft": est["hr_fft"],
            "active_mode": est["active_mode"],
            "rbcg_valid": est["rbcg_valid"],
            "confidence": est["confidence"],
            "snr_db": est["snr_db"],
            "periodicity": est["periodicity"],
            "cluster_id": est["cluster_id"],
            "centroid_distance": est["centroid_distance"],
            "invalid_reason": est["invalid_reason"],
            "ready": track_status["ready"],
            "updated_this_frame": updated_this_frame,
            "num_tracks": track_status["num_tracks"],
            "full_span_tracks": track_status["full_span_tracks"],
            "buffer_duration": track_status["buffer_duration"],
            "median_motion_px": track_status["median_motion_px"],
            "motion_rms": proc["motion_rms"] if proc is not None else 0.0,
            "rpd": feat["rpd"] if feat is not None else None,
            "points": track_status["points"],
            "roi_rects": track_status["roi_rects"],
        }