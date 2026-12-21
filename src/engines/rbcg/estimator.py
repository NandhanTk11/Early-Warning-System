import os
import numpy as np


class RBCGEstimator:
    """
    Heart Rate estimator for remote Ballistocardiography (rBCG).

    Supports two clean, hot-swappable estimation modes:
    - `mode="kmeans"` (Lee et al., Sensors 2019): Matches the 53-bin Relative Power
      Density (RPD) vector against offline-trained k-means centroids stored in a
      lightweight `.npz` file (pure NumPy at runtime, zero scikit-learn dependency).
    - `mode="fft"` (training-free): Uses the dominant in-band FFT peak from
      `RBCGFeatureExtractor`, useful for direct A/B benchmarking or before training.

    Features:
    - Exact nearest-centroid lookup (`top_k=1`, base paper) or optional inverse-distance
      weighted smoothing (`top_k > 1`).
    - Centroid distance check to penalize confidence on out-of-distribution spectra.
    - Graceful fallback to FFT mode if no `.npz` model is loaded yet (configurable).
    """

    def __init__(
        self,
        mode="kmeans",
        model_path=None,
        min_hz=0.75,
        max_hz=2.5,
        n_bins=53,
        top_k=1,
        max_centroid_distance=0.65,
        fallback_to_fft=True,
    ):
        if mode not in ("kmeans", "fft"):
            raise ValueError(f"Unsupported mode '{mode}'. Use 'kmeans' or 'fft'.")

        self.mode = mode
        self.min_hz = float(min_hz)
        self.max_hz = float(max_hz)
        self.min_bpm = self.min_hz * 60.0
        self.max_bpm = self.max_hz * 60.0
        self.n_bins = int(n_bins)
        self.top_k = max(1, int(top_k))
        self.max_centroid_distance = float(max_centroid_distance)
        self.fallback_to_fft = bool(fallback_to_fft)

        # Loaded k-means parameters
        self.centroids = None        # shape: (K, n_bins)
        self.cluster_hrs = None      # shape: (K,)
        self.cluster_stds = None     # shape: (K,) optional spread per cluster
        self.cluster_counts = None   # shape: (K,) optional sample count per cluster
        self.model_path = None

        if model_path is not None:
            self.load_model(model_path)

    @property
    def is_model_loaded(self):
        return self.centroids is not None and self.cluster_hrs is not None

    def set_mode(self, mode):
        """Switches estimation mode at runtime between 'kmeans' and 'fft'."""
        if mode not in ("kmeans", "fft"):
            raise ValueError(f"Unsupported mode '{mode}'. Use 'kmeans' or 'fft'.")
        self.mode = mode

    def load_model(self, model_path):
        """
        Loads trained k-means centroids and cluster heart rates from an `.npz` file.

        Expected keys:
        - `centroids`: float array of shape (K, n_bins)
        - `cluster_hrs`: float array of shape (K,)
        Optional keys: `cluster_stds`, `cluster_counts`, `min_hz`, `max_hz`, `n_bins`.
        """
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"rBCG k-means model file not found: {model_path}")

        with np.load(model_path, allow_pickle=False) as data:
            if "centroids" not in data or "cluster_hrs" not in data:
                raise KeyError(
                    f"Model file {model_path} must contain 'centroids' and 'cluster_hrs'."
                )

            centroids = np.asarray(data["centroids"], dtype=np.float64)
            cluster_hrs = np.asarray(data["cluster_hrs"], dtype=np.float64)

            if centroids.ndim != 2 or cluster_hrs.ndim != 1:
                raise ValueError(
                    f"Invalid model shapes: centroids={centroids.shape}, cluster_hrs={cluster_hrs.shape}"
                )
            if centroids.shape[0] != cluster_hrs.size or centroids.shape[0] == 0:
                raise ValueError(
                    f"Mismatched cluster count: centroids={centroids.shape[0]}, cluster_hrs={cluster_hrs.size}"
                )
            if not (np.all(np.isfinite(centroids)) and np.all(np.isfinite(cluster_hrs))):
                raise ValueError("Model contains non-finite values.")

            self.centroids = centroids
            self.cluster_hrs = cluster_hrs
            self.n_bins = int(centroids.shape[1])

            if "cluster_stds" in data:
                self.cluster_stds = np.asarray(data["cluster_stds"], dtype=np.float64)
            else:
                self.cluster_stds = None

            if "cluster_counts" in data:
                self.cluster_counts = np.asarray(data["cluster_counts"], dtype=np.int64)
            else:
                self.cluster_counts = None

            if "min_hz" in data:
                self.min_hz = float(data["min_hz"])
                self.min_bpm = self.min_hz * 60.0
            if "max_hz" in data:
                self.max_hz = float(data["max_hz"])
                self.max_bpm = self.max_hz * 60.0

        self.model_path = model_path

    @staticmethod
    def save_model(
        model_path,
        centroids,
        cluster_hrs,
        cluster_stds=None,
        cluster_counts=None,
        min_hz=0.75,
        max_hz=2.5,
    ):
        """Saves trained k-means cluster arrays to a compact `.npz` artifact."""
        centroids = np.asarray(centroids, dtype=np.float64)
        cluster_hrs = np.asarray(cluster_hrs, dtype=np.float64)

        payload = {
            "centroids": centroids,
            "cluster_hrs": cluster_hrs,
            "min_hz": np.float64(min_hz),
            "max_hz": np.float64(max_hz),
            "n_bins": np.int64(centroids.shape[1]),
        }
        if cluster_stds is not None:
            payload["cluster_stds"] = np.asarray(cluster_stds, dtype=np.float64)
        if cluster_counts is not None:
            payload["cluster_counts"] = np.asarray(cluster_counts, dtype=np.int64)

        parent = os.path.dirname(os.path.abspath(model_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(model_path, **payload)

    @staticmethod
    def _empty_result(reason="no_features"):
        return {
            "hr_bpm": None,
            "hr_kmeans": None,
            "hr_fft": None,
            "active_mode": "none",
            "cluster_id": -1,
            "centroid_distance": None,
            "rbcg_valid": False,
            "confidence": 0.0,
            "snr_db": -20.0,
            "periodicity": 0.0,
            "invalid_reason": str(reason),
        }

    def _predict_kmeans(self, rpd):
        """
        Matches a normalized RPD vector to the closest trained centroid(s).
        Returns `(hr_bpm, nearest_cluster_id, nearest_distance)`.
        """
        if not self.is_model_loaded:
            return None, -1, None

        vec = np.asarray(rpd, dtype=np.float64).reshape(-1)
        if vec.size != self.n_bins or not np.all(np.isfinite(vec)):
            return None, -1, None

        vec_sum = float(np.sum(vec))
        if vec_sum <= 1e-12:
            return None, -1, None
        vec = vec / vec_sum

        # Euclidean distance from live RPD vector to every cluster centroid
        dists = np.linalg.norm(self.centroids - vec[None, :], axis=1)
        nearest_idx = int(np.argmin(dists))
        nearest_dist = float(dists[nearest_idx])

        k_use = min(self.top_k, dists.size)
        if k_use == 1 or nearest_dist <= 1e-9:
            hr = float(self.cluster_hrs[nearest_idx])
        else:
            top_indices = np.argpartition(dists, k_use - 1)[:k_use]
            top_dists = dists[top_indices]
            weights = 1.0 / np.maximum(top_dists, 1e-6)
            hr = float(np.sum(weights * self.cluster_hrs[top_indices]) / np.sum(weights))

        hr = float(np.clip(hr, self.min_bpm, self.max_bpm))
        return hr, nearest_idx, nearest_dist

    def estimate_from_rpd(
        self,
        rpd,
        fft_hr_bpm=None,
        rbcg_valid=True,
        confidence=1.0,
        snr_db=0.0,
        periodicity=0.0,
        invalid_reason=None,
    ):
        """
        Estimates HR directly from an RPD vector and optional spectral telemetry.
        Useful for both live inference and offline evaluation scripts.
        """
        hr_fft = None
        if fft_hr_bpm is not None and np.isfinite(fft_hr_bpm):
            val = float(fft_hr_bpm)
            if self.min_bpm <= val <= self.max_bpm:
                hr_fft = val

        hr_kmeans = None
        cluster_id = -1
        centroid_dist = None
        if rpd is not None and self.is_model_loaded:
            hr_kmeans, cluster_id, centroid_dist = self._predict_kmeans(rpd)

        # Select active estimate according to configured mode
        active_mode = "none"
        hr_bpm = None
        if self.mode == "kmeans":
            if hr_kmeans is not None:
                hr_bpm = hr_kmeans
                active_mode = "kmeans"
            elif self.fallback_to_fft and hr_fft is not None:
                hr_bpm = hr_fft
                active_mode = "fft"
        else:  # mode == "fft"
            if hr_fft is not None:
                hr_bpm = hr_fft
                active_mode = "fft"
            elif hr_kmeans is not None:
                hr_bpm = hr_kmeans
                active_mode = "kmeans"

        if hr_bpm is None:
            return self._empty_result(invalid_reason or "estimation_failed")

        valid_flag = bool(rbcg_valid)
        reason = invalid_reason
        conf = float(np.clip(confidence, 0.0, 1.0))

        # Penalize confidence / gate out-of-distribution RPD vectors in k-means mode
        if active_mode == "kmeans" and centroid_dist is not None and self.max_centroid_distance > 0.0:
            dist_factor = float(
                np.clip(1.0 - (centroid_dist / (2.0 * self.max_centroid_distance)), 0.2, 1.0)
            )
            conf *= dist_factor
            if centroid_dist > self.max_centroid_distance and valid_flag:
                valid_flag = False
                reason = "ood_centroid_distance"

        return {
            "hr_bpm": float(hr_bpm),
            "hr_kmeans": hr_kmeans,
            "hr_fft": hr_fft,
            "active_mode": active_mode,
            "cluster_id": int(cluster_id),
            "centroid_distance": centroid_dist,
            "rbcg_valid": valid_flag,
            "confidence": float(np.clip(conf, 0.0, 1.0)),
            "snr_db": float(snr_db),
            "periodicity": float(periodicity),
            "invalid_reason": reason,
        }

    def estimate(self, feat_result):
        """Convenience wrapper consuming the dict returned by `RBCGFeatureExtractor.extract()`."""
        if not feat_result or (
            feat_result.get("rpd") is None and feat_result.get("fft_hr_bpm") is None
        ):
            reason = feat_result.get("invalid_reason", "no_features") if feat_result else "no_features"
            return self._empty_result(reason)

        return self.estimate_from_rpd(
            rpd=feat_result.get("rpd"),
            fft_hr_bpm=feat_result.get("fft_hr_bpm"),
            rbcg_valid=feat_result.get("rbcg_valid", False),
            confidence=feat_result.get("confidence", 0.0),
            snr_db=feat_result.get("snr_db", -20.0),
            periodicity=feat_result.get("periodicity", 0.0),
            invalid_reason=feat_result.get("invalid_reason"),
        )