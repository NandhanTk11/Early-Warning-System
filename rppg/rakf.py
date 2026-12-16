import numpy as np
from collections import deque


class RAKF:
    """
    Residual-Based Adaptive Kalman Filter (RAKF) for streaming heart rate estimation.

    Features:
    - Lazy initialization from the first valid observation (no hardcoded HR deadlock).
    - Predict-only handling when measurements are missing (`z_k is None`).
    - Outlier gating with regime-shift recovery for genuine rapid HR changes.
    - Time-scaled process noise (`q_per_sec * dt`) for variable FPS or strided updates.
    - Diagnostic state output for downstream rPPG/rBCG arbitration.
    """

    def __init__(
        self,
        q_per_sec=2.,
        r0=12.0,
        beta=6.5,
        alpha=0.3,
        t_out=30.0,
        history_size=10,
        initial_p=20.0,
        p_max=100.0,
        min_init_sq=0.25,
        shift_confirm_count=5,
        shift_sq_threshold=0.35,
        shift_max_spread=15.0,
    ):
        self.q_per_sec = float(q_per_sec)
        self.R0 = float(r0)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.T_out = float(t_out)
        self.history_size = int(history_size)
        self.initial_p = float(initial_p)
        self.p_max = float(p_max)

        # Initialization & regime-shift parameters
        self.min_init_sq = float(min_init_sq)
        self.shift_confirm_count = int(shift_confirm_count)
        self.shift_sq_threshold = float(shift_sq_threshold)
        self.shift_max_spread = float(shift_max_spread)

        # Runtime state
        self.x = None
        self.P = self.initial_p
        self.z_history = deque(maxlen=self.history_size)
        self._outlier_buffer = deque(maxlen=self.shift_confirm_count)

    def reset(self):
        """Resets filter state (call after prolonged face loss or patient change)."""
        self.x = None
        self.P = self.initial_p
        self.z_history.clear()
        self._outlier_buffer.clear()

    def _make_state(
        self,
        residual=None,
        kalman_gain=0.0,
        is_outlier=False,
        regime_shift=False,
        predicted_only=False,
    ):
        return {
            "hr": None if self.x is None else float(self.x),
            "residual": None if residual is None else float(residual),
            "kalman_gain": float(kalman_gain),
            "is_outlier": bool(is_outlier),
            "regime_shift": bool(regime_shift),
            "predicted_only": bool(predicted_only),
        }

    def update(self, z_k, sq_k=0.5, dt=1.0 / 30.0):
        """
        Executes one adaptive Kalman cycle.

        Parameters
        ----------
        z_k : float or None
            Instantaneous HR observation in BPM, or None if unavailable.
        sq_k : float
            Composite Signal Quality Index in [0.0, 1.0].
        dt : float
            Elapsed time in seconds since the previous filter update.

        Returns
        -------
        dict
            State dictionary with keys:
            `hr`, `residual`, `kalman_gain`, `is_outlier`, `regime_shift`, `predicted_only`.
        """
        dt = float(np.clip(dt, 1e-3, 5.0))
        q_step = self.q_per_sec * dt
        sq_k = float(np.clip(0.0 if sq_k is None else sq_k, 0.0, 1.0))

        # --- Missing measurement: predict-only step ---
        if z_k is None or not np.isfinite(z_k):
            if self.x is not None:
                self.P = min(self.P + q_step, self.p_max)
            return self._make_state(predicted_only=True)

        z_k = float(z_k)

        # --- Lazy initialization on first valid observation ---
        if self.x is None:
            if sq_k < self.min_init_sq:
                return self._make_state(predicted_only=True)
            self.x = z_k
            self.P = self.initial_p
            self.z_history.append(z_k)
            return self._make_state(residual=0.0, kalman_gain=1.0)

        # --- Step 1: Outlier Gating with Regime-Shift Recovery ---
        is_outlier = False
        regime_shift = False
        z_median = float(np.median(self.z_history)) if self.z_history else self.x

        if abs(z_k - z_median) > self.T_out:
            is_outlier = True

            # Collect high-quality disagreeing observations to detect genuine HR shifts
            if sq_k >= self.shift_sq_threshold:
                self._outlier_buffer.append(z_k)

            # Accept shift only if N consecutive readings agree tightly on the new level
            if (
                len(self._outlier_buffer) == self.shift_confirm_count
                and (max(self._outlier_buffer) - min(self._outlier_buffer)) <= self.shift_max_spread
            ):
                shift_target = float(np.median(self._outlier_buffer))
                self.z_history.clear()
                self.z_history.extend(self._outlier_buffer)
                self._outlier_buffer.clear()

                # Inflate covariance so the filter converges rapidly to the new baseline
                self.P = max(self.P, self.initial_p)
                z_effective = shift_target
                is_outlier = False
                regime_shift = True
            else:
                # Transient spike: clamp observation without poisoning z_history
                z_effective = z_median
        else:
            self._outlier_buffer.clear()
            self.z_history.append(z_k)
            z_effective = z_k

        # --- Step 2: Prediction Phase ---
        x_prior = self.x
        P_prior = min(self.P + q_step, self.p_max)

        # --- Step 3: Innovation Residual ---
        y_tilde = z_effective - x_prior

        # --- Step 4: Residual-Based Adaptive Covariance & Kalman Gain ---
        R_adaptive = self.R0 * (1.0 + (abs(y_tilde) / self.beta))
        K_k = P_prior / (P_prior + R_adaptive)

        # --- Step 5: SQ-Weighted State Update ---
        w_k = max(self.alpha, sq_k)
        self.x = x_prior + K_k * w_k * y_tilde

        # --- Step 6: Error Covariance Update (unweighted for consistency) ---
        self.P = (1.0 - K_k) * P_prior

        return self._make_state(
            residual=y_tilde,
            kalman_gain=K_k,
            is_outlier=is_outlier,
            regime_shift=regime_shift,
            predicted_only=False,
        )