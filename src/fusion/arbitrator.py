class ModalityArbitrator:
    """
    Hysteresis-based finite state machine arbitrating between optical rPPG (primary)
    and mechanical rBCG (fallback), with a safe HOLD_INVALID state when both fail.
    """

    WARMUP = "WARMUP"
    RPPG_PRIMARY = "RPPG_PRIMARY"
    RBCG_FALLBACK = "RBCG_FALLBACK"
    HOLD_INVALID = "HOLD_INVALID"

    def __init__(
        self,
        # rPPG degrade vs. recovery hysteresis thresholds
        rppg_degrade_snr_db=0.0,
        rppg_recover_snr_db=1.5,
        rppg_degrade_sqi=0.25,
        rppg_recover_sqi=0.35,
        # rBCG entry vs. exit SNR hysteresis (calibrated from 8-subject UBFC test)
        rbcg_enter_snr_db=-1.0,
        rbcg_exit_snr_db=-1.5,
        # Time-based dwell timers (seconds)
        degrade_dwell_s=2.0,
        recover_dwell_s=2.5,
        recover_from_hold_dwell_s=1.5,
        rbcg_drop_dwell_s=1.0,
        rbcg_recover_from_hold_s=1.0,
        # Output safety and smooth modality handoff
        hold_max_s=10.0,
        blend_seconds=1.5,
    ):
        self.rppg_degrade_snr_db = float(rppg_degrade_snr_db)
        self.rppg_recover_snr_db = float(rppg_recover_snr_db)
        self.rppg_degrade_sqi = float(rppg_degrade_sqi)
        self.rppg_recover_sqi = float(rppg_recover_sqi)

        self.rbcg_enter_snr_db = float(rbcg_enter_snr_db)
        self.rbcg_exit_snr_db = float(rbcg_exit_snr_db)

        self.degrade_dwell_s = float(degrade_dwell_s)
        self.recover_dwell_s = float(recover_dwell_s)
        self.recover_from_hold_dwell_s = float(recover_from_hold_dwell_s)
        self.rbcg_drop_dwell_s = float(rbcg_drop_dwell_s)
        self.rbcg_recover_from_hold_s = float(rbcg_recover_from_hold_s)

        self.hold_max_s = float(hold_max_s)
        self.blend_seconds = float(blend_seconds)

        self.reset()

    def reset(self):
        self.state = self.WARMUP
        self.reason = "initializing"
        self.state_entered_ts = None

        self._degrade_start_ts = None
        self._recover_start_ts = None
        self._rbcg_drop_start_ts = None
        self._rbcg_recover_start_ts = None

        self._last_good_hr = None
        self._last_good_ts = None
        self._last_displayed_hr = None

        self._blend_start_hr = None
        self._blend_start_ts = None
        self.transition_count = 0

    @staticmethod
    def _extract_rbcg_hr(rbcg_out):
        if not rbcg_out:
            return None
        for key in ("hr_kmeans", "hr_bpm", "hr", "hr_fft"):
            val = rbcg_out.get(key)
            if val is not None:
                return float(val)
        return None

    def _transition(self, new_state, now, reason):
        if new_state == self.state:
            return
        if self._last_displayed_hr is not None and new_state in (self.RPPG_PRIMARY, self.RBCG_FALLBACK):
            self._blend_start_hr = self._last_displayed_hr
            self._blend_start_ts = now
        else:
            self._blend_start_hr = None
            self._blend_start_ts = None

        self.state = new_state
        self.reason = reason
        self.state_entered_ts = now
        self.transition_count += 1

        self._degrade_start_ts = None
        self._recover_start_ts = None
        self._rbcg_drop_start_ts = None
        self._rbcg_recover_start_ts = None

    def _apply_handoff_blend(self, target_hr, now):
        if target_hr is None:
            return None
        if (
            self.blend_seconds <= 0.0
            or self._blend_start_hr is None
            or self._blend_start_ts is None
        ):
            return float(target_hr)

        elapsed = now - self._blend_start_ts
        if elapsed >= self.blend_seconds:
            self._blend_start_hr = None
            self._blend_start_ts = None
            return float(target_hr)

        w = max(0.0, min(1.0, elapsed / self.blend_seconds))
        return float((1.0 - w) * self._blend_start_hr + w * target_hr)

    def update(self, rppg_out, rbcg_out, now):
        """Evaluates both modality states and returns the arbitrated HR decision."""
        if self.state_entered_ts is None:
            self.state_entered_ts = now

        # --- Extract rPPG signals ---
        rppg_hr = rppg_out.get("hr") if rppg_out else None
        rppg_snr = float(rppg_out.get("snr_db", -20.0)) if rppg_out else -20.0
        rppg_sqi = float(rppg_out.get("sq_k", 0.0)) if rppg_out else 0.0
        rppg_has_roi = bool(rppg_out.get("has_roi", False)) if rppg_out else False
        rppg_high_motion = bool(rppg_out.get("high_motion", False)) if rppg_out else False
        rppg_needs_fb = bool(rppg_out.get("needs_fallback", True)) if rppg_out else True
        rppg_ready = (rppg_hr is not None) and rppg_has_roi

        rppg_degraded = (
            (not rppg_ready)
            or rppg_needs_fb
            or (rppg_snr < self.rppg_degrade_snr_db)
            or (rppg_sqi < self.rppg_degrade_sqi)
            or (rppg_high_motion and rppg_snr < self.rppg_recover_snr_db)
        )
        rppg_healthy = (
            rppg_ready
            and (not rppg_needs_fb)
            and (rppg_snr >= self.rppg_recover_snr_db)
            and (rppg_sqi >= self.rppg_recover_sqi)
            and (not rppg_high_motion)
        )

        # --- Extract rBCG signals ---
        rbcg_hr = self._extract_rbcg_hr(rbcg_out)
        rbcg_valid_flag = bool(rbcg_out.get("rbcg_valid", False)) if rbcg_out else False
        rbcg_snr = float(rbcg_out.get("snr_db", -20.0)) if rbcg_out else -20.0

        rbcg_usable = (
            (rbcg_hr is not None)
            and rbcg_valid_flag
            and (rbcg_snr >= self.rbcg_enter_snr_db)
        )
        rbcg_dropped = (
            (rbcg_hr is None)
            or (not rbcg_valid_flag)
            or (rbcg_snr < self.rbcg_exit_snr_db)
        )

        # --- Finite State Machine with Hysteresis Dwell Timers ---
        dwell_progress = 0.0
        dwell_label = ""

        if self.state == self.WARMUP:
            if rppg_ready and not rppg_degraded:
                self._transition(self.RPPG_PRIMARY, now, "rppg_locked")
            elif rbcg_usable:
                self._transition(self.RBCG_FALLBACK, now, "rbcg_locked_on_startup")

        elif self.state == self.RPPG_PRIMARY:
            if rppg_degraded:
                if self._degrade_start_ts is None:
                    self._degrade_start_ts = now
                elapsed = now - self._degrade_start_ts
                dwell_progress = min(1.0, elapsed / max(self.degrade_dwell_s, 1e-6))
                dwell_label = "fallback_pending"
                if elapsed >= self.degrade_dwell_s:
                    if rbcg_usable:
                        self._transition(self.RBCG_FALLBACK, now, "rppg_degraded_to_rbcg")
                    else:
                        self._transition(self.HOLD_INVALID, now, "both_modalities_degraded")
            else:
                self._degrade_start_ts = None

        elif self.state == self.RBCG_FALLBACK:
            if rppg_healthy:
                if self._recover_start_ts is None:
                    self._recover_start_ts = now
                elapsed = now - self._recover_start_ts
                dwell_progress = min(1.0, elapsed / max(self.recover_dwell_s, 1e-6))
                dwell_label = "rppg_recovering"
                if elapsed >= self.recover_dwell_s:
                    self._transition(self.RPPG_PRIMARY, now, "rppg_recovered")
            else:
                self._recover_start_ts = None

            if self.state == self.RBCG_FALLBACK:
                if rbcg_dropped:
                    if self._rbcg_drop_start_ts is None:
                        self._rbcg_drop_start_ts = now
                    elapsed = now - self._rbcg_drop_start_ts
                    if elapsed >= self.rbcg_drop_dwell_s:
                        self._transition(self.HOLD_INVALID, now, "rbcg_signal_lost")
                else:
                    self._rbcg_drop_start_ts = None

        elif self.state == self.HOLD_INVALID:
            if rppg_healthy:
                self._rbcg_recover_start_ts = None
                if self._recover_start_ts is None:
                    self._recover_start_ts = now
                elapsed = now - self._recover_start_ts
                dwell_progress = min(1.0, elapsed / max(self.recover_from_hold_dwell_s, 1e-6))
                dwell_label = "rppg_recovering"
                if elapsed >= self.recover_from_hold_dwell_s:
                    self._transition(self.RPPG_PRIMARY, now, "rppg_recovered_from_hold")
            else:
                self._recover_start_ts = None
                if rbcg_usable:
                    if self._rbcg_recover_start_ts is None:
                        self._rbcg_recover_start_ts = now
                    elapsed = now - self._rbcg_recover_start_ts
                    dwell_progress = min(1.0, elapsed / max(self.rbcg_recover_from_hold_s, 1e-6))
                    dwell_label = "rbcg_recovering"
                    if elapsed >= self.rbcg_recover_from_hold_s:
                        self._transition(self.RBCG_FALLBACK, now, "rbcg_recovered_from_hold")
                else:
                    self._rbcg_recover_start_ts = None

        # --- Resolve Arbitrated Output ---
        hr_active_raw = None
        hr_fused = None
        is_held = False
        is_stale = False
        hold_elapsed = 0.0

        if self.state == self.RPPG_PRIMARY:
            if rppg_hr is not None:
                hr_active_raw = float(rppg_hr)
                hr_fused = self._apply_handoff_blend(hr_active_raw, now)
                if not rppg_degraded:
                    self._last_good_hr = hr_fused
                    self._last_good_ts = now
            elif self._last_good_hr is not None:
                # Brief grace period during degrade dwell countdown
                hr_fused = self._last_good_hr
                is_held = True

        elif self.state == self.RBCG_FALLBACK:
            if rbcg_hr is not None:
                hr_active_raw = float(rbcg_hr)
                hr_fused = self._apply_handoff_blend(hr_active_raw, now)
                if not rbcg_dropped:
                    self._last_good_hr = hr_fused
                    self._last_good_ts = now
            elif self._last_good_hr is not None:
                hr_fused = self._last_good_hr
                is_held = True

        elif self.state == self.HOLD_INVALID:
            if self._last_good_hr is not None and self._last_good_ts is not None:
                hold_elapsed = now - self._last_good_ts
                if hold_elapsed <= self.hold_max_s:
                    hr_fused = self._last_good_hr
                    is_held = True
                else:
                    hr_fused = None
                    is_stale = True
            else:
                is_stale = True

        if hr_fused is not None:
            self._last_displayed_hr = hr_fused

        return {
            "state": self.state,
            "reason": self.reason,
            "hr_fused": hr_fused,
            "hr_active_raw": hr_active_raw,
            "is_held": is_held,
            "is_stale": is_stale,
            "hold_elapsed_s": hold_elapsed,
            "rppg_hr": rppg_hr,
            "rppg_snr_db": rppg_snr,
            "rppg_sqi": rppg_sqi,
            "rppg_degraded": rppg_degraded,
            "rbcg_hr": rbcg_hr,
            "rbcg_snr_db": rbcg_snr,
            "rbcg_usable": rbcg_usable,
            "dwell_progress": dwell_progress,
            "dwell_label": dwell_label,
            "transition_count": self.transition_count,
        }