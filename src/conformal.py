from collections import deque
from dataclasses import dataclass
from typing import Deque
import numpy as np


@dataclass(frozen=True)
class ConformalStreamResult:
    static_radius: float
    aci_radii: np.ndarray
    static_covered: np.ndarray
    aci_covered: np.ndarray
    static_coverage_pct: float
    aci_coverage_pct: float
    static_mean_width: float
    aci_mean_width: float


class SplitAndAdaptiveConformal:
    """Distribution-free Static Split Conformal vs. online Adaptive Conformal Inference (ACI)."""

    def __init__(
        self,
        target_alpha: float = 0.10,
        gamma: float = 0.04,
        rolling_window: int = 150,
    ) -> None:
        if not (0.005 <= target_alpha <= 0.50):
            raise ValueError("target_alpha must be in [0.005, 0.50].")
        self.target_alpha = target_alpha
        self.gamma = gamma
        self.rolling_window = rolling_window
        self.static_q: float = 0.0
        self.alpha_t: float = target_alpha
        self._buffer: Deque[float] = deque(maxlen=rolling_window)

    def fit_calibration_residuals(self, abs_residuals: np.ndarray) -> "SplitAndAdaptiveConformal":
        scores = np.abs(np.asarray(abs_residuals, dtype=np.float64).ravel())
        if scores.size < 10:
            raise ValueError("Calibration set requires at least 10 residuals.")

        n = scores.size
        q_level = min(np.ceil((n + 1) * (1.0 - self.target_alpha)) / float(n), 1.0)
        self.static_q = float(np.quantile(scores, q_level))
        self.alpha_t = self.target_alpha
        self._buffer = deque(scores[-self.rolling_window :].tolist(), maxlen=self.rolling_window)
        return self

    def fit_calibration(
        self,
        y_cal: np.ndarray,
        y_pred_cal: np.ndarray,
    ) -> "SplitAndAdaptiveConformal":
        residuals = np.abs(np.asarray(y_cal, dtype=np.float64) - np.asarray(y_pred_cal, dtype=np.float64))
        return self.fit_calibration_residuals(residuals)

    def _current_aci_quantile(self) -> float:
        sorted_buf = sorted(self._buffer)
        n_b = len(sorted_buf)
        if self.alpha_t <= 0.002:
            return float(sorted_buf[-1] * 2.0 + 30.0)
        if self.alpha_t >= 0.998:
            return 0.0

        level = min(max(1.0 - self.alpha_t, 0.002), 0.998)
        pos = level * (n_b - 1)
        lo = int(pos)
        hi = min(lo + 1, n_b - 1)
        frac = pos - lo
        return float(sorted_buf[lo] * (1.0 - frac) + sorted_buf[hi] * frac)

    def evaluate_stream(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> ConformalStreamResult:
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yp = np.asarray(y_pred, dtype=np.float64).ravel()
        if yt.shape != yp.shape or yt.size == 0:
            raise ValueError("y_true and y_pred must be non-empty and match in length.")
        if len(self._buffer) == 0:
            raise RuntimeError("Call fit_calibration before evaluate_stream.")

        abs_err = np.abs(yt - yp)
        static_cov = abs_err <= self.static_q

        aci_radii = np.empty(yt.size, dtype=np.float64)
        aci_cov = np.empty(yt.size, dtype=bool)

        for t in range(yt.size):
            q_t = self._current_aci_quantile()
            aci_radii[t] = q_t
            is_cov = bool(abs_err[t] <= q_t)
            aci_cov[t] = is_cov
            err_t = 0.0 if is_cov else 1.0
            self.alpha_t = self.alpha_t + self.gamma * (self.target_alpha - err_t)
            self._buffer.append(float(abs_err[t]))

        return ConformalStreamResult(
            static_radius=round(self.static_q, 4),
            aci_radii=aci_radii,
            static_covered=static_cov,
            aci_covered=aci_cov,
            static_coverage_pct=round(100.0 * float(np.mean(static_cov)), 2),
            aci_coverage_pct=round(100.0 * float(np.mean(aci_cov)), 2),
            static_mean_width=round(2.0 * self.static_q, 3),
            aci_mean_width=round(float(np.mean(2.0 * aci_radii)), 3),
        )
