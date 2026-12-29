from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.conformal import SplitAndAdaptiveConformal
from src.drift_metrics import (
    compute_ks_drift,
    compute_psi,
    summarize_multivariate_drift,
)
from src.monitor import run_duckdb_drift_governance
from src.schemas import WindowGovernanceVerdict


@dataclass(frozen=True)
class DriftBenchmarkMetrics:
    system_name: str
    overall_coverage_pct: float
    volatility_regime_coverage_pct: float
    concept_drift_coverage_pct: float
    concept_drift_recall_pct: float
    regime_classification_acc_pct: float
    window_static_cov: List[float]
    window_aci_cov: List[float]


def _dgp_stable(X: np.ndarray, rng: np.random.Generator, noise_sd: float) -> np.ndarray:
    eps = rng.normal(0.0, noise_sd, size=X.shape[0])
    return (
        100.0
        + 20.0 * X[:, 0]
        - 15.0 * X[:, 1]
        + 8.0 * X[:, 2]
        + 5.0 * X[:, 0] * X[:, 1]
        + eps
    )


def _dgp_concept_break(X: np.ndarray, rng: np.random.Generator, noise_sd: float) -> np.ndarray:
    eps = rng.normal(0.0, noise_sd, size=X.shape[0])
    return (
        132.0
        - 12.0 * X[:, 0]
        + 18.0 * X[:, 1]
        + 8.0 * X[:, 2]
        - 5.0 * X[:, 0] * X[:, 1]
        + eps
    )


def evaluate_12_window_monitoring_stream(
    seed: int = 42,
) -> Tuple[List[WindowGovernanceVerdict], List[str], float, float]:
    """Simulate 12 production windows (3,600 obs) across Stable, Covariate Volatility, and Concept Drift."""
    rng = np.random.default_rng(seed)

    X_train = rng.normal(0.0, 1.0, size=(1200, 4))
    y_train = _dgp_stable(X_train, rng, noise_sd=6.0)
    model = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ols", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)

    X_cal = rng.normal(0.0, 1.0, size=(1200, 4))
    y_cal = _dgp_stable(X_cal, rng, noise_sd=6.0)
    y_pred_cal = model.predict(X_cal)
    ref_abs_residuals = np.abs(y_cal - y_pred_cal)

    n_win = 300
    X_windows: List[np.ndarray] = []
    y_windows: List[np.ndarray] = []
    expected_statuses: List[str] = []

    for w in range(12):
        if w < 4:
            Xw = rng.normal(0.0, 1.0, size=(n_win, 4))
            yw = _dgp_stable(Xw, rng, noise_sd=6.0)
            expected_statuses.append("HEALTHY")
        elif w < 8:
            Xw = rng.normal(0.0, 1.0, size=(n_win, 4))
            Xw[:, 0] = rng.normal(1.8, 1.2, size=n_win)
            Xw[:, 1] = rng.normal(-1.1, 1.15, size=n_win)
            yw = _dgp_stable(Xw, rng, noise_sd=18.0)
            expected_statuses.append("COVARIATE_VOLATILITY_ADAPT")
        else:
            Xw = rng.normal(0.0, 1.0, size=(n_win, 4))
            yw = _dgp_concept_break(Xw, rng, noise_sd=8.0)
            expected_statuses.append("CONCEPT_DRIFT_RETRAIN")

        X_windows.append(Xw)
        y_windows.append(yw)

    X_stream = np.vstack(X_windows)
    y_stream = np.concatenate(y_windows)
    y_pred_stream = model.predict(X_stream)

    conformal = SplitAndAdaptiveConformal(
        target_alpha=0.10,
        gamma=0.04,
        rolling_window=150,
    ).fit_calibration(y_cal, y_pred_cal)
    conf_res = conformal.evaluate_stream(y_stream, y_pred_stream)

    window_rows = []
    for w in range(12):
        s = w * n_win
        e = (w + 1) * n_win
        Xw = X_windows[w]
        yt_w = y_stream[s:e]
        yp_w = y_pred_stream[s:e]

        feat_summary = summarize_multivariate_drift(X_cal, Xw)
        signed_err = yt_w - yp_w
        abs_err = np.abs(signed_err)
        res_psi = compute_psi(ref_abs_residuals, abs_err)
        _, res_ks_p = compute_ks_drift(ref_abs_residuals, abs_err)

        st_cov = round(100.0 * float(np.mean(conf_res.static_covered[s:e])), 2)
        ac_cov = round(100.0 * float(np.mean(conf_res.aci_covered[s:e])), 2)

        window_rows.append(
            {
                "window_id": f"W{w + 1:02d}",
                "max_feature_psi": feat_summary.max_feature_psi,
                "min_feature_ks_pvalue": feat_summary.min_feature_ks_pvalue,
                "mean_feature_jsd": feat_summary.mean_feature_jsd,
                "residual_psi": res_psi,
                "residual_ks_pvalue": res_ks_p,
                "mean_signed_error": float(np.mean(signed_err)),
                "mae": float(np.mean(abs_err)),
                "static_coverage_pct": st_cov,
                "adaptive_coverage_pct": ac_cov,
            }
        )

    verdicts = run_duckdb_drift_governance(window_rows)
    return (
        verdicts,
        expected_statuses,
        conf_res.static_coverage_pct,
        conf_res.aci_coverage_pct,
    )


def run_drift_conformal_benchmark() -> Dict[str, DriftBenchmarkMetrics]:
    verdicts, expected, static_overall, aci_overall = evaluate_12_window_monitoring_stream(seed=42)

    st_win = [v.static_coverage_pct for v in verdicts]
    ac_win = [v.adaptive_coverage_pct for v in verdicts]

    base_preds = [
        "COVARIATE_VOLATILITY_ADAPT" if v.max_feature_psi >= 0.20 else "HEALTHY"
        for v in verdicts
    ]
    base_concept_hits = sum(
        1 for w in range(8, 12) if base_preds[w] == "CONCEPT_DRIFT_RETRAIN"
    )
    base_acc = round(
        100.0 * sum(1 for p, e in zip(base_preds, expected) if p == e) / len(expected),
        1,
    )

    full_preds = [v.governance_status for v in verdicts]
    full_concept_hits = sum(
        1 for w in range(8, 12) if full_preds[w] == "CONCEPT_DRIFT_RETRAIN"
    )
    full_acc = round(
        100.0 * sum(1 for p, e in zip(full_preds, expected) if p == e) / len(expected),
        1,
    )

    baseline = DriftBenchmarkMetrics(
        system_name="Input-Only PSI + Static Split Conformal (Baseline)",
        overall_coverage_pct=round(static_overall, 1),
        volatility_regime_coverage_pct=round(float(np.mean(st_win[4:8])), 1),
        concept_drift_coverage_pct=round(float(np.mean(st_win[8:12])), 1),
        concept_drift_recall_pct=round(100.0 * base_concept_hits / 4.0, 1),
        regime_classification_acc_pct=base_acc,
        window_static_cov=st_win,
        window_aci_cov=ac_win,
    )

    adaptive = DriftBenchmarkMetrics(
        system_name="Feature/Residual Drift + Adaptive Conformal (ACI)",
        overall_coverage_pct=round(aci_overall, 1),
        volatility_regime_coverage_pct=round(float(np.mean(ac_win[4:8])), 1),
        concept_drift_coverage_pct=round(float(np.mean(ac_win[8:12])), 1),
        concept_drift_recall_pct=round(100.0 * full_concept_hits / 4.0, 1),
        regime_classification_acc_pct=full_acc,
        window_static_cov=st_win,
        window_aci_cov=ac_win,
    )

    return {
        "static_feature_baseline": baseline,
        "adaptive_full_monitor": adaptive,
    }
