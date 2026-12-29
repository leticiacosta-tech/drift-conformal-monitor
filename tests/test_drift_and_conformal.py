from fastapi.testclient import TestClient
import numpy as np
import pytest
from pydantic import ValidationError

from eval.synthetic_stream import (
    evaluate_12_window_monitoring_stream,
    run_drift_conformal_benchmark,
)
from src.api import app
from src.conformal import SplitAndAdaptiveConformal
from src.drift_metrics import (
    compute_jensen_shannon_divergence,
    compute_ks_drift,
    compute_psi,
)
from src.monitor import run_duckdb_drift_governance
from src.schemas import WindowEvaluationRequest

client = TestClient(app)


def test_psi_jsd_and_ks_statistical_identities() -> None:
    rng = np.random.default_rng(101)
    ref = rng.normal(0.0, 1.0, size=800)
    assert compute_psi(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert compute_jensen_shannon_divergence(ref, ref) == pytest.approx(0.0, abs=1e-9)

    shifted = rng.normal(10.0, 1.0, size=800)
    psi_val = compute_psi(ref, shifted)
    jsd_val = compute_jensen_shannon_divergence(ref, shifted)
    ks_stat, ks_p = compute_ks_drift(ref, shifted)

    assert psi_val > 2.0
    assert 0.85 <= jsd_val <= 1.0
    assert ks_stat > 0.95
    assert ks_p < 1e-20


def test_pydantic_window_schema_rejects_mismatched_lengths_and_invalid_alpha() -> None:
    ref_X = [[0.1, 0.2] for _ in range(25)]
    ref_res = [1.0 for _ in range(25)]
    cur_X = [[0.1, 0.2] for _ in range(12)]

    with pytest.raises(ValidationError):
        WindowEvaluationRequest(
            reference_features=ref_X,
            reference_residuals=ref_res,
            current_features=cur_X,
            y_true=[1.0] * 12,
            y_pred=[1.0] * 10,
        )

    with pytest.raises(ValidationError):
        WindowEvaluationRequest(
            reference_features=ref_X,
            reference_residuals=ref_res,
            current_features=cur_X,
            y_true=[1.0] * 12,
            y_pred=[1.0] * 12,
            target_alpha=0.85,
        )


def test_static_split_conformal_achieves_nominal_coverage_under_exchangeability() -> None:
    rng = np.random.default_rng(7)
    y_cal = rng.normal(50.0, 6.0, size=1000)
    yp_cal = np.full(1000, 50.0)

    y_test = rng.normal(50.0, 6.0, size=1000)
    yp_test = np.full(1000, 50.0)

    conf = SplitAndAdaptiveConformal(target_alpha=0.10).fit_calibration(y_cal, yp_cal)
    res = conf.evaluate_stream(y_test, yp_test)
    assert 87.0 <= res.static_coverage_pct <= 93.5


def test_adaptive_conformal_recovers_coverage_under_volatility_and_concept_shock() -> None:
    rng = np.random.default_rng(21)
    cal_res = np.abs(rng.normal(0.0, 5.0, size=600))
    conf = SplitAndAdaptiveConformal(
        target_alpha=0.10,
        gamma=0.04,
        rolling_window=120,
    ).fit_calibration_residuals(cal_res)

    yp_stream = np.full(1200, 100.0)
    yt_stream = 100.0 + 18.0 + rng.normal(0.0, 22.0, size=1200)
    res = conf.evaluate_stream(yt_stream, yp_stream)

    assert res.static_coverage_pct < 45.0
    assert 86.5 <= res.aci_coverage_pct <= 93.5


def test_duckdb_governance_distinguishes_healthy_covariate_and_concept_drift() -> None:
    rows = [
        {
            "window_id": "W-OK",
            "max_feature_psi": 0.04,
            "min_feature_ks_pvalue": 0.42,
            "mean_feature_jsd": 0.01,
            "residual_psi": 0.03,
            "residual_ks_pvalue": 0.55,
            "mean_signed_error": 0.35,
            "mae": 4.8,
            "static_coverage_pct": 90.2,
            "adaptive_coverage_pct": 90.0,
        },
        {
            "window_id": "W-COV",
            "max_feature_psi": 0.92,
            "min_feature_ks_pvalue": 1e-12,
            "mean_feature_jsd": 0.24,
            "residual_psi": 0.48,
            "residual_ks_pvalue": 1e-5,
            "mean_signed_error": -1.1,
            "mae": 14.2,
            "static_coverage_pct": 43.0,
            "adaptive_coverage_pct": 89.5,
        },
        {
            "window_id": "W-CON-BIAS",
            "max_feature_psi": 0.05,
            "min_feature_ks_pvalue": 0.38,
            "mean_feature_jsd": 0.01,
            "residual_psi": 1.45,
            "residual_ks_pvalue": 1e-20,
            "mean_signed_error": 31.0,
            "mae": 40.5,
            "static_coverage_pct": 14.0,
            "adaptive_coverage_pct": 89.8,
        },
        {
            "window_id": "W-CON-SLOPE",
            "max_feature_psi": 0.06,
            "min_feature_ks_pvalue": 0.31,
            "mean_feature_jsd": 0.02,
            "residual_psi": 1.15,
            "residual_ks_pvalue": 1e-16,
            "mean_signed_error": 0.5,
            "mae": 35.0,
            "static_coverage_pct": 18.0,
            "adaptive_coverage_pct": 89.2,
        },
    ]
    verdicts = {v.window_id: v for v in run_duckdb_drift_governance(rows)}
    assert verdicts["W-OK"].governance_status == "HEALTHY"
    assert verdicts["W-OK"].recommended_action == "NO_ACTION"
    assert verdicts["W-COV"].governance_status == "COVARIATE_VOLATILITY_ADAPT"
    assert verdicts["W-COV"].recommended_action == "WIDEN_CONFORMAL_INTERVALS"
    assert verdicts["W-CON-BIAS"].governance_status == "CONCEPT_DRIFT_RETRAIN"
    assert verdicts["W-CON-SLOPE"].governance_status == "CONCEPT_DRIFT_RETRAIN"
    assert verdicts["W-CON-SLOPE"].recommended_action == "TRIGGER_MODEL_RETRAIN"


def test_fastapi_health_and_evaluate_window_endpoints() -> None:
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    rng = np.random.default_rng(55)
    ref_X = rng.normal(0.0, 1.0, size=(200, 3)).tolist()
    ref_res = np.abs(rng.normal(0.0, 5.0, size=200)).tolist()
    cur_X = rng.normal(0.0, 1.0, size=(120, 3)).tolist()
    yp = [100.0] * 120
    yt = (130.0 + rng.normal(0.0, 8.0, size=120)).tolist()

    resp = client.post(
        "/v1/evaluate-window",
        json={
            "window_id": "WIN-API-DRIFT",
            "reference_features": ref_X,
            "reference_residuals": ref_res,
            "current_features": cur_X,
            "y_true": yt,
            "y_pred": yp,
            "target_alpha": 0.10,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["governance_status"] == "CONCEPT_DRIFT_RETRAIN"
    assert body["recommended_action"] == "TRIGGER_MODEL_RETRAIN"


def test_synthetic_12_window_stream_regime_accuracy() -> None:
    verdicts, expected, _, _ = evaluate_12_window_monitoring_stream(seed=42)
    actual = [v.governance_status for v in verdicts]
    assert actual == expected


def test_benchmark_aci_and_residual_monitor_outperform_feature_only_baseline() -> None:
    comp = run_drift_conformal_benchmark()
    bl = comp["static_feature_baseline"]
    ad = comp["adaptive_full_monitor"]

    assert 87.5 <= ad.overall_coverage_pct <= 92.5
    assert bl.overall_coverage_pct < 58.0
    assert ad.concept_drift_recall_pct == pytest.approx(100.0)
    assert bl.concept_drift_recall_pct == pytest.approx(0.0)
    assert ad.regime_classification_acc_pct == pytest.approx(100.0)
