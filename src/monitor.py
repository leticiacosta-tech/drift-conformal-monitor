from typing import Any, Dict, List, Sequence, Tuple
import duckdb
import numpy as np

from src.conformal import SplitAndAdaptiveConformal
from src.drift_metrics import (
    compute_ks_drift,
    compute_psi,
    summarize_multivariate_drift,
)
from src.schemas import WindowEvaluationRequest, WindowGovernanceVerdict


def run_duckdb_drift_governance(
    window_rows: Sequence[Dict[str, Any]],
    feature_psi_threshold: float = 0.20,
    residual_psi_threshold: float = 0.25,
    signed_bias_threshold: float = 10.0,
) -> List[WindowGovernanceVerdict]:
    """Classify streaming monitoring windows in DuckDB SQL across covariate vs. concept drift."""
    if not window_rows:
        return []

    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE window_metrics (
            seq_idx INTEGER,
            window_id VARCHAR,
            max_feature_psi DOUBLE,
            min_feature_ks_pvalue DOUBLE,
            mean_feature_jsd DOUBLE,
            residual_psi DOUBLE,
            residual_ks_pvalue DOUBLE,
            mean_signed_error DOUBLE,
            mae DOUBLE,
            static_coverage_pct DOUBLE,
            adaptive_coverage_pct DOUBLE
        )
        """
    )

    payload: List[Tuple[Any, ...]] = [
        (
            idx,
            str(r["window_id"]),
            float(r["max_feature_psi"]),
            float(r["min_feature_ks_pvalue"]),
            float(r["mean_feature_jsd"]),
            float(r["residual_psi"]),
            float(r["residual_ks_pvalue"]),
            float(r["mean_signed_error"]),
            float(r["mae"]),
            float(r["static_coverage_pct"]),
            float(r["adaptive_coverage_pct"]),
        )
        for idx, r in enumerate(window_rows)
    ]

    batch_size = 60
    for start in range(0, len(payload), batch_size):
        chunk = payload[start : start + batch_size]
        placeholders = ", ".join(["(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"] * len(chunk))
        flat_params = [val for row in chunk for val in row]
        con.execute(f"INSERT INTO window_metrics VALUES {placeholders}", flat_params)

    audited = con.execute(
        """
        WITH classified AS (
            SELECT
                *,
                CASE
                    WHEN ABS(mean_signed_error) >= ?
                         OR (residual_psi >= ? AND max_feature_psi < ?)
                        THEN 'CONCEPT_DRIFT_RETRAIN'
                    WHEN max_feature_psi >= ? OR residual_psi >= ?
                        THEN 'COVARIATE_VOLATILITY_ADAPT'
                    ELSE 'HEALTHY'
                END AS governance_status
            FROM window_metrics
        )
        SELECT
            window_id,
            ROUND(max_feature_psi, 4),
            min_feature_ks_pvalue,
            ROUND(mean_feature_jsd, 4),
            ROUND(residual_psi, 4),
            residual_ks_pvalue,
            ROUND(mean_signed_error, 4),
            ROUND(mae, 4),
            ROUND(static_coverage_pct, 2),
            ROUND(adaptive_coverage_pct, 2),
            governance_status,
            CASE
                WHEN governance_status = 'CONCEPT_DRIFT_RETRAIN' THEN 'TRIGGER_MODEL_RETRAIN'
                WHEN governance_status = 'COVARIATE_VOLATILITY_ADAPT' THEN 'WIDEN_CONFORMAL_INTERVALS'
                ELSE 'NO_ACTION'
            END AS recommended_action
        FROM classified
        ORDER BY seq_idx
        """,
        [
            signed_bias_threshold,
            residual_psi_threshold,
            feature_psi_threshold,
            feature_psi_threshold,
            residual_psi_threshold,
        ],
    ).fetchall()
    con.close()

    return [
        WindowGovernanceVerdict(
            window_id=row[0],
            max_feature_psi=float(row[1]),
            min_feature_ks_pvalue=float(row[2]),
            mean_feature_jsd=float(row[3]),
            residual_psi=float(row[4]),
            residual_ks_pvalue=float(row[5]),
            mean_signed_error=float(row[6]),
            mae=float(row[7]),
            static_coverage_pct=float(row[8]),
            adaptive_coverage_pct=float(row[9]),
            governance_status=row[10],
            recommended_action=row[11],
        )
        for row in audited
    ]


def evaluate_single_window(req: WindowEvaluationRequest) -> WindowGovernanceVerdict:
    """Evaluate a production batch window for covariate/concept drift and conformal coverage."""
    ref_X = np.asarray(req.reference_features, dtype=np.float64)
    ref_res = np.abs(np.asarray(req.reference_residuals, dtype=np.float64))
    cur_X = np.asarray(req.current_features, dtype=np.float64)
    yt = np.asarray(req.y_true, dtype=np.float64)
    yp = np.asarray(req.y_pred, dtype=np.float64)

    feat_drift = summarize_multivariate_drift(ref_X, cur_X)
    cur_signed = yt - yp
    cur_abs = np.abs(cur_signed)

    res_psi = compute_psi(ref_res, cur_abs)
    _, res_ks_p = compute_ks_drift(ref_res, cur_abs)

    conf = SplitAndAdaptiveConformal(target_alpha=req.target_alpha).fit_calibration_residuals(ref_res)
    stream_res = conf.evaluate_stream(yt, yp)

    verdicts = run_duckdb_drift_governance(
        [
            {
                "window_id": req.window_id,
                "max_feature_psi": feat_drift.max_feature_psi,
                "min_feature_ks_pvalue": feat_drift.min_feature_ks_pvalue,
                "mean_feature_jsd": feat_drift.mean_feature_jsd,
                "residual_psi": res_psi,
                "residual_ks_pvalue": res_ks_p,
                "mean_signed_error": float(np.mean(cur_signed)),
                "mae": float(np.mean(cur_abs)),
                "static_coverage_pct": stream_res.static_coverage_pct,
                "adaptive_coverage_pct": stream_res.aci_coverage_pct,
            }
        ]
    )
    return verdicts[0]
