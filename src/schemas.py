from typing import List, Literal
from pydantic import BaseModel, Field, model_validator


class WindowEvaluationRequest(BaseModel):
    window_id: str = Field(default="WIN-API-01", min_length=2, max_length=32)
    reference_features: List[List[float]] = Field(..., min_length=20)
    reference_residuals: List[float] = Field(..., min_length=20)
    current_features: List[List[float]] = Field(..., min_length=10)
    y_true: List[float] = Field(..., min_length=10)
    y_pred: List[float] = Field(..., min_length=10)
    target_alpha: float = Field(default=0.10, ge=0.01, le=0.40)

    @model_validator(mode="after")
    def validate_shapes(self) -> "WindowEvaluationRequest":
        n_cur = len(self.current_features)
        if len(self.y_true) != n_cur or len(self.y_pred) != n_cur:
            raise ValueError(
                "current_features, y_true, and y_pred must have identical sample counts."
            )
        n_cols = len(self.reference_features[0])
        if n_cols == 0:
            raise ValueError("Feature matrices must have at least 1 column.")
        if any(len(row) != n_cols for row in self.reference_features):
            raise ValueError("Inconsistent column count in reference_features.")
        if any(len(row) != n_cols for row in self.current_features):
            raise ValueError("current_features column count does not match reference_features.")
        return self


class WindowGovernanceVerdict(BaseModel):
    window_id: str
    max_feature_psi: float
    min_feature_ks_pvalue: float
    mean_feature_jsd: float
    residual_psi: float
    residual_ks_pvalue: float
    mean_signed_error: float
    mae: float
    static_coverage_pct: float
    adaptive_coverage_pct: float
    governance_status: Literal[
        "HEALTHY",
        "COVARIATE_VOLATILITY_ADAPT",
        "CONCEPT_DRIFT_RETRAIN",
    ]
    recommended_action: Literal[
        "NO_ACTION",
        "WIDEN_CONFORMAL_INTERVALS",
        "TRIGGER_MODEL_RETRAIN",
    ]
