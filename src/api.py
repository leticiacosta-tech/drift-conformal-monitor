from fastapi import FastAPI

from src.monitor import evaluate_single_window
from src.schemas import WindowEvaluationRequest, WindowGovernanceVerdict

app = FastAPI(
    title="Drift & Adaptive Conformal Monitor API",
    version="1.0.0",
    description="Post-deployment covariate/concept drift diagnostics (KS, PSI, JSD) and Adaptive Conformal Inference.",
)


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "drift-conformal-monitor",
        "nominal_coverage_default": 0.90,
    }


@app.post("/v1/evaluate-window", response_model=WindowGovernanceVerdict)
def evaluate_window_endpoint(payload: WindowEvaluationRequest) -> WindowGovernanceVerdict:
    return evaluate_single_window(payload)
