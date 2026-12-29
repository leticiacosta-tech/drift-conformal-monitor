# Post-Deployment ML Drift Governance & Adaptive Conformal Monitor (`drift-conformal-monitor`)

Containerized **post-deployment ML observability and uncertainty recalibration microservice** (**Scikit-learn** + **SciPy** + **NumPy** + **DuckDB SQL** + **FastAPI** + **Pydantic v2**) combining multivariate **KS / PSI / Jensen-Shannon drift diagnostics** with online **Adaptive Conformal Inference (ACI)** to sustain nominal prediction-interval coverage across non-stationary production regimes.

![Drift & Adaptive Conformal Benchmark](assets/drift_conformal_benchmark.png)

## Why Input-Only Drift Monitors & Static Prediction Intervals Fail in Production

- **Blindness to silent concept drift:** Input-feature PSI monitors only watch $P(X)$. When customer elasticity, pricing rules, or competitor dynamics shift $P(Y \mid X)$ while input distributions $P(X)$ remain unchanged, feature-only dashboards report green (`HEALTHY`) while model errors surge.
- **Unnecessary retraining on unbiased volatility shocks:** Promotional surges shift $P(X)$ and widen noise variance without breaking conditional expectation $\mathbb{E}[Y \mid X]$. Retraining from scratch wastes compute when adaptive interval widening suffices.
- **Coverage collapse of static Split Conformal intervals:** Standard conformal prediction guarantees $1 - \alpha$ coverage only under exchangeability; heteroscedastic shocks and regime breaks collapse empirical coverage far below the $90\%$ operational SLA.

## Three-Layer Statistical Observability Architecture

1. **Multivariate Covariate & Residual Drift Engine (`src/drift_metrics.py`):** Computes reference-quantile **Population Stability Index ($PSI$)**, two-sample **Kolmogorov-Smirnov ($KS$)** p-values, and bounded base-2 **Jensen-Shannon Divergence ($JSD \in [0, 1]$)** across both input features and model residuals.
2. **Online Adaptive Conformal Inference (`src/conformal.py`):** Implements Gibbs-Candès online miscoverage tracking ($\alpha_{t+1} = \alpha_t + \gamma (\alpha - \text{err}_t)$) over a rolling nonconformity score buffer to dynamically expand and contract prediction intervals without retraining.
3. **DuckDB SQL Governance Gate & FastAPI Service (`src/monitor.py` & `src/api.py`):** Separates `HEALTHY` (`NO_ACTION`), unbiased `COVARIATE_VOLATILITY_ADAPT` (`WIDEN_CONFORMAL_INTERVALS`), and structural `CONCEPT_DRIFT_RETRAIN` (`TRIGGER_MODEL_RETRAIN`) via `/v1/evaluate-window`.

## Benchmark Results (12 Streaming Windows, 3,600 Production Observations)

| Metric | Input-Only PSI + Static Conformal | Full Drift + Adaptive Conformal (ACI) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Stream Coverage (90.0% Nominal SLA)** | 49.5% | **90.0%** | +40.5 pp |
| **Covariate Volatility-Shock Coverage (`W05–W08`)** | 45.3% | **89.8%** | +44.5 pp |
| **Silent Concept-Drift Coverage (`W09–W12`)** | 13.5% | **90.0%** | +76.5 pp |
| **Silent Concept-Drift Detection Recall** | 0.0% | **100.0%** | +100.0 pp |
| **12-Window Governance Classification Accuracy** | 66.7% | **100.0%** | +33.3 pp |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run statistical drift, ACI coverage, DuckDB SQL governance, and FastAPI tests
python -m pytest -v

# Reproduce 12-window (3,600-obs) streaming benchmark and chart
python -m src.cli

# Launch FastAPI monitoring microservice locally
uvicorn src.api:app --reload
```
