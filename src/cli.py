import argparse
from pathlib import Path
from typing import Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.synthetic_stream import DriftBenchmarkMetrics, run_drift_conformal_benchmark


def save_benchmark_chart(
    comp: Dict[str, DriftBenchmarkMetrics],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bl = comp["static_feature_baseline"]
    ad = comp["adaptive_full_monitor"]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(9.8, 7.2),
        dpi=150,
        gridspec_kw={"height_ratios": [1.08, 1.0]},
    )

    top_labels = [
        "Overall Stream\nCoverage (Target 90%)",
        "Volatility-Shock\nCoverage (W05–W08)",
        "Concept-Drift\nCoverage (W09–W12)",
        "Silent Concept-Drift\nDetection Recall",
        "12-Window Governance\nClassification Acc.",
    ]
    bl_vals = [
        bl.overall_coverage_pct,
        bl.volatility_regime_coverage_pct,
        bl.concept_drift_coverage_pct,
        bl.concept_drift_recall_pct,
        bl.regime_classification_acc_pct,
    ]
    ad_vals = [
        ad.overall_coverage_pct,
        ad.volatility_regime_coverage_pct,
        ad.concept_drift_coverage_pct,
        ad.concept_drift_recall_pct,
        ad.regime_classification_acc_pct,
    ]

    x1 = np.arange(len(top_labels))
    width = 0.34
    b1 = ax1.bar(
        x1 - width / 2,
        bl_vals,
        width=width,
        color="#EA580C",
        alpha=0.86,
        label="Input-Only PSI + Static Split Conformal (Baseline)",
    )
    b2 = ax1.bar(
        x1 + width / 2,
        ad_vals,
        width=width,
        color="#2563EB",
        alpha=0.93,
        label="Feature/Residual Drift (KS/PSI/JSD) + Adaptive Conformal (ACI)",
    )

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax1.set_title(
        "Post-Deployment ML Drift Governance & Adaptive Conformal Inference (ACI) Benchmark\n"
        "12 Streaming Production Windows (3,600 Obs): Stationary -> Covariate Volatility -> Silent Concept Drift",
        fontsize=10.7,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(top_labels, fontsize=8.7)
    ax1.set_ylabel("Score / Coverage [%]", fontsize=9.5)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(0, 132)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=True)

    win_x = np.arange(1, 13)
    win_labels = [f"W{i:02d}" for i in range(1, 13)]

    ax2.axvspan(0.5, 4.5, color="#DCFCE7", alpha=0.45, label="W01–W04: Healthy Stationary")
    ax2.axvspan(4.5, 8.5, color="#FEF3C7", alpha=0.55, label="W05–W08: Covariate + 3x Volatility")
    ax2.axvspan(8.5, 12.5, color="#FEE2E2", alpha=0.50, label="W09–W12: Silent Concept Drift")

    ax2.axhline(90.0, color="#1E293B", linestyle="--", linewidth=1.3, label="90.0% Nominal SLA")
    ax2.plot(
        win_x,
        ad.window_static_cov,
        marker="s",
        linewidth=2.1,
        color="#EA580C",
        label="Static Split Conformal Coverage",
    )
    ax2.plot(
        win_x,
        ad.window_aci_cov,
        marker="o",
        linewidth=2.3,
        color="#0F766E",
        label="Adaptive Conformal (ACI) Coverage",
    )

    ax2.set_xticks(win_x)
    ax2.set_xticklabels(win_labels, fontsize=8.8)
    ax2.set_xlim(0.5, 12.5)
    ax2.set_ylabel("Empirical Coverage [%]", fontsize=9.5)
    ax2.set_yticks([0, 20, 40, 60, 80, 90, 100])
    ax2.set_ylim(0, 118)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_readme(comp: Dict[str, DriftBenchmarkMetrics], readme_path: Path) -> None:
    fence = chr(96) * 3
    bl = comp["static_feature_baseline"]
    ad = comp["adaptive_full_monitor"]

    lines = [
        "# Post-Deployment ML Drift Governance & Adaptive Conformal Monitor (`drift-conformal-monitor`)",
        "",
        "Containerized **post-deployment ML observability and uncertainty recalibration microservice** (**Scikit-learn** + **SciPy** + **NumPy** + **DuckDB SQL** + **FastAPI** + **Pydantic v2**) combining multivariate **KS / PSI / Jensen-Shannon drift diagnostics** with online **Adaptive Conformal Inference (ACI)** to sustain nominal prediction-interval coverage across non-stationary production regimes.",
        "",
        "![Drift & Adaptive Conformal Benchmark](assets/drift_conformal_benchmark.png)",
        "",
        "## Why Input-Only Drift Monitors & Static Prediction Intervals Fail in Production",
        "",
        "- **Blindness to silent concept drift:** Input-feature PSI monitors only watch $P(X)$. When customer elasticity, pricing rules, or competitor dynamics shift $P(Y \\mid X)$ while input distributions $P(X)$ remain unchanged, feature-only dashboards report green (`HEALTHY`) while model errors surge.",
        "- **Unnecessary retraining on unbiased volatility shocks:** Promotional surges shift $P(X)$ and widen noise variance without breaking conditional expectation $\\mathbb{E}[Y \\mid X]$. Retraining from scratch wastes compute when adaptive interval widening suffices.",
        "- **Coverage collapse of static Split Conformal intervals:** Standard conformal prediction guarantees $1 - \\alpha$ coverage only under exchangeability; heteroscedastic shocks and regime breaks collapse empirical coverage far below the $90\\%$ operational SLA.",
        "",
        "## Three-Layer Statistical Observability Architecture",
        "",
        "1. **Multivariate Covariate & Residual Drift Engine (`src/drift_metrics.py`):** Computes reference-quantile **Population Stability Index ($PSI$)**, two-sample **Kolmogorov-Smirnov ($KS$)** p-values, and bounded base-2 **Jensen-Shannon Divergence ($JSD \\in [0, 1]$)** across both input features and model residuals.",
        "2. **Online Adaptive Conformal Inference (`src/conformal.py`):** Implements Gibbs-Candès online miscoverage tracking ($\\alpha_{t+1} = \\alpha_t + \\gamma (\\alpha - \\text{err}_t)$) over a rolling nonconformity score buffer to dynamically expand and contract prediction intervals without retraining.",
        "3. **DuckDB SQL Governance Gate & FastAPI Service (`src/monitor.py` & `src/api.py`):** Separates `HEALTHY` (`NO_ACTION`), unbiased `COVARIATE_VOLATILITY_ADAPT` (`WIDEN_CONFORMAL_INTERVALS`), and structural `CONCEPT_DRIFT_RETRAIN` (`TRIGGER_MODEL_RETRAIN`) via `/v1/evaluate-window`.",
        "",
        "## Benchmark Results (12 Streaming Windows, 3,600 Production Observations)",
        "",
        "| Metric | Input-Only PSI + Static Conformal | Full Drift + Adaptive Conformal (ACI) | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall Stream Coverage (90.0% Nominal SLA)** | {bl.overall_coverage_pct:.1f}% | **{ad.overall_coverage_pct:.1f}%** | {ad.overall_coverage_pct - bl.overall_coverage_pct:+.1f} pp |",
        f"| **Covariate Volatility-Shock Coverage (`W05–W08`)** | {bl.volatility_regime_coverage_pct:.1f}% | **{ad.volatility_regime_coverage_pct:.1f}%** | {ad.volatility_regime_coverage_pct - bl.volatility_regime_coverage_pct:+.1f} pp |",
        f"| **Silent Concept-Drift Coverage (`W09–W12`)** | {bl.concept_drift_coverage_pct:.1f}% | **{ad.concept_drift_coverage_pct:.1f}%** | {ad.concept_drift_coverage_pct - bl.concept_drift_coverage_pct:+.1f} pp |",
        f"| **Silent Concept-Drift Detection Recall** | {bl.concept_drift_recall_pct:.1f}% | **{ad.concept_drift_recall_pct:.1f}%** | {ad.concept_drift_recall_pct - bl.concept_drift_recall_pct:+.1f} pp |",
        f"| **12-Window Governance Classification Accuracy** | {bl.regime_classification_acc_pct:.1f}% | **{ad.regime_classification_acc_pct:.1f}%** | {ad.regime_classification_acc_pct - bl.regime_classification_acc_pct:+.1f} pp |",
        "",
        "## Quickstart",
        "",
        f"{fence}bash",
        "python -m venv .venv",
        "source .venv/bin/activate",
        "pip install -r requirements.txt",
        "",
        "# Run statistical drift, ACI coverage, DuckDB SQL governance, and FastAPI tests",
        "python -m pytest -v",
        "",
        "# Reproduce 12-window (3,600-obs) streaming benchmark and chart",
        "python -m src.cli",
        "",
        "# Launch FastAPI monitoring microservice locally",
        "uvicorn src.api:app --reload",
        f"{fence}",
        "",
    ]
    readme_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ML drift and Adaptive Conformal benchmark.")
    parser.add_argument("--write-readme", action="store_true")
    args = parser.parse_args()

    comp = run_drift_conformal_benchmark()
    save_benchmark_chart(comp, Path("assets/drift_conformal_benchmark.png"))
    if args.write_readme:
        write_readme(comp, Path("README.md"))

    for key in ("static_feature_baseline", "adaptive_full_monitor"):
        m = comp[key]
        print(
            f"{m.system_name:50s} | Cov: {m.overall_coverage_pct:5.1f}% | "
            f"VolCov: {m.volatility_regime_coverage_pct:5.1f}% | ConceptCov: {m.concept_drift_coverage_pct:5.1f}% | "
            f"ConceptRecall: {m.concept_drift_recall_pct:5.1f}% | GovAcc: {m.regime_classification_acc_pct:5.1f}%"
        )


if __name__ == "__main__":
    main()
