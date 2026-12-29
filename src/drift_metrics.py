from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MultivariateDriftSummary:
    feature_psi: List[float]
    feature_ks_pvalues: List[float]
    feature_jsd: List[float]
    max_feature_psi: float
    min_feature_ks_pvalue: float
    mean_feature_jsd: float


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 8,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin boundaries."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current arrays must be non-empty.")

    if np.array_equal(ref, cur):
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 3:
        med = float(np.median(ref))
        edges = np.array([-np.inf, med, np.inf], dtype=np.float64)
    else:
        edges = edges.astype(np.float64)
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_props = np.maximum(ref_counts / float(ref.size), eps)
    cur_props = np.maximum(cur_counts / float(cur.size), eps)
    ref_props /= np.sum(ref_props)
    cur_props /= np.sum(cur_props)

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return max(0.0, psi)


def compute_jensen_shannon_divergence(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 12,
) -> float:
    """Compute bounded base-2 Jensen-Shannon Divergence in [0, 1] over empirical histograms."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current arrays must be non-empty.")

    if np.array_equal(ref, cur):
        return 0.0

    lo = min(float(np.min(ref)), float(np.min(cur)))
    hi = max(float(np.max(ref)), float(np.max(cur)))
    if abs(hi - lo) < 1e-12:
        return 0.0

    edges = np.linspace(lo - 1e-9, hi + 1e-9, n_bins + 1)
    p_counts, _ = np.histogram(ref, bins=edges)
    q_counts, _ = np.histogram(cur, bins=edges)

    p = p_counts / float(ref.size)
    q = q_counts / float(cur.size)
    m = 0.5 * (p + q)

    p_mask = p > 0
    q_mask = q > 0
    kl_pm = float(np.sum(p[p_mask] * np.log2(p[p_mask] / m[p_mask])))
    kl_qm = float(np.sum(q[q_mask] * np.log2(q[q_mask] / m[q_mask])))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def compute_ks_drift(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test returning (ks_statistic, p_value)."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    res = stats.ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def summarize_multivariate_drift(
    ref_matrix: np.ndarray,
    cur_matrix: np.ndarray,
    n_psi_bins: int = 8,
) -> MultivariateDriftSummary:
    """Compute column-wise PSI, two-sample KS p-values, and JSD across feature matrices."""
    ref_X = np.asarray(ref_matrix, dtype=np.float64)
    cur_X = np.asarray(cur_matrix, dtype=np.float64)
    if ref_X.ndim != 2 or cur_X.ndim != 2 or ref_X.shape[1] != cur_X.shape[1]:
        raise ValueError("ref_matrix and cur_matrix must be 2D with matching feature columns.")

    psi_list: List[float] = []
    ks_p_list: List[float] = []
    jsd_list: List[float] = []

    for col_j in range(ref_X.shape[1]):
        r_col = ref_X[:, col_j]
        c_col = cur_X[:, col_j]
        psi_list.append(round(compute_psi(r_col, c_col, n_bins=n_psi_bins), 4))
        _, p_val = compute_ks_drift(r_col, c_col)
        ks_p_list.append(float(p_val))
        jsd_list.append(round(compute_jensen_shannon_divergence(r_col, c_col), 4))

    return MultivariateDriftSummary(
        feature_psi=psi_list,
        feature_ks_pvalues=ks_p_list,
        feature_jsd=jsd_list,
        max_feature_psi=round(max(psi_list), 4),
        min_feature_ks_pvalue=float(min(ks_p_list)),
        mean_feature_jsd=round(float(np.mean(jsd_list)), 4),
    )
