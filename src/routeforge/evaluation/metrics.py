"""Statistical evaluation, calibration, off-policy IPS/DR, and online total economics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    ci_low: float
    ci_high: float
    estimator_id: str
    n: int

    def to_dict(self) -> dict:
        return {
            "mean": round(self.mean, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "estimator_id": self.estimator_id,
            "n": self.n,
        }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ConfidenceInterval:
    """Paired bootstrap 95% CI for mean(a - b) preserving query pairing."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, "paired-bootstrap-95", 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ConfidenceInterval(
        mean=float(diff.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        estimator_id=f"paired-bootstrap-{int((1-alpha)*100)}-B{n_boot}",
        n=n,
    )


def student_t_ci(values: Sequence[float], alpha: float = 0.05) -> ConfidenceInterval:
    """Exact Student-t CI across independent random seeds (never mislabeled normal)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    if n < 2:
        return ConfidenceInterval(mean, mean, mean, f"student-t-{int((1-alpha)*100)}-df0", n)
    se = float(arr.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return ConfidenceInterval(
        mean=mean,
        ci_low=mean - t_crit * se,
        ci_high=mean + t_crit * se,
        estimator_id=f"student-t-{int((1-alpha)*100)}-df{n-1}",
        n=n,
    )


def compute_utility(
    perf: np.ndarray,
    cost: np.ndarray,
    alpha: float,
    beta: float,
    cost_scale: float,
) -> np.ndarray:
    """Composite utility: alpha * perf - beta * (cost / cost_scale)."""
    return alpha * perf - beta * (cost / cost_scale)


def calibration_metrics(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    """Compute Brier score, ECE, and reliability diagram bins for predicted quality."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.clip(np.asarray(outcomes, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_p = float(p[mask].mean())
            avg_y = float(y[mask].mean())
            ece += (cnt / n) * abs(avg_p - avg_y)
            bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "pred": round(avg_p, 4), "obs": round(avg_y, 4)})
    return {"brier_score": round(brier, 6), "ece": round(float(ece), 6), "bins": bins_out}


def risk_coverage_curve(
    uncertainties: np.ndarray,
    chosen_perf: np.ndarray,
    fallback_perf: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> List[Dict[str, float]]:
    """Selective routing risk-coverage curve: abstain/escalate highest-uncertainty requests."""
    unc = np.asarray(uncertainties, dtype=np.float64)
    cp = np.asarray(chosen_perf, dtype=np.float64)
    fp = np.asarray(fallback_perf, dtype=np.float64)
    order = np.argsort(unc)  # lowest uncertainty first
    n = len(unc)
    rows = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        keep = order[:k]
        escalate = order[k:]
        selective_acc = float(cp[keep].mean())
        hybrid_acc = float((cp[keep].sum() + fp[escalate].sum()) / n)
        rows.append(
            {
                "coverage": round(float(cov), 2),
                "n_routed": k,
                "n_escalated": n - k,
                "selective_accuracy": round(selective_acc, 5),
                "selective_error": round(1.0 - selective_acc, 5),
                "hybrid_accuracy_with_fallback": round(hybrid_acc, 5),
            }
        )
    return rows


def off_policy_sndr(
    logged_actions: np.ndarray,
    logged_propensities: np.ndarray,
    logged_rewards: np.ndarray,
    target_actions: np.ndarray,
    predicted_rewards_matrix: np.ndarray,
    observed_mask: Optional[np.ndarray] = None,
    weight_clip: float = 20.0,
    action_probabilities: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Self-Normalized Doubly Robust (SNDR) and SNIPS off-policy value evaluation.

    Explicitly reports ESS, overlap diagnostics, clipping sensitivity, and marks
    counterfactual estimation unavailable if propensities lack valid positive support.
    """
    a_log = np.asarray(logged_actions, dtype=int)
    p_log = np.asarray(logged_propensities, dtype=np.float64)
    r_log = np.asarray(logged_rewards, dtype=np.float64)
    a_tgt = np.asarray(target_actions, dtype=int)
    q_hat = np.asarray(predicted_rewards_matrix, dtype=np.float64)
    mask = np.ones(len(a_log), dtype=bool) if observed_mask is None else np.asarray(observed_mask, dtype=bool)

    if action_probabilities is None:
        return {"available": False, "reason": "target_support_unknown"}
    probs = np.asarray(action_probabilities, dtype=float)
    rows = np.arange(len(a_log))
    if (probs.shape != q_hat.shape or probs.ndim != 2 or len(probs) != len(rows)
            or not np.isfinite(probs).all() or np.any(probs < 0)
            or not np.allclose(probs.sum(axis=1), 1)
            or np.any(a_log < 0) or np.any(a_tgt < 0)
            or np.any(a_log >= probs.shape[1]) or np.any(a_tgt >= probs.shape[1])
            or not np.allclose(probs[rows, a_log], p_log, atol=0, rtol=1e-10)
            or np.any(p_log <= 0)):
        return {"available": False, "reason": "invalid_behavior_distribution"}
    unsupported = int(np.sum(probs[rows, a_tgt] <= 0))
    if unsupported:
        return {"available": False, "reason": "target_support_violation", "unsupported_rows": unsupported}
    if not mask.all() or not np.isfinite(r_log).all():
        return {"available": False, "reason": "incomplete_feedback"}
    if not np.isfinite(q_hat[rows, a_tgt]).all() or not np.isfinite(q_hat[rows, a_log]).all():
        return {"available": False, "reason": "missing_predecision_predictions"}

    valid = mask & np.isfinite(p_log) & (p_log > 0.0) & np.isfinite(r_log)
    n_valid = int(valid.sum())
    if n_valid < 10:
        return {
            "available": False,
            "reason": "insufficient_valid_propensity_observations",
            "n_observed": n_valid,
            "missing_rate": round(1.0 - n_valid / max(len(a_log), 1), 4),
        }

    a_log_v = a_log[valid]
    p_log_v = p_log[valid]
    r_log_v = r_log[valid]
    a_tgt_v = a_tgt[valid]
    q_hat_v = q_hat[valid]

    match = (a_log_v == a_tgt_v).astype(np.float64)
    raw_w = match / p_log_v
    clipped_w = np.minimum(raw_w, weight_clip)
    sum_w = float(clipped_w.sum())
    sum_w2 = float((clipped_w ** 2).sum())
    ess = (sum_w ** 2 / sum_w2) if sum_w2 > 0 else 0.0
    match_rate = float(match.mean())

    dm = q_hat_v[np.arange(n_valid), a_tgt_v]
    q_logged = q_hat_v[np.arange(n_valid), a_log_v]

    if sum_w <= 1e-9 or ess < 5.0:
        return {
            "available": False,
            "reason": "insufficient_propensity_overlap",
            "n_observed": n_valid,
            "match_rate": round(match_rate, 4),
            "ess": round(ess, 2),
            "dm_estimate": round(float(dm.mean()), 6),
        }

    snips = float(np.sum(clipped_w * r_log_v) / sum_w)
    sndr = float(dm.mean() + np.sum(clipped_w * (r_log_v - q_logged)) / sum_w)

    # Sensitivity across clipping thresholds
    clip_sens = {}
    for c in (5.0, 10.0, 20.0, 50.0):
        wc = np.minimum(raw_w, c)
        sw = float(wc.sum())
        clip_sens[f"clip_{int(c)}"] = round(float(dm.mean() + np.sum(wc * (r_log_v - q_logged)) / max(sw, 1e-9)), 6)

    return {
        "available": True,
        "n_observed": n_valid,
        "missing_rate": round(1.0 - n_valid / max(len(a_log), 1), 4),
        "match_rate": round(match_rate, 4),
        "ess": round(ess, 2),
        "ess_ratio": round(ess / n_valid, 4),
        "max_weight": round(float(raw_w.max()), 3),
        "pct_clipped": round(float((raw_w > weight_clip).mean()), 4),
        "dm_estimate": round(float(dm.mean()), 6),
        "snips_estimate": round(snips, 6),
        "sndr_estimate": round(sndr, 6),
        "raw_ess": float(raw_w.sum() ** 2 / (raw_w @ raw_w)),
        "unclipped_sndr": float(dm.mean() + raw_w @ (r_log_v - q_logged) / raw_w.sum()),
        "policy_change_authorized": False,
        "clip_sensitivity": clip_sens,
    }


def online_economics_summary(
    router_costs: np.ndarray,
    baseline_costs: np.ndarray,
    router_perf: np.ndarray,
    baseline_perf: np.ndarray,
    n_feedback_queries: int,
    judge_cost_per_feedback_usd: float = 0.001,
    upfront_warm_supervision_usd: float = 0.0,
    cpu_overhead_per_1k_usd: float = 0.0002,
    deployment_horizons: Sequence[int] = (10_000, 100_000, 1_000_000),
) -> Dict[str, object]:
    """Total online routing economics extending SaveRouter's SA-BEP / SA-CR to online loops.

    Corrects v0.1's amortization error by cleanly separating:
      1. Ongoing-feedback deployment (feedback rate p_fb continues at horizon H):
         margin_ongoing = (c_base - c_router) - p_fb * c_judge - c_cpu
         SA-BEP_ongoing = F_upfront / margin_ongoing  (None if margin_ongoing <= 0)
      2. Frozen-post-warmup deployment (feedback stops after finite calibration window).
    """
    n = max(len(router_costs), 1)
    p_fb = float(n_feedback_queries) / n
    c_router_mean = float(router_costs.mean())
    c_base_mean = float(baseline_costs.mean())
    router_cost_per_1k = c_router_mean * 1000.0
    base_cost_per_1k = c_base_mean * 1000.0
    gross_savings_per_query = c_base_mean - c_router_mean

    online_fb_cost_window = n_feedback_queries * judge_cost_per_feedback_usd
    ongoing_fb_cost_per_query = p_fb * judge_cost_per_feedback_usd
    cpu_per_query = cpu_overhead_per_1k_usd / 1000.0

    # Marginal net savings per query under ongoing continuous feedback vs frozen post-warmup
    net_savings_ongoing_per_query = gross_savings_per_query - ongoing_fb_cost_per_query - cpu_per_query
    net_savings_frozen_per_query = gross_savings_per_query - cpu_per_query

    sa_bep_ongoing = (
        float(upfront_warm_supervision_usd / net_savings_ongoing_per_query)
        if net_savings_ongoing_per_query > 0.0
        else float("inf")
    )
    sa_bep_frozen_post_window = (
        float((upfront_warm_supervision_usd + online_fb_cost_window) / net_savings_frozen_per_query)
        if net_savings_frozen_per_query > 0.0
        else float("inf")
    )

    amortized_ongoing = {}
    amortized_frozen = {}
    for H in deployment_horizons:
        base_spend_H = H * c_base_mean
        total_ongoing_H = upfront_warm_supervision_usd + H * (c_router_mean + ongoing_fb_cost_per_query + cpu_per_query)
        total_frozen_H = (upfront_warm_supervision_usd + online_fb_cost_window) + H * (c_router_mean + cpu_per_query)
        amortized_ongoing[f"H_{H}"] = {
            "sa_cr": round(float(total_ongoing_H / max(base_spend_H, 1e-12)), 4),
            "net_savings_usd": round(float(base_spend_H - total_ongoing_H), 4),
        }
        amortized_frozen[f"H_{H}"] = {
            "sa_cr": round(float(total_frozen_H / max(base_spend_H, 1e-12)), 4),
            "net_savings_usd": round(float(base_spend_H - total_frozen_H), 4),
        }

    router_success = max(float(router_perf.sum()), 1e-9)
    base_success = max(float(baseline_perf.sum()), 1e-9)

    return {
        "n_stream_queries": n,
        "observed_feedback_rate": round(p_fb, 4),
        "router_cost_per_1k_usd": round(router_cost_per_1k, 5),
        "baseline_cost_per_1k_usd": round(base_cost_per_1k, 5),
        "cost_reduction_pct": round(100.0 * gross_savings_per_query / max(c_base_mean, 1e-12), 2),
        "cost_per_successful_task_router_usd": round(float(router_costs.sum() / router_success), 6),
        "cost_per_successful_task_baseline_usd": round(float(baseline_costs.sum() / base_success), 6),
        "router_mean_quality": round(float(router_perf.mean()), 5),
        "baseline_mean_quality": round(float(baseline_perf.mean()), 5),
        "quality_delta": round(float(router_perf.mean() - baseline_perf.mean()), 5),
        "online_feedback_calls": int(n_feedback_queries),
        "judge_cost_per_feedback_usd": float(judge_cost_per_feedback_usd),
        "upfront_warm_supervision_usd": round(float(upfront_warm_supervision_usd), 4),
        "ongoing_feedback_cost_per_1k_usd": round(ongoing_fb_cost_per_query * 1000.0, 5),
        "net_savings_per_1k_ongoing_usd": round(net_savings_ongoing_per_query * 1000.0, 5),
        "net_savings_per_1k_frozen_post_window_usd": round(net_savings_frozen_per_query * 1000.0, 5),
        "sa_bep_queries_ongoing": None if not np.isfinite(sa_bep_ongoing) else round(sa_bep_ongoing, 1),
        "sa_bep_queries_frozen_post_window": None if not np.isfinite(sa_bep_frozen_post_window) else round(sa_bep_frozen_post_window, 1),
        "sa_cr_by_horizon_ongoing": amortized_ongoing,
        "sa_cr_by_horizon_frozen_post_window": amortized_frozen,
    }


def pareto_hypervolume_2d(
    points: Sequence[Tuple[float, float]],
    max_cost: float,
) -> float:
    """Compute normalized 2D hypervolume of (cost, accuracy) points wrt ref (max_cost, 0.0).

    Higher is better (area under the non-dominated upper-left step envelope divided by max_cost).
    """
    valid = [(c, q) for c, q in points if 0.0 <= c <= max_cost and q >= 0.0]
    if not valid or max_cost <= 0.0:
        return 0.0
    # Sort ascending by cost, keep monotonically increasing accuracy envelope
    valid.sort(key=lambda t: (t[0], -t[1]))
    front: List[Tuple[float, float]] = []
    best_q = -1.0
    for c, q in valid:
        if q > best_q:
            front.append((c, q))
            best_q = q
    area = 0.0
    for i, (c, q) in enumerate(front):
        c_next = front[i + 1][0] if i + 1 < len(front) else max_cost
        area += max(0.0, c_next - c) * q
    return float(area / max_cost)

