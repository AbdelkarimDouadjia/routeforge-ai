"""Fixed-horizon paired audit. Research only. No dependency on service state."""
from dataclasses import dataclass
from math import log, sqrt, isfinite
import numpy as np


@dataclass(frozen=True)
class Evidence:
    lower: float
    upper: float
    recommendation: str
    initial_missing: int
    requests: int
    responses: int
    inclusion: float
    cost: float


def audit(baseline, challenger, *, budget, rng, adjudicate, fee=0., hurdle,
          comparisons=1, alpha=.05, independent, trusted, shifted):
    """Estimate a mean difference in [0,1] scores. NaN denotes unobserved.

    One fixed look per comparison. Adjudicate takes only the sampled row IDs,
    returning two vectors with NaN for nonresponses. No missing-at-random
    assumption. Random audit selection must be independent of hidden outcomes.
    """
    b, c = (np.asarray(x, dtype=float) for x in (baseline, challenger))
    if (b.ndim != 1 or b.shape != c.shape or not len(b)
            or any(np.any((x < 0) | (x > 1)) for x in (b, c))):
        raise ValueError("Expected paired scores in [0,1] or NaN")
    if (not isinstance(budget, (int, np.integer)) or budget < 0 or comparisons < 1
            or not isinstance(comparisons, int) or not 0 < alpha < 1
            or not all(isfinite(x) and x >= 0 for x in (fee, hurdle))):
        raise ValueError("Invalid design")
    n = len(b)
    missing = np.flatnonzero(np.isnan(b) | np.isnan(c))
    m = len(missing)
    if not trusted or not independent or shifted:
        reason = "unreliable_feedback" if not trusted else "unstable_target"
        return Evidence(-1., 1., reason, m, 0, 0, 0., 0.)

    # D_i = lower_i + R_i. Each missing score contributes at most one
    # to the residual. Keep the known half of any incomplete pair.
    lower = np.nan_to_num(c) - np.nan_to_num(b, nan=1.)
    widths = np.isnan(b).astype(int) + np.isnan(c)
    low_sum = float(lower.sum())
    high_sum = low_sum + float(widths.sum())
    k = min(m, budget)
    answered = 0
    delta = alpha / comparisons
    if k:
        ids = rng.choice(missing, k, replace=False)
        rb, rc = (np.asarray(x, dtype=float) for x in adjudicate(ids.copy()))
        if any(x.shape != (k,) or np.any((x < 0) | (x > 1)) for x in (rb, rc)):
            raise ValueError("Invalid audit response")
        rb = np.where(np.isnan(b[ids]), rb, b[ids])
        rc = np.where(np.isnan(c[ids]), rc, c[ids])
        answered = int(np.sum(np.isfinite(rb) & np.isfinite(rc)))
        lo = np.nan_to_num(rc) - np.nan_to_num(rb, nan=1.) - lower[ids]
        hi = np.nan_to_num(rc, nan=1.) - np.nan_to_num(rb) - lower[ids]
        # Intersect deterministic bounds with sampling bounds on *latent*
        # residuals. Nonresponse only widens the sample interval.
        pad = 0. if k == m else widths.max() * sqrt(log(4/delta)/(2*k))
        high_sum = min(high_sum - float((widths[ids]-hi).sum()),
                       low_sum + m * (float(hi.mean()) + pad))
        low_sum += max(float(lo.sum()), m * (float(lo.mean()) - pad))

    radius = sqrt(2 * log(4/delta) / n)
    lower_ci = max(-1., low_sum/n - radius)
    upper_ci = min(1., high_sum/n + radius)
    if lower_ci > hurdle:
        decision = "favor_challenger"
    elif upper_ci < hurdle:
        decision = "retain_baseline"
    elif m and not k:
        decision = "insufficient_support"
    elif answered < k:
        decision = "unresolved_feedback"
    else:
        decision = "collect_more"
    return Evidence(lower_ci, upper_ci, decision, m, k, answered, k/m if m else 0., k*fee)
