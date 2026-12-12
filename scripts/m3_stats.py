"""Exploratory paired binary falsification study. No serving changes or M2 reruns."""
from functools import lru_cache
import json
from math import log, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import betaincinv

from routeforge.evaluation.selective import audit


# The first three worlds use exactly the same reports, baseline and audit IDs.
CASES = ("genuine_gain", "inverted_harm", "shared_error", "selective_harm",
         "refused_harm", "random_gain", "small_gain", "random_null")
CONFIG = dict(seed=372611, pairs=2000, repeats=400, budget=500, fee=.0002,
              alpha=.05, cases=CASES, evaluator="M3 paired Bernoulli fixed look",
              assignment="independent arms per pair, random audit without replacement")


@lru_cache(maxsize=16384)
def cp(s, n, tail):
    """Two one-sided binomial limits, each with the specified tail error."""
    if not 0 <= s <= n or not 0 < tail < .5:
        raise ValueError("Invalid binomial design")
    return (float(betaincinv(s, n-s+1, tail)) if s else 0.,
            float(betaincinv(s+1, n-s, 1-tail)) if s < n else 1.)


def marginal(y, alpha):
    """Unknown binary answers contribute zero to the lower count, one to upper."""
    s = int(np.nansum(y))
    return cp(s, len(y), alpha/4)[0], cp(s+int(np.isnan(y).sum()), len(y), alpha/4)[1]


def contrast(c, b):
    return c[0] - b[1], c[1] - b[0]


def generate(case, j, cfg):
    index = CASES.index(case)
    seed = [cfg["seed"], 0 if index < 3 else index, j]
    n = cfg["pairs"]
    rng = np.random.default_rng(seed)
    b = rng.binomial(1, .5, n).astype(float)
    if index < 3:
        reports = rng.binomial(1, .65, n).astype(float)
        adverse = case != "genuine_gain"
        truth = 1-reports if adverse else reports
        second = reports if case == "shared_error" else truth
        return seed, b, reports, second, -.15 if adverse else .15, None
    gain = {"selective_harm": -.15, "refused_harm": -.15, "random_gain": .15,
            "small_gain": .03, "random_null": 0.}[case]
    truth = rng.binomial(1, .5+gain, n).astype(float)
    # P(response | success), P(response | failure). Available to oracle IPW alone.
    law = (1., .1) if gain < 0 else (.25, .25)
    p = np.where(truth, *law)
    reports = np.where(rng.random(n) < p, truth, np.nan)
    second = np.where(truth, 1., np.nan) if case == "refused_harm" else truth
    return seed, b, reports, second, gain, law


def methods(seed, b, reports, second, cfg, law):
    """Yield method, interval, decision sign, requests, returns and IPW ESS."""
    def row(method, ci, asked=0, returned=0, ess=None):
        return method, ci, int(ci[0] > 0) - int(ci[1] < 0), asked, returned, ess

    alpha, k = cfg["alpha"], cfg["budget"]
    seen = np.isfinite(reports)
    d = reports[seen] - b[seen]
    yield "always_abstain", None, 0, 0, 0, None
    yield "always_retain", None, -1, 0, 0, None
    yield "naive", None, int(np.sign(d.sum())), 0, 0, None
    if len(d):
        radius = sqrt(2*log(2/alpha)/len(d))
        yield row("complete_case", (d.mean()-radius, d.mean()+radius))
    else:
        yield row("complete_case", (-1., 1.))
    base = marginal(b, alpha)
    yield row("bounds", contrast(marginal(reports, alpha), base))
    if law is not None:
        # Z = response * success is Bernoulli with mean P(success) * law[0].
        # Invert the exact limits for E[Z] to obtain the observation-IPW interval.
        z = cp(int(np.nansum(reports)), len(b), alpha/4)
        w = 1/np.where(reports[seen], *law)
        ess = float(w.sum()**2 / (w@w)) if w.size else 0.
        yield row("oracle_ipw", contrast(tuple(min(1., v/law[0]) for v in z), base), ess=ess)
    result = audit(b, reports, budget=k, rng=np.random.default_rng(seed+[1]),
                   adjudicate=lambda ids: (b[ids], second[ids]), independent=True,
                   trusted=True, shifted=False, hurdle=0., alpha=alpha, fee=cfg["fee"])
    yield row("missing_only", (result.lower, result.upper), result.requests, result.responses)
    # Ignore all ordinary challenger labels. Only sampled answers enter this estimate.
    ids = np.random.default_rng(seed+[2]).choice(len(b), k, replace=False)
    y = second[ids]
    returned = int(np.isfinite(y).sum())
    yield row("all_rows", contrast(marginal(y, alpha), base), k, returned)


def simulate(cfg):
    out = {}
    for case in cfg["cases"]:
        stats = {}
        for j in range(cfg["repeats"]):
            seed, b, reports, second, target, law = generate(case, j, cfg)
            for name, ci, sign, asks, returns, ess in methods(seed, b, reports, second, cfg, law):
                r = stats.setdefault(name, dict(favor=0, retain=0, abstain=0,
                                                covered=None, requests=0, answers=0, mean_ess=None))
                r[("abstain", "favor", "retain")[sign]] += 1
                if ci is not None:
                    r["covered"] = (r["covered"] or 0) + int(ci[0] <= target <= ci[1])
                if ess is not None:
                    r["mean_ess"] = (r["mean_ess"] or 0.) + ess/cfg["repeats"]
                r["requests"] += asks
                r["answers"] += returns
        for r in stats.values():
            r["mean_fee_usd"] = r["requests"]*cfg["fee"]/cfg["repeats"]
            r["mean_future_quality_delta"] = target*r["favor"]/cfg["repeats"]
            r["favor_mc95"] = cp(r["favor"], cfg["repeats"], .025)
        out[case] = dict(target=target, methods=stats)
    return out


def inversion_check():
    """Reconstruct only the M2 development inversion, without using its monitor."""
    count = 0
    n = 500
    for j in range(200):
        rng = np.random.default_rng([9173, 11, j])
        q = rng.uniform(.25, .75, (n, 2))
        side = rng.integers(2, size=n)
        b = rng.random(n) < q[np.arange(n), 1-side]
        c = rng.random(n) < q[np.arange(n), side]-.15
        count += int(n - c.sum() - b.sum() > sqrt(2*n*log(4/.05)))
    return count


if __name__ == "__main__":
    from m2_provenance import start, digest
    from stress_monitor import run

    config = dict(CONFIG, stress_sha256=digest(Path("scripts/stress_monitor.py")))
    finish = start(sys.argv[1], config)
    stress = run()
    if stress != json.loads(Path("results/v0.3/monitor.json").read_text()):
        raise ValueError("Stress mismatch")
    finish(dict(historical_stress=stress, dev_inversion_crossings=inversion_check(),
                comparative=simulate(CONFIG)))
