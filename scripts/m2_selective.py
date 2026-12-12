"""Evaluate the fixed-look audit on independent pairs. No serving changes."""
import json
from collections import Counter
import sys
import numpy as np
from scipy.stats import beta
from m2_provenance import start, digest, Path, git
from routeforge.evaluation.selective import audit

CASES = ("complete_gain","complete_harm","random_gain","context_gain","policy_null",
         "selective_harm","selective_gain","zero_support","delay_null","bad_audit",
         "corrupt","hidden_corruption","reversal","combined")
DEV = dict(seed=9173, repeats=200, pairs=500, cases=CASES,
           budgets=[0,.01,.05,.1,.25,.5,1.], comparisons=1, evaluator="fixed horizon development")
LOCK = dict(seed=1750219, repeats=500, pairs=2000,
            cases=["selective_harm","random_gain","policy_null","bad_audit"],
            budgets=[.25], comparisons=4, evaluator="registered synthetic stress only")


def generate(case, n, rng):
    # Independent requests with random within-pair order. Oracle outcomes
    # are kept outside the decision routine.
    q = rng.uniform(.25,.75,(n,2))
    t = np.arange(n)
    side = rng.integers(2, size=n)
    x = q[t,side]
    effect = np.full(n, .15 if case.endswith("gain") else
                     (0. if case.endswith("null") else -.15))
    if case in ("reversal","combined"):
        effect[:n//2] = .15
    b = (rng.random(n) < q[t,1-side]).astype(float)
    c = (rng.random(n) < x + effect).astype(float)
    p = np.ones(n)
    pb = 1.
    if case == "random_gain":
        p[:] = .25
    if case == "context_gain":
        p = np.where(x < .5,.9,.1)
    if case == "policy_null":
        pb, p[:] = .9,.2
    if case in ("selective_harm","bad_audit"):
        p = np.where(c,1.,.1)
    if case == "selective_gain":
        p = np.where(c,.1,1.)
    if case == "zero_support":
        p = (x > .5).astype(float)
    if case == "delay_null":
        p = (t + (1-c)*int(.4*n) < n).astype(float)
    if case == "combined":
        p = np.where(c, .9, .1)*(t < .85*n)
        c *= np.where(t < n//2, 1., .8)
    visible_c = 1-c if case in ("corrupt","hidden_corruption") else c
    rb = np.where(rng.random(n)<pb, b, np.nan)
    rc = np.where(rng.random(n)<p, visible_c, np.nan)
    def adjudicate(ids):
        # A second, costly evaluation channel may itself be selective.
        return b[ids], np.where((case=="bad_audit") & (c[ids]==0), np.nan, c[ids])
    target = float(effect.mean()) if case != "combined" else -.035
    return rb, rc, adjudicate, target, float((c-b).mean()), p


def interval(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def evaluate(config):
    n, reps = config["pairs"], config["repeats"]
    results = {}
    for case in config["cases"]:
        buckets = {str(r):[] for r in config["budgets"]}
        diagnostics = []
        for j in range(reps):
            seed = [config["seed"],CASES.index(case),j]
            b,c,read,target,full,p = generate(case,n,np.random.default_rng(seed))
            visible = np.isfinite(b+c)
            raw = float(np.mean((c-b)[visible])) if visible.any() else None
            # Oracle observation law is a simulation-only check. No division at zero.
            ipw = None
            if (p>0).all() and np.isfinite(b).all() and "corrupt" not in case:
                ipw = float(np.mean(np.nan_to_num(c)/p - b))
            diagnostics.append((full,raw,visible.mean(),ipw))
            for rate in config["budgets"]:
                result = audit(b,c,budget=round(rate*n),rng=np.random.default_rng(seed+[71]),
                               adjudicate=read,fee=.0002,comparisons=config["comparisons"],
                               independent=True,hurdle=0.,trusted=case!="corrupt",shifted=case in ("combined","reversal"))
                buckets[str(rate)].append(result)
        def mean(values):
            valid = [x for x in values if x is not None]
            return float(np.mean(valid)) if valid else None
        stats = dict(zip(("realized","visible","observed_fraction","oracle_ipw"),
                         map(mean,zip(*diagnostics))))
        stats.update(target=target,budgets={})
        for rate, rows in buckets.items():
            decisions = Counter(x.recommendation for x in rows)
            cover = sum(x.lower<=target<=x.upper for x in rows)
            stats["budgets"][rate] = dict(decisions=decisions,covered=int(cover),
                favor_ci=interval(decisions["favor_challenger"],reps),
                simultaneous_one_sided=[float(beta.ppf(.0125,decisions["favor_challenger"],
                    reps-decisions["favor_challenger"]+1)) if decisions["favor_challenger"] else 0.,
                    float(beta.ppf(.9875,decisions["favor_challenger"]+1,reps-decisions["favor_challenger"]))
                    if decisions["favor_challenger"] < reps else 1.],
                mean_width=mean([x.upper-x.lower for x in rows]),
                mean_requests=mean([x.requests for x in rows]),
                mean_returned=mean([x.responses for x in rows]),mean_cost=mean([x.cost for x in rows]))
        results[case] = stats
    return results


if __name__ == "__main__":
    locked = sys.argv[1] == "locked"
    if not locked and sys.argv[1] != "dev":
        raise ValueError("use dev or locked")
    if locked:
        spec = json.loads(Path("docs/research/m2_lock.json").read_text())
        for path,sha in spec.items():
            if digest(Path(path)) != sha or git("status","--porcelain","--",path):
                raise ValueError("Unregistered input: "+path)
        out = "results/phase3/registered-01"
    else:
        out = sys.argv[2]
    config = LOCK if locked else DEV
    finish = start(out,config)
    result = evaluate(config)
    finish(result)
    for case,row in result.items():
        print(case,row["budgets"]["0.25"]["decisions"])
