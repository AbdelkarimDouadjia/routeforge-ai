"""Post hoc symmetric mask stress. Never substitutes for the frozen ARB result."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from m3_external import (LOCK, SCREEN, fingerprint, tables, TfidfVectorizer, Ridge, menu,
                         sample_interval, direction, FEE, REPS)

SEED = 93172


def stress(y, p, rng):
    n = len(y)
    counters = {key: dict(favor=0, retain=0, abstain=0, wrong=0, covered=0, requests=0)
                for key in ("bounds", "followup")}
    for _ in range(REPS):
        observed = rng.random(n) < np.where(y == 1, p, np.where(y == 0, 1-p, .5))
        missing = np.flatnonzero(~observed)
        ids = rng.choice(missing, min(24, len(missing)), replace=False)
        for key, sample in [("bounds", []), ("followup", y[ids])]:
            lo, hi = sample_interval(y[observed].sum(), n, len(missing), sample)
            d = direction(lo, hi)
            r = counters[key]
            r[{1: "favor", -1: "retain", 0: "abstain"}[d]] += 1
            r["wrong"] += int(d != 0 and d*(y.mean()-.5) <= 0)
            r["covered"] += int(lo <= y.mean() <= hi)
            r["requests"] += len(sample)
    return counters


def run():
    if fingerprint() != json.loads(LOCK.read_text()):
        raise ValueError("Frozen dependency changed")
    frame, matrix, models = tables()
    ids = json.loads(SCREEN.read_text())["ids"]
    frame = frame.loc[ids]
    q, c = [matrix.pivot(index="prompt_id", columns="model", values=col).loc[ids, models].to_numpy(float)
            for col in ("score", "cost")]
    warm, audit = [np.flatnonzero(frame.ddc_domain.str[0].isin(list(g))) for g in ("013", "4567")]
    vec = TfidfVectorizer(max_features=4000)
    x = vec.fit_transform(frame.question.iloc[warm])
    pred = Ridge(alpha=1., solver="lsqr").fit(x, q[warm]).predict(vec.transform(frame.question))
    a = menu(q, c, warm, audit, pred)
    rng = np.random.default_rng(SEED)
    report = {}
    for first, second in [("fixed", "cheap"), ("cheap", "fixed"), ("ridge", "fixed")]:
        y = (1 + np.sign(q[audit, a[first]] - q[audit, a[second]]))/2
        report[first+"-"+second] = {str(p): stress(y, p, rng) for p in (.25, .5, .75)}
    return report


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    r = dict(exploratory=True, seed=SEED, trials=REPS, price=FEE, budget=24,
             source=hashlib.sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
             revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             command=sys.argv, inputs=fingerprint(), result=run())
    (out/"result.json").write_text(json.dumps(r, indent=2))
    for k, cases in r["result"].items():
        for p, values in cases.items():
            print(k, p, [(s["favor"], s["retain"], s["abstain"], s["wrong"], s["covered"])
                         for s in values.values()])
