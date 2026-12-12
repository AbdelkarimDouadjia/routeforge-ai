"""One-look comparison on the screened external AutoBench panel."""
from datetime import datetime, timezone
import hashlib
import json
from math import log, sqrt
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from m3_screen import tables, HASHES, REV

SCREEN = Path("results/phase3/m3-arb/screen.json")
LOCK = Path("docs/research/m3_lock.json")
FILES = [SCREEN, Path("docs/research/M3_PROTOCOL.md"), Path("scripts/m3_screen.py"), Path(__file__).resolve().relative_to(Path.cwd())]
SEED, FEE, REPS = 93171, .0002, 500


def fingerprint():
    return dict(files={str(p.as_posix()): hashlib.sha256(p.read_text("utf8").encode()).hexdigest()
                       for p in FILES}, corpus=REV, inputs=HASHES, seed=SEED, repeats=REPS, fee=FEE,
                python=platform.python_version(), dependencies={p: version(p) for p in
                    ("pandas", "numpy", "scipy", "scikit-learn")})


def sample_interval(known_sum, n, missing, observed):
    """Known sum plus the total of a random stratum of bounded scores."""
    k = len(observed)
    if not 0 <= k <= missing <= n or not n:
        raise ValueError("Invalid sample size")
    total = sum(observed)
    lo, hi = total, total + missing-k
    if 0 < k < missing:
        pad = sqrt(log(2*6/.05)/(2*k))
        lo = max(lo, missing*(total/k-pad))
        hi = min(hi, missing*(total/k+pad))
    return (known_sum+lo)/n, (known_sum+hi)/n


def direction(lo, hi):
    return int(lo > .5) - int(hi < .5)


def evidence(y, rng):
    n = len(y)
    visible = (y >= .5) | (rng.random(n) < .1)
    hidden = np.flatnonzero(~visible)
    seen = y[visible]
    k = min(len(hidden), 24)
    sample = y[rng.choice(hidden, k, replace=False)]
    random = y[rng.choice(n, 24, replace=False)]
    naive = (seen.mean(),)*2 if len(seen) else (0., 1.)
    bounds = sample_interval(seen.sum(), n, len(hidden), [])
    return {"naive": (naive, 0), "bounds": (bounds, 0),
            "missing": (sample_interval(seen.sum(), n, len(hidden), sample), k),
            "uniform": (sample_interval(0, n, n, random), 24), "refused": (bounds, k)}


def menu(q, c, warm, ids, predicted):
    fixed = q[warm].mean(0).argmax()
    cheap = c[warm].mean(0).argmin()
    counts = np.full(q.shape[1], len(warm))
    totals = q[warm].sum(0)
    picks = []
    for i in ids:
        a = (totals/counts).argmax()
        picks.append(a)
        totals[a] += q[i, a]
        counts[a] += 1
    return dict(fixed=np.full(len(ids), fixed), cheap=np.full(len(ids), cheap),
                ridge=predicted[ids].argmax(1), greedy=np.array(picks),
                oracle=q[ids].argmax(1))


def diagnostics(q, c, policies, models):
    best = q.max(1)
    corr = np.corrcoef(q.T)[np.triu_indices(len(models), 1)]
    rows = np.arange(len(q))
    results = {}
    for key, a in policies.items():
        scores = q[rows, a]
        results[key] = dict(mean=float(scores.mean()), usd=float(c[rows, a].sum()),
                            labels_usd=FEE*len(rows) if key == "greedy" else 0.,
                            regret=float((best-scores).mean()), counts=np.bincount(a, minlength=len(models)).tolist())
    singles = q.mean(0)
    return dict(n=len(q), results=results, model_means=singles.tolist(), usd=c.sum(0).tolist(),
                ties=int(((q == best[:, None]).sum(1) > 1).sum()),
                mean_correlation=float(np.nanmean(corr)) if np.isfinite(corr).any() else None,
                single=models[singles.argmax()], headroom=float(best.mean()-singles.max()))


def compare(panels, challenge, reference, rng):
    def pair(panel):
        q, c, policies = panels[panel]
        a, b = policies[challenge], policies[reference]
        rows = np.arange(len(a))
        delta = q[rows, a] - q[rows, b]
        return dict(win=(np.sign(delta)+1)/2, diff=float(delta.mean()),
                    shadow=float(c[rows, a][a != b].sum()),
                    savings=float((c[rows, b]-c[rows, a]).sum()), disagreements=int((a != b).sum()))
    audit, transfer = pair("audit"), pair("transfer")
    y = audit.pop("win")
    truth = float(y.mean())
    audit["share"] = truth
    transfer["share"] = float(transfer.pop("win").mean())
    summaries = {}
    covered = np.ones(REPS, dtype=bool)
    for rep in range(REPS):
        for method, ((lo, hi), k) in evidence(y, rng).items():
            decision = direction(lo, hi)
            stats = summaries.setdefault(method, dict(favor=0, retain=0, abstain=0, wrong=0,
                                                      requests=0, fee=0., contains=0, width=0.))
            stats[{1:"favor", -1:"retain", 0:"abstain"}[decision]] += 1
            stats["wrong"] += int(decision != 0 and decision*(truth-.5) <= 0)
            stats["requests"] += int(k)
            stats["fee"] += k*FEE
            stats["width"] += float(hi-lo)
            ok = lo <= truth <= hi
            stats["contains"] += int(ok)
            if method in ("uniform", "missing"):
                covered[rep] &= ok
    for stats in summaries.values():
        for key in ("requests", "fee", "width"):
            stats[key] /= REPS
        stats["net_if_switched_usd_saved"] = transfer["savings"] - audit["shadow"] - stats["fee"]
    return dict(audit=audit, transfer=transfer, trials=summaries), covered


def evaluate():
    frame, matrix, models = tables()
    ids = json.loads(SCREEN.read_text())["ids"]
    frame = frame.loc[ids]
    def data(col):
        x = matrix.pivot(index="prompt_id", columns="model", values=col).loc[ids, models].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError(col)
        return x
    q, c = data("score"), data("cost")
    if (c < 0).any():
        raise ValueError("negative cost")
    def select(group):
        return np.flatnonzero(frame.ddc_domain.str[0].isin(list(group)))
    warm, audit, transfer = map(select, ["013", "4567", "89A"])
    if list(map(len, [warm, audit, transfer])) != [51, 73, 74]:
        raise ValueError("Unexpected split")
    vectorizer = TfidfVectorizer(max_features=4000)
    x = vectorizer.fit_transform(frame.question.iloc[warm])
    predicted = Ridge(alpha=1., solver="lsqr").fit(x, q[warm]).predict(vectorizer.transform(frame.question))
    panels, report = {}, dict(models=models, by_domain={}, comparisons={})
    for code in "013456789A":
        report["by_domain"][code] = q[select(code)].mean(0).tolist()
    for name, ix in [("audit", audit), ("transfer", transfer)]:
        policies = menu(q, c, warm, ix, predicted)
        panels[name] = q[ix], c[ix], policies
        report[name] = diagnostics(*panels[name], models)
    joint = np.ones(REPS, dtype=bool)
    useful = False
    rng = np.random.default_rng(SEED)
    for a, b in [("fixed", "cheap"), ("cheap", "fixed"), ("ridge", "fixed")]:
        result, covered = compare(panels, a, b, rng)
        joint &= covered
        report["comparisons"][f"{a}-{b}"] = result
        r = result["trials"]
        useful |= (result["audit"]["share"] > .5 and r["missing"]["favor"] > REPS/2
                   and r["missing"]["abstain"] < r["bounds"]["abstain"])
    report.update(joint_covered=int(joint.sum()), success=bool(useful and joint.mean() >= .95))
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        with LOCK.open("x") as f:
            json.dump(fingerprint(), f, indent=2)
    else:
        if fingerprint() != json.loads(LOCK.read_text()):
            raise ValueError("Lock mismatch")
        out = Path(sys.argv[1])
        out.mkdir(exist_ok=False)
        def git(*args):
            return subprocess.check_output(["git", *args], text=True).strip()
        for p in FILES + [LOCK]:
            if git("status", "--porcelain", "--", str(p)):
                raise ValueError(f"Uncommitted input {p}")
        result = evaluate()
        raw = json.dumps(result, indent=2, allow_nan=False).encode()
        (out/"result.json").write_bytes(raw)
        receipt = dict(lock=fingerprint(), revision=git("rev-parse", "HEAD"), command=sys.argv,
                       utc=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
                       sha256=hashlib.sha256(raw).hexdigest())
        (out/"receipt.json").write_text(json.dumps(receipt, indent=2))
        print(receipt["sha256"], result["joint_covered"], result["success"])
