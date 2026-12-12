"""Stress-test completion-order monitoring with bounded synthetic potential outcomes."""
import json
from pathlib import Path
import numpy as np
from routeforge.policies.safety import EmpiricalBernsteinCS


def run(seed=413, repeats=200, horizon=500):
    rng = np.random.default_rng(seed)
    scores = {}
    for scenario in ("null", "gain", "harm", "harm_selective", "null_fast_success", "reversal"):
        promote, demote, wrong = [], [], []
        for _ in range(repeats):
            # One fair order coin per pair, independent of both request difficulties.
            q = rng.uniform(.25, .75, (horizon, 2))
            gains = np.full(horizon, {"gain": .15, "harm": -.15, "harm_selective": -.15}.get(scenario, 0.))
            if scenario == "reversal":
                gains[:horizon//2], gains[horizon//2:] = .15, -.15
            potential = rng.random((horizon, 2, 2)) < np.stack([q, q + gains[:, None]], axis=2)
            order = rng.integers(2, size=horizon)
            rows = np.arange(horizon)
            challenger = potential[rows, order, 1]
            baseline = potential[rows, 1-order, 0]
            complete = challenger | (rng.random(horizon) < .1) if scenario == "harm_selective" else np.ones(horizon, bool)
            arrival = rows + ((~challenger)*200 if scenario == "null_fast_success" else 0)
            cs = EmpiricalBernsteinCS(delta=.05, bound=1.1)
            up = down = None
            for i in np.argsort(arrival, kind="stable"):
                if not complete[i]:
                    continue
                cs.update(float(challenger[i])-float(baseline[i]))
                if up is None and cs.lcb() > 0:
                    up = int(arrival[i])+1
                if down is None and cs.ucb() < 0:
                    down = int(arrival[i])+1
            if up is not None:
                promote.append(up)
            if down is not None:
                demote.append(down)
            wrong.append(bool(cs.lcb() > 0 and gains[-1] <= 0))
        scores[scenario] = dict(positive_crossings=len(promote), negative_crossings=len(demote),
            median_first_positive=float(np.median(promote)) if promote else None,
            median_first_negative=float(np.median(demote)) if demote else None,
            positive_at_end_without_current_gain=sum(wrong))
    return dict(seed=seed, repetitions=repeats, horizon_pairs=horizon, scores=scores)


if __name__ == "__main__":
    report = json.dumps(run(), indent=2)
    print(report)
    with Path("results/v0.3/monitor.json").open("x") as f:
        f.write(report)
