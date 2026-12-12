"""Development only. Pair each positive-budget pilot with the best static control."""
import json
from pathlib import Path
import sys
import numpy as np
from m2_provenance import start, digest
from phase3_baselines import (load_routerbench, load_xroutebench, verify_manifest,
                              verify_routerbench_manifest, predictions, CONFIG)


def portfolio(q, costs, names):
    best = q.max(1)
    singles = q.mean(0)
    avg_cost = costs.mean(0)
    pair = np.triu_indices(len(names), 1)
    corr = np.corrcoef(q.T)[pair]
    frontier = [a for i, a in enumerate(names) if not np.any(
        (singles >= singles[i]) & (avg_cost <= avg_cost[i])
        & ((singles > singles[i]) | (avg_cost < avg_cost[i])))]
    return dict(models=list(names), means=singles.tolist(), mean_usd=avg_cost.tolist(),
                pareto=frontier, best_model=names[singles.argmax()], single=float(singles.max()),
                oracle=float(best.mean()), headroom=float(best.mean()-singles.max()),
                ties=float(((q == best[:, None]).sum(1) > 1).mean()),
                min_cost_at_oracle=float(np.where(q == best[:, None], costs, np.inf).min(1).sum()),
                mean_pair_correlation=float(np.nanmean(corr)),
                disagreement=[float((q[:, a] != q[:, b]).mean()) for a, b in zip(*pair)])


def analyze(bundle, previous):
    stream, blocks = bundle.build_stream("blocks", seed=42)
    q = stream.performance
    costs = stream.recompute_costs(bundle.registry)
    price = bundle.cost_scale_warm_p95
    u = .8*q - .2*costs/price
    fixed = previous["static"]
    best = max(fixed.values())
    comparisons = {}
    for r in previous["trials"]:
        if r["rate"] and r["response"] == 1 and not r["delay"]:
            key = f'{r["mode"]}/{r["strategy"]}/{r["rate"]}'
            comparisons.setdefault(key, []).append(r["net"][1]-best)
    winner = max(comparisons, key=lambda x: np.mean(comparisons[x]))
    frozen = {}
    for name, (y, c) in predictions(bundle, stream).items():
        a = np.broadcast_to(np.argmax(.8*y-.2*c/price, axis=-1), (len(q),))
        ix = np.arange(len(q)), a
        if not np.isclose(u[ix].mean(), fixed[name], rtol=0, atol=1e-10):
            raise ValueError(name)
        frozen[name] = dict(quality=float(q[ix].mean()), usd=float(costs[ix].sum()),
                            utility=float(u[ix].mean()))
    return dict(quality=portfolio(q, costs, stream.model_names),
                by_phase={k: q[a:b].mean(0).tolist() for k, a, b in blocks},
                utility_oracle=float(u.max(1).mean()), controls=frozen,
                hindsight_winner=winner, paired_deltas=comparisons)


if __name__ == "__main__":
    path = Path("results/phase3/value-02/result.json")
    finish = start(sys.argv[1], dict(previous=digest(path), split=42, settings=CONFIG,
                                   fee=.0002, evaluator="retrospective paired seed deltas and headroom"))
    previous = json.loads(path.read_text())
    out = {}
    for name, load, verify in [("xroutebench", load_xroutebench, verify_manifest),
                               ("routerbench", load_routerbench, verify_routerbench_manifest)]:
        root = Path("data")/name
        if not verify(root)["valid"]:
            raise ValueError(name)
        out[name] = analyze(load(root), previous[name])
    finish(out)
