"""Development comparison. Separate selected-label pilot from full-matrix scoring."""
import sys
import time
import numpy as np
from phase3_baselines import (predictions, load_routerbench, load_xroutebench, verify_manifest,
                              verify_routerbench_manifest, CONFIG)
from m2_provenance import start, Path

DESIGN = dict(features=CONFIG["features"], split=42, seeds=list(range(91,96)),
              rates=[0,.01,.05,.1,.25,.5,1.], fees=[0,.0002,.001,.005], weights=[.8,.2],
              prefix=.2, mechanisms=["uniform","disagreement","mixed"], modes=["blocks","interleaved"],
              evaluator="paired registry-cost replay, selected labels only, retrospective development")


def pilot(base, other, rate, strategy, seed, reveal, delay=0, response=1.):
    # A finite calibration prefix is available as an unlabeled pool.
    h = int(len(base)*DESIGN["prefix"])
    rng = np.random.default_rng(seed)
    priority = rng.permutation(h)
    disagree = base[:h] != other[:h]
    k = round(rate*h)
    if strategy != "uniform":
        split = k//2 if strategy == "mixed" else 0
        tail = priority[split:]
        priority = np.r_[priority[:split],tail[disagree[tail]],tail[~disagree[tail]]]
    ids = priority[:k]
    toss = rng.random(h) < .5
    choices = base.copy()
    choices[ids] = np.where(toss[ids], other[ids], base[ids])
    delivered = (rng.random(h) < response) & (np.arange(h)+delay < h)
    observed = ids[delivered[ids]]
    # Only the chosen outcome may enter the learner. Agreements carry zero contrast.
    y = reveal(observed, choices[observed])
    usable = disagree[observed]
    flags = toss[observed][usable]
    switch = bool(flags.any() and (~flags).any() and
                  y[usable][flags].mean() > y[usable][~flags].mean())
    if switch:
        choices[h:] = other[h:]
    return choices, switch, len(ids), len(observed), int(usable.sum()), h


def evaluate(bundle):
    stream, bounds = bundle.build_stream("blocks", seed=42)
    scale = bundle.cost_scale_warm_p95
    n = stream.n_queries
    estimates = predictions(bundle, stream)
    cost = stream.recompute_costs(bundle.registry)
    quality = stream.performance
    value = .8*quality - .2*cost/scale
    actions = {key: np.broadcast_to(np.argmax(.8*q-.2*c/scale, axis=-1), (n,))
               for key,(q,c) in estimates.items()}
    row = np.arange(n)
    base, other = actions["price_aware_fixed"], actions["frozen_sga_offline"]
    effect = value[row,other]-value[row,base]
    trials = []
    for mode in DESIGN["modes"]:
        for seed in DESIGN["seeds"]:
            rng = np.random.default_rng(seed)
            order = (rng.permutation(n) if mode == "interleaved" else
                     np.concatenate([rng.permutation(np.arange(a,b)) for _,a,b in bounds]))
            def reveal(ids, choices):
                return value[order[ids], choices]
            for strategy in DESIGN["mechanisms"]:
                for rate in DESIGN["rates"]:
                    variants = [(0,1.)] if rate != .25 else [(0,1.),(50,1.),(0,.5),(50,.5)]
                    for delay, response in variants:
                        tick = time.perf_counter()
                        picks, switch, requested, delivered, useful, h = pilot(
                            base[order], other[order], rate, strategy, seed+409, reveal, delay, response)
                        elapsed = time.perf_counter() - tick
                        u = value[order,picks]
                        probe = float((u[:h]-value[order[:h],base[order[:h]]]).sum()/n)
                        suffix = float(effect[order[h:]].sum()/n)
                        trials.append(dict(mode=mode, seed=seed, strategy=strategy, rate=rate,
                            delay=delay, response=response, requested=requested, delivered=delivered,
                            informative=useful, switch=switch, probe_delta=probe, switch_delta=suffix*switch,
                            coin_switch_expected_delta=suffix/2, hindsight_switch_upper=max(0.,suffix),
                            utility=float(u.mean()), quality=float(quality[order,picks].mean()),
                            execution_usd=float(cost[order,picks].sum()), pilot_ms=elapsed*1000,
                            net=[float(u.mean()-.2*fee*requested/(n*scale)) for fee in DESIGN["fees"]]))
    return dict(n=n, scale=scale, models=stream.model_names, disagreements=int((base!=other).sum()),
                static={k:float(value[row,v].mean()) for k,v in actions.items()},
                hindsight=float(value.max(axis=1).mean()), trials=trials)


if __name__ == "__main__":
    finish = start(sys.argv[1], DESIGN)
    results = {}
    for key,verify,load in [("xroutebench",verify_manifest,load_xroutebench),
                            ("routerbench",verify_routerbench_manifest,load_routerbench)]:
        root = Path("data")/key
        if not verify(root)["valid"]:
            raise ValueError(key)
        results[key] = evaluate(load(root))
        print(key, results[key]["static"], flush=True)
    finish(results)
