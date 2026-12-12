"""Exploratory follow-up. Common action tape, matched requests and delay."""
import sys
import numpy as np
from m2_provenance import start, digest, Path
from m2_value import DESIGN, pilot, predictions, verify_manifest, verify_routerbench_manifest
from m2_value import load_routerbench, load_xroutebench


def study(bundle):
    stream, bounds = bundle.build_stream("blocks", seed=42)
    scale = bundle.cost_scale_warm_p95
    qcost = predictions(bundle,stream)
    n = stream.n_queries
    actions = {key:np.broadcast_to((.8*q-.2*c/scale).argmax(axis=-1),(n,)) for key,(q,c) in qcost.items()}
    cost = stream.recompute_costs(bundle.registry)
    u = .8*stream.performance-.2*cost/scale
    h = int(n*DESIGN["prefix"])
    result = []
    for mode in DESIGN["modes"]:
        for seed in DESIGN["seeds"]:
            rnd = np.random.default_rng(seed)
            order = (rnd.permutation(n) if mode=="interleaved" else
                     np.concatenate([rnd.permutation(np.arange(a,b)) for _,a,b in bounds]))
            base = actions["price_aware_fixed"][order]
            other = actions["frozen_sga_offline"][order]
            # Preassign all prefix traffic even if no labels will be purchased.
            tape = pilot(base,other,1.,"uniform",seed+409,
                         lambda ids,a:np.zeros(len(ids)))[0][:h]
            def read(ids,picks):
                if not np.array_equal(tape[ids],picks):
                    raise AssertionError("Unmatched exploration")
                return u[order[ids],picks]
            for rate in DESIGN["rates"]:
                for method in DESIGN["mechanisms"]:
                    choices, switched, k, delivered, useful, _ = pilot(
                        base,other,rate,method,seed+409,read)
                    choices[:h] = tape
                    v = float(u[order,choices].mean())
                    result.append(dict(mode=mode,seed=seed,rate=rate,method=method,switched=switched,
                        requested=k,delivered=delivered,informative=useful,utility=v,
                        quality=float(stream.performance[order,choices].mean()),
                        usd=float(cost[order,choices].sum()),
                        net=[v-.2*fee*k/n/scale for fee in DESIGN["fees"]]))
    return result


if __name__=="__main__":
    finish = start(sys.argv[1],dict(DESIGN,common_prefix=True, delay=0, response=1.,
                                    pilot_source=digest(Path("scripts/m2_value.py"))))
    out = {}
    for name,verify,load in [("xroutebench",verify_manifest,load_xroutebench),
                             ("routerbench",verify_routerbench_manifest,load_routerbench)]:
        root = Path("data")/name
        if not verify(root)["valid"]:
            raise ValueError(name)
        out[name] = study(load(root))
        print(name,"complete",flush=True)
    finish(out)
