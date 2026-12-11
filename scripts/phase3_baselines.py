"""Exploratory paired replay. Run from repo root after strict manifest recovery."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from routeforge.data.routerbench import load_routerbench, verify_routerbench_manifest
from routeforge.data.xroutebench import load_xroutebench, verify_manifest
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.policies.baselines import LightGBMRewardCostPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy

CONFIG = dict(seeds=[42, 43, 44, 45, 46], split_seed=42, settings=[[0.8, 0.2], [1., 0.]],
              modes=["blocks", "interleaved"], pilot_fraction=0.2, fees=[0., .0002, .001, .005],
              features=dict(n_svd=48, max_features=8000, random_state=42))
OUT = Path("results/v0.3/baselines")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    root = Path("src/routeforge")
    sources = [Path(__file__).resolve().relative_to(Path.cwd()), *root.glob("data/*.py"),
               *root.glob("registry/*.py"), *root.glob("features/*.py"),
               root/"policies/baselines.py", root/"policies/routeforge_sga.py"]
    sources += list(Path("results").glob("P2_*5seeds.csv"))
    return dict(git_commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                timestamp=datetime.now(timezone.utc).isoformat(), command=sys.orig_argv,
                source_sha256={p.as_posix(): digest(p) for p in sorted(sources)},
                config=CONFIG, config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
                protocol="development replay on previously examined streams", python=platform.python_version(),
                packages={d: version(d) for d in ["numpy", "scipy", "scikit-learn", "lightgbm", "pyarrow", "pandas"]},
                os=platform.platform(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                threads={k: os.getenv(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]})


def pilot(base, challenger, utility, horizon, seed):
    """Randomize disagreements early, then freeze. Only selected outcomes are observed."""
    actions = base.copy()
    probes = np.flatnonzero(base[:horizon] != challenger[:horizon])
    treat = np.random.default_rng(seed).random(len(probes)) < 0.5
    actions[probes[treat]] = challenger[probes[treat]]
    rewards = utility[probes, actions[probes]]
    switch = bool(treat.any() and (~treat).any() and rewards[treat].mean() > rewards[~treat].mean())
    if switch:
        actions[horizon:] = challenger[horizon:]
    return actions, probes, switch


def predictions(bundle, stream):
    train, val = bundle.warm_train, bundle.warm_val
    feat = PreDecisionFeaturizer(**CONFIG["features"])
    x = feat.fit_transform(train.queries)
    xv = feat.transform(val.queries)
    xs = feat.transform(stream.queries)
    prices = [bundle.registry.get(m).pricing for m in train.model_names]
    length = np.maximum(1., np.array(list(map(len, stream.queries))) / 3.6)
    costs = (length[:, None] * [p.input_per_1m for p in prices]
             + train.output_tokens.mean(axis=0) * [p.output_per_1m for p in prices]) / 1e6
    estimates = {"honest_best_fixed": (val.performance.mean(axis=0), val.cost.mean(axis=0)),
                 "price_aware_fixed": (val.performance.mean(axis=0), costs)}
    for policy in [LightGBMRewardCostPolicy(train.model_names, cost_scale=bundle.cost_scale_warm_p95),
                   RouteForgeSGAPolicy(train.model_names, cost_scale=bundle.cost_scale_warm_p95,
                                       enable_forge_guard=False, epsilon_explore=0., ucb_kappa=0.)]:
        policy.fit_warm_start(x, train.performance, train.input_tokens, train.output_tokens, train.cost,
                              bundle.registry, X_val=xv, perf_val=val.performance, costs_val=val.cost,
                              raw_model_order=train.raw_model_order)
        if isinstance(policy, LightGBMRewardCostPolicy):
            estimates["frozen_lightgbm"] = policy.predict_batch(xs, stream.queries, bundle.registry)
        else:
            # With guard, exploration and UCB disabled, select maximizes these decoupled estimates.
            rows = [policy._predict_vectorized(row, range(train.n_models), bundle.registry, n)[:2]
                    for row, n in zip(xs, length)]
            estimates["frozen_sga_offline"] = tuple(map(np.stack, zip(*rows)))
    return estimates


def summarize(stream, costs, utility, actions, base, probes, beta, scale):
    idx = np.arange(len(actions)), actions
    u = utility[idx]
    c = costs[idx]
    diff = u - utility[np.arange(len(actions)), base]
    return dict(utility=u.mean(), quality=stream.performance[idx].mean(), usd_per_1k=1000 * c.mean(),
                dataset_usd_per_1k=1000 * stream.cost[idx].mean(),
                latency_p95_s=None if stream.name.startswith("rb_") else np.percentile(stream.latency[idx], 95),
                worst=u.min(), p05=np.percentile(u, 5), delta_vs_price=diff.mean(), labels=len(probes),
                probe_delta_sum=diff[probes].sum(), cash_savings_vs_price=costs[np.arange(len(actions)), base].sum()-c.sum(),
                fees=[dict(per_label=fee, total_usd=c.sum()+fee*len(probes),
                           net_utility=u.mean()-beta*fee*len(probes)/scale/len(u)) for fee in CONFIG["fees"]])


def evaluate(name, loader, verify, count):
    root = Path("data") / name
    verified = verify(root)
    if not verified["valid"] or verified["verified_files"] != count:
        raise ValueError(verified)
    print("Loading", name, flush=True)
    bundle = loader(root, split_seed=CONFIG["split_seed"])
    stream, bounds = bundle.build_stream("blocks", seed=42)
    scale = bundle.cost_scale_warm_p95
    costs = stream.recompute_costs(bundle.registry)
    estimates = predictions(bundle, stream)
    with Path(f"results/P2_{name}_5seeds.csv").open() as f:
        prior = list(csv.DictReader(f))
    result = dict(manifest_sha256=digest(root/"manifest.json"), n=stream.n_queries, bounds=bounds,
                  models=stream.model_names, scale=scale, warm_matrix_usd=float(bundle.warm_train.cost.sum()),
                  settings=[])
    n = stream.n_queries
    for alpha, beta in CONFIG["settings"]:
        utility = alpha * stream.performance - beta * costs / scale
        actions = {key: np.broadcast_to(np.argmax(alpha*q-beta*c/scale, axis=-1), (n,))
                   for key, (q, c) in estimates.items()}
        actions["oracle_non_deployable"] = utility.argmax(axis=1)
        base = actions["price_aware_fixed"]
        rows = {k: summarize(stream, costs, utility, v, base, [], beta, scale) for k, v in actions.items()}
        key = f"a{alpha}_b{beta}"
        comparisons, trials = [], []
        for mode in CONFIG["modes"]:
            history = {r["policy"]: float(r["util_mean"]) for r in prior
                       if r["setting"] == key and r["stream_mode"] == mode}
            comparisons.append(dict(mode=mode, historical=history,
                                    reproduced_minus_historical={k: rows[k]["utility"]-history[k]
                                                                  for k in rows if k in history}))
            for seed in CONFIG["seeds"]:
                rng = np.random.default_rng(seed)
                order = (rng.permutation(n) if mode == "interleaved" else
                         np.concatenate([rng.permutation(np.arange(lo, hi)) for _, lo, hi in bounds]))
                for horizon in [int(CONFIG["pilot_fraction"]*n), n]:
                    choices, probes, switched = pilot(base[order], actions["frozen_sga_offline"][order],
                                                      utility[order], horizon, seed+777)
                    original = np.empty_like(choices)
                    original[order] = choices
                    stats = summarize(stream, costs, utility, original, base, order[probes], beta, scale)
                    trials.append(dict(mode=mode, seed=seed, horizon=horizon,
                                       switched=switched if horizon<n else None, **stats))
        result["settings"].append(dict(setting=key, static=rows, comparisons=comparisons, trials=trials))
        print(name, key, {k: round(v["utility"], 6) for k,v in rows.items()}, flush=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass a fresh output directory to preserve previous runs")
    OUT = Path(sys.argv[1])
    meta = provenance()
    OUT.mkdir(parents=True, exist_ok=False)
    for args in [("xroutebench", load_xroutebench, verify_manifest, 14),
                 ("routerbench", load_routerbench, verify_routerbench_manifest, 1)]:
        target = OUT / (args[0]+".json")
        payload = evaluate(*args)
        if provenance()["source_sha256"] != meta["source_sha256"]:
            raise RuntimeError("Source changed during replay")
        target.write_text(json.dumps(dict(provenance=meta, **payload), indent=2, allow_nan=False), encoding="utf-8")
