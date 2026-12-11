"""P3-02 development audit. A single order is descriptive, never grounds for promotion."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from routeforge.data.routerbench import load_routerbench, verify_routerbench_manifest
from routeforge.data.xroutebench import load_xroutebench, verify_manifest
from routeforge.evaluation.metrics import off_policy_sndr
from routeforge.experiments.run_phase2 import _fit
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.learning.stream_runner import StreamConfig, run_prequential_stream
from routeforge.policies.competitors import PriceAwareFixedPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.policies.meta_router import RouteForgeMetaPolicy


def audit(bundle):
    train = bundle.warm_train
    scale = bundle.cost_scale_warm_p95
    reg = bundle.registry
    feat = PreDecisionFeaturizer(n_svd=48, max_features=8000, random_state=42)
    x = feat.fit_transform(train.queries)
    val = feat.transform(bundle.warm_val.queries)
    stream, _ = bundle.build_stream("interleaved", seed=42)
    features = feat.transform(stream.queries)
    eligible = list(range(stream.n_models))

    def fitted(cls, **kwargs):
        return _fit(cls(train.model_names, .8, .2, scale, seed=42, **kwargs), x, bundle, val)

    target = fitted(PriceAwareFixedPolicy)
    actions = np.array([target.select(row, eligible, reg, allow_explore=False,
                        est_input_tokens=max(1., len(query)/3.6)).model_index
                        for row, query in zip(features, stream.queries)])
    idx = np.arange(len(actions))
    costs = np.array([reg.compute_cost(train.model_names[a], stream.input_tokens[i, a],
                      stream.output_tokens[i, a]) for i, a in enumerate(actions)])
    truth = float((.8*stream.performance[idx, actions] - .2*costs/scale).mean())
    result = {"cost_scale": scale, "n": len(actions), "price_aware_registry_utility": truth}
    for cls in (RouteForgeSGAPolicy, RouteForgeMetaPolicy):
        for mode, rate, delay in (("none", 0., 0), ("bandit", 1., 0), ("bandit", .25, 50)):
            learner = fitted(cls, **({"epsilon_explore": .05} if cls is RouteForgeSGAPolicy else {}))
            config = StreamConfig(mode, feedback_rate=rate, feedback_delay=delay, seed=42)
            log = run_prequential_stream(learner, stream, features, reg, .8, .2, scale, config)
            assert not log.n_eligibility_violations
            assert np.allclose(log.action_probabilities.sum(1), 1)
            assert np.allclose(log.action_probabilities[idx, log.chosen_indices], log.propensities)
            row = dict(utility=float(log.realized_utility.mean()), quality=float(log.realized_perf.mean()),
                       cost_usd=float(log.realized_cost.sum()), sampled=log.n_feedback_events,
                       delivered=learner.step, feedback_rate=rate, delay=delay)
            # Charge all purchased labels, including those still in flight.
            row["net_utility_by_fee"] = {
                str(fee): row["utility"] - .2 * fee * row["sampled"] / (scale * len(actions))
                for fee in (0., .0002, .001, .005)
            }
            if rate == 1:
                estimate = off_policy_sndr(log.chosen_indices, log.propensities, log.realized_utility,
                                           actions, log.predicted_utilities, log.observed_feedback_mask,
                                           action_probabilities=log.action_probabilities)
                row["ope"] = estimate
                if estimate["available"]:
                    row["error"] = abs(estimate["sndr_estimate"] - truth)
            result[f"{cls.__name__}_{rate}"] = row
            print(cls.__name__, row, flush=True)
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    sources = [Path(__file__), *Path("src/routeforge").rglob("*.py"),
               *Path("data").glob("*/manifest.json"), Path("requirements-windows-py312.txt")]
    def hashes():
        return {p.name if p == Path(__file__) else p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources}
    report = dict(utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  host=platform.platform(), command=sys.argv, sha256=hashes(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                  seed=42, weights=[.8, .2], verdict="exploratory only, no promotion")
    for name, verify, load in (("xroutebench", verify_manifest, load_xroutebench),
                                ("routerbench", verify_routerbench_manifest, load_routerbench)):
        root = Path("data") / name
        if not verify(root)["valid"]:
            raise ValueError(name)
        report[name] = audit(load(root))
    assert hashes() == report["sha256"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
