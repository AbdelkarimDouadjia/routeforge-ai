"""Phase 2 correctness, delayed-feedback attribution, anytime-valid safety, CUSUM poison,
and competitor baseline regression tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from routeforge.policies.competitors import (
    BaRPLinearPolicy,
    ConservativeLinUCBPolicy,
    OrcaRouterAdaptivePolicy,
    PriceAwareFixedPolicy,
    WISERouterOnlinePolicy,
    ZeroRouterPolicy,
)
from routeforge.policies.meta_router import RouteForgeMetaPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.policies.safety import (
    AnytimeStrategyArbiter,
    BernoulliCUSUMPoisonDetector,
    EmpiricalBernsteinCS,
    StrategyArbiterConfig,
)
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot


def _synthetic_env(seed: int = 0):
    specs = [
        ModelSpec("m_safe", "P", "m0", "7B", PricingSnapshot(0.10, 0.10)),
        ModelSpec("m_mid", "P", "m1", "32B", PricingSnapshot(0.30, 0.30)),
        ModelSpec("m_strong", "P", "m2", "70B", PricingSnapshot(0.80, 0.80)),
    ]
    reg = ModelRegistry(specs)
    rng = np.random.default_rng(seed)
    N = 120
    X = np.hstack([rng.normal(size=(N, 6)), np.ones((N, 1))])
    perf = np.column_stack([
        np.where(X[:, 0] < 0, 0.85, 0.55),
        np.where(X[:, 1] > 0, 0.88, 0.50),
        np.where(X[:, 0] > 0, 0.94, 0.45),
    ])
    in_t = np.full((N, 3), 200.0)
    out_t = np.full((N, 3), 120.0)
    costs = np.column_stack([
        np.full(N, reg.compute_cost(m, 200, 120)) for m in reg.model_names
    ])
    return reg, X, perf, in_t, out_t, costs


def test_delayed_out_of_order_feedback_exact_attribution():
    """Reproduces v0.1 Bug 1 and verifies v0.2 attributes delayed feedback strictly by decision_id."""
    reg, X, perf, in_t, out_t, costs = _synthetic_env(1)
    pol = RouteForgeSGAPolicy(reg.model_names, alpha=1.0, beta=0.0, cost_scale=1e-4, seed=42)
    pol.fit_warm_start(X, perf, in_t, out_t, costs, reg)

    # Issue Decision A under PRICE_AWARE_FIXED (forced via arbiter)
    pol.arbiter.active_strategy = "PRICE_AWARE_FIXED"
    d_fix = pol.select(X[0], [0, 1, 2], reg, allow_explore=False, decision_id="dec_A")
    assert d_fix.assigned_strategy == "PRICE_AWARE_FIXED"
    assert d_fix.event is not None and d_fix.event.decision_id == "dec_A"

    # Intervening Decision B occurs under CONTEXTUAL_SGA BEFORE dec_A feedback arrives
    pol.arbiter.active_strategy = "CONTEXTUAL_SGA"
    d_ctx = pol.select(X[1], [0, 1, 2], reg, allow_explore=False, decision_id="dec_B")
    assert d_ctx.assigned_strategy == "CONTEXTUAL_SGA"

    # Deliver delayed feedback for dec_A -> MUST credit PRICE_AWARE_FIXED, NOT CONTEXTUAL_SGA!
    pol.observe_bandit(
        X[0], d_fix.model_index, 0.90, 200.0, 120.0, 3e-5, d_fix.propensity, reg,
        decision_event=d_fix.event, feedback_timestamp=10.0,
    )
    assert pol.arbiter.strategy_feedback_counts["PRICE_AWARE_FIXED"] == 1
    assert pol.arbiter.strategy_feedback_counts["CONTEXTUAL_SGA"] == 0

    # Duplicate delivery of dec_A -> MUST be ignored (exactly-once)
    u_before = pol.n_updates
    pol.observe_bandit(
        X[0], d_fix.model_index, 0.10, 200.0, 120.0, 3e-5, d_fix.propensity, reg,
        decision_event=d_fix.event, feedback_timestamp=11.0,
    )
    assert pol.n_updates == u_before
    assert pol.arbiter.strategy_feedback_counts["PRICE_AWARE_FIXED"] == 1


def test_identical_model_selection_no_selection_bias():
    """Reproduces v0.1 Bug 2: CONTEXTUAL_SGA selecting the same model as SAFE_FIXED must NOT credit PRICE_AWARE_FIXED."""
    reg, X, perf, in_t, out_t, costs = _synthetic_env(2)
    pol = RouteForgeSGAPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    pol.fit_warm_start(X, perf, in_t, out_t, costs, reg)

    pol.arbiter.active_strategy = "CONTEXTUAL_SGA"
    # Choose an x where contextual picks model 0 (the safe fixed model)
    x_easy = np.array([-3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    d = pol.select(x_easy, [0, 1, 2], reg, allow_explore=False, decision_id="dec_agree")
    assert d.assigned_strategy == "CONTEXTUAL_SGA"
    assert d.model_index == 0  # Same model as PRICE_AWARE_FIXED

    pol.observe_bandit(
        x_easy, d.model_index, 0.95, 200.0, 120.0, 3e-5, d.propensity, reg,
        decision_event=d.event,
    )
    assert pol.arbiter.strategy_feedback_counts["CONTEXTUAL_SGA"] == 1
    assert pol.arbiter.strategy_feedback_counts["PRICE_AWARE_FIXED"] == 0


def test_pricing_snapshot_immutability_across_price_hike():
    """Delayed feedback arriving after a 5x price hike must credit cost using decision-time pricing."""
    reg, X, perf, in_t, out_t, costs = _synthetic_env(3)
    pol = RouteForgeSGAPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    pol.fit_warm_start(X, perf, in_t, out_t, costs, reg)

    d = pol.select(X[0], [0, 1, 2], reg, allow_explore=False, decision_id="dec_pre_hike")
    c_pre = reg.compute_cost(d.model_name, 200.0, 120.0)

    # Price hikes 5x BEFORE feedback arrives
    sp = reg.get(d.model_name)
    reg.update_pricing(d.model_name, sp.pricing.input_per_1m * 5.0, sp.pricing.output_per_1m * 5.0)
    c_post = reg.compute_cost(d.model_name, 200.0, 120.0)
    assert np.isclose(c_post, c_pre * 5.0)
    assert np.isclose(d.event.compute_cost_at_decision_pricing(200.0, 120.0), c_pre)


def test_anytime_valid_confidence_sequence_type1_and_power():
    """Monte Carlo verification: EmpiricalBernsteinCS controls anytime false alarms <= 0.06 under null
    while detecting real negative shift with high power under continuous every-step peeking."""
    # 1. Null streams: E[Z_t] = 0, peek at EVERY step t = 1..400 across 150 independent seeds
    false_alarms = 0
    n_trials = 150
    for s in range(n_trials):
        rng = np.random.default_rng(1000 + s)
        cs = EmpiricalBernsteinCS(delta=0.05, bound=2.0, v0=0.25)
        zs = rng.normal(0.0, 0.35, size=400)
        for z in zs:
            cs.update(float(z))
            if cs.n >= 20 and (cs.ucb() < 0.0 or cs.lcb() > 0.0):
                false_alarms += 1
                break
    fpr = false_alarms / n_trials
    assert fpr <= 0.06, f"Anytime false alarm rate violated nominal delta=0.05: {fpr:.3f}"

    # 2. Alternative streams: E[Z_t] = -0.18 degradation -> must detect rapidly with >= 95% power
    detections = 0
    for s in range(50):
        rng = np.random.default_rng(2000 + s)
        cs = EmpiricalBernsteinCS(delta=0.05, bound=2.0, v0=0.25)
        for z in rng.normal(-0.18, 0.30, size=400):
            cs.update(float(z))
            if cs.n >= 20 and cs.ucb() < 0.0:
                detections += 1
                break
    assert detections / 50.0 >= 0.95


def test_bernoulli_cusum_catches_binary_label_flip_poisoning():
    """Verifies BernoulliCUSUMPoisonDetector catches binary {0,1} label-flip attacks with low FPR."""
    rng = np.random.default_rng(42)
    det = BernoulliCUSUMPoisonDetector(n_models=3, drift=0.25, global_threshold=9.0, arm_threshold=7.0)

    # Phase 1: 300 clean binary observations (true p = 0.80) -> near-zero false quarantines
    clean_q = 0
    for t in range(300):
        p = 0.80
        y = float(rng.random() < p)
        if det.check_and_update(0, p, y, step=t):
            clean_q += 1
    assert clean_q / 300.0 < 0.03, f"Too many false quarantines on clean binary stream: {clean_q}/300"

    # Phase 2: 200 poisoned binary observations (90% flipped -> observed y = 1 - y_true)
    poison_q = 0
    for t in range(300, 500):
        p = 0.80
        y_true = float(rng.random() < p)
        y_obs = (1.0 - y_true) if rng.random() < 0.90 else y_true
        if det.check_and_update(0, p, y_obs, step=t):
            poison_q += 1
    assert poison_q >= 120, f"Binary label-flip detector recall too low: {poison_q}/200"
    assert det.alarm_active is True


def test_competitors_and_meta_router_smoke():
    """Verify all Phase 2 SOTA competitors and RouteForge-Meta execute cleanly with valid propensities."""
    reg, X, perf, in_t, out_t, costs = _synthetic_env(7)
    policies = [
        PriceAwareFixedPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        ZeroRouterPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        OrcaRouterAdaptivePolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        BaRPLinearPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        WISERouterOnlinePolicy(reg.model_names, n_clusters=4, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        ConservativeLinUCBPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
        RouteForgeMetaPolicy(reg.model_names, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42),
    ]
    for pol in policies:
        pol.fit_warm_start(X[:90], perf[:90], in_t[:90], out_t[:90], costs[:90], reg, X_val=X[90:], perf_val=perf[90:], costs_val=costs[90:])
        for i in range(90, 120):
            dec = pol.select(X[i], [0, 1, 2], reg, allow_explore=True, est_input_tokens=200.0, alpha=0.8, beta=0.2, decision_id=f"{pol.name}_{i}")
            assert dec.model_index in (0, 1, 2)
            assert 0.0 < dec.propensity <= 1.0 + 1e-9
            pol.observe_bandit(
                X[i], dec.model_index, float(perf[i, dec.model_index]), 200.0, 120.0,
                float(costs[i, dec.model_index]), dec.propensity, reg, decision_event=dec.event,
            )


def test_routerbench_manifest_sha256_integrity():
    """Verify independent external RouterBench dataset matches sealed SHA256 manifest."""
    import hashlib
    import json
    from pathlib import Path

    manifest_path = Path("data/routerbench/manifest.json")
    assert manifest_path.exists(), "data/routerbench/manifest.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, meta in manifest["files"].items():
        fp = Path("data/routerbench") / rel_path
        assert fp.exists(), f"Missing RouterBench file: {fp}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"SHA256 mismatch on {fp}"


def test_routerbench_zero_cross_split_leakage():
    """Verify RouterBench warm_train, warm_val, frozen_test, and stream_phases have 0 text overlap."""
    from pathlib import Path
    from routeforge.data.routerbench import load_routerbench

    bundle = load_routerbench(Path("data/routerbench"))
    sets = {
        "warm_train": set(bundle.warm_train.queries),
        "warm_val": set(bundle.warm_val.queries),
        "frozen_test": set(bundle.frozen_test.queries),
    }
    for pname, ds in bundle.stream_phases.items():
        sets[f"stream_{pname}"] = set(ds.queries)

    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]].intersection(sets[names[j]])
            assert len(overlap) == 0, f"RouterBench leakage between {names[i]} and {names[j]}: {len(overlap)}"

