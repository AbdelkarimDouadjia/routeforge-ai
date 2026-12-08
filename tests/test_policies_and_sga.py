"""Behavioral tests for routing policies, tie-invariance, causality, rollback, and poison guard."""

import numpy as np
import pytest

from routeforge.data.xroutebench import RoutingDataset
from routeforge.learning.stream_runner import StreamConfig, run_prequential_stream
from routeforge.policies.baselines import WinnerKNNPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot


def _synthetic_env(n: int = 80, d: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    models = ["m_cheap", "m_mid", "m_exp"]
    reg = ModelRegistry(
        [
            ModelSpec("m_cheap", "P1", "p1/cheap", "7B", PricingSnapshot(0.10, 0.10)),
            ModelSpec("m_mid", "P1", "p1/mid", "70B", PricingSnapshot(0.50, 0.50)),
            ModelSpec("m_exp", "P2", "p2/exp", "671B", PricingSnapshot(1.20, 1.20)),
        ]
    )
    X = rng.normal(size=(n, d))
    X[:, -1] = 1.0
    perf = np.zeros((n, 3))
    # Heavy ties: all 3 models solve 80% of queries, m_exp solves harder ones (X[:, 0] > 0.8)
    easy = X[:, 0] <= 0.8
    perf[easy, :] = 1.0
    perf[~easy, 2] = 1.0
    in_tok = np.full((n, 3), 200.0)
    out_tok = np.full((n, 3), 100.0)
    costs = np.zeros((n, 3))
    for k, m in enumerate(models):
        costs[:, k] = reg.compute_cost(m, 200.0, 100.0)
    return reg, models, X, perf, in_tok, out_tok, costs


def test_winner_knn_sensitive_to_row_order_while_sga_is_tie_invariant():
    """Reproduces LLMRouter Issue #210 and proves RouteForge-SGA is invariant to candidate ordering."""
    reg, models, X, perf, in_tok, out_tok, costs = _synthetic_env()
    # Under alpha=1, beta=0, all 3 models tie on easy queries -> row order flips WinnerKNN repo labels!
    knn_order_a = WinnerKNNPolicy(models, tie_rule="repo", alpha=1.0, beta=0.0, cost_scale=1e-4)
    knn_order_b = WinnerKNNPolicy(models, tie_rule="repo", alpha=1.0, beta=0.0, cost_scale=1e-4)
    knn_order_a.fit_warm_start(X, perf, in_tok, out_tok, costs, reg, raw_model_order=["m_cheap", "m_mid", "m_exp"])
    knn_order_b.fit_warm_start(X, perf, in_tok, out_tok, costs, reg, raw_model_order=["m_mid", "m_cheap", "m_exp"])

    # Pick an easy query
    idx_easy = int(np.where(X[:, 0] <= 0.8)[0][0])
    da = knn_order_a.select(X[idx_easy], [0, 1, 2], reg, allow_explore=False)
    db = knn_order_b.select(X[idx_easy], [0, 1, 2], reg, allow_explore=False)
    assert da.model_name != db.model_name  # Confirms Issue #210 row-order sensitivity!

    # RouteForge-SGA predicts per-model quality directly -> completely invariant to raw_model_order
    sga_a = RouteForgeSGAPolicy(models, alpha=1.0, beta=0.0, cost_scale=1e-4, seed=42)
    sga_b = RouteForgeSGAPolicy(models, alpha=1.0, beta=0.0, cost_scale=1e-4, seed=42)
    sga_a.fit_warm_start(X, perf, in_tok, out_tok, costs, reg, raw_model_order=["m_cheap", "m_mid", "m_exp"])
    sga_b.fit_warm_start(X, perf, in_tok, out_tok, costs, reg, raw_model_order=["m_mid", "m_cheap", "m_exp"])
    sa = sga_a.select(X[idx_easy], [0, 1, 2], reg, allow_explore=False)
    sb = sga_b.select(X[idx_easy], [0, 1, 2], reg, allow_explore=False)
    assert sa.predicted_quality == sb.predicted_quality
    assert sa.model_name == sb.model_name


def test_checkpoint_and_deterministic_rollback():
    reg, models, X, perf, in_tok, out_tok, costs = _synthetic_env()
    sga = RouteForgeSGAPolicy(models, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    sga.fit_warm_start(X, perf, in_tok, out_tok, costs, reg)
    before = sga.select(X[0], [0, 1, 2], reg, allow_explore=False)

    # Apply 25 updates that shift weights
    for i in range(25):
        sga.observe_bandit(X[i], 0, 0.0, 200.0, 100.0, costs[i, 0], 0.9, reg)
    after = sga.select(X[0], [0, 1, 2], reg, allow_explore=False)
    assert after.predicted_quality["m_cheap"] != before.predicted_quality["m_cheap"]

    # Roll back to warm_start checkpoint -> exact restoration
    sga.restore_checkpoint("warm_start")
    restored = sga.select(X[0], [0, 1, 2], reg, allow_explore=False)
    assert restored.predicted_quality == before.predicted_quality
    assert restored.model_name == before.model_name


def test_missing_feedback_not_treated_as_negative_and_no_future_leakage():
    reg, models, X, perf, in_tok, out_tok, costs = _synthetic_env(n=40)
    ds = RoutingDataset(
        name="syn",
        item_keys=[f"k{i}" for i in range(40)],
        queries=[f"q{i}" for i in range(40)],
        scenarios=["s"] * 40,
        task_names=["t"] * 40,
        model_names=models,
        performance=perf,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency=np.ones((40, 3)),
        cost=costs,
        raw_model_order=models,
    )
    sga = RouteForgeSGAPolicy(models, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    sga.fit_warm_start(X[:20], perf[:20], in_tok[:20], out_tok[:20], costs[:20], reg)
    q_before = sga.select(X[20], [0, 1, 2], reg, allow_explore=False).predicted_quality

    # Run stream with feedback_mode="none" -> zero updates, weights unchanged (missing != 0!)
    res = run_prequential_stream(
        sga, ds.subset(range(20, 40)), X[20:], reg, 0.8, 0.2, 1e-4, StreamConfig(feedback_mode="none")
    )
    assert res.n_feedback_events == 0
    assert sga.n_updates == 0
    assert res.n_eligibility_violations == 0
    assert sga.select(X[20], [0, 1, 2], reg, allow_explore=False).predicted_quality == q_before


def test_unavailable_model_never_selected_in_outage():
    reg, models, X, perf, in_tok, out_tok, costs = _synthetic_env(n=40)
    ds = RoutingDataset(
        name="syn",
        item_keys=[f"k{i}" for i in range(40)],
        queries=[f"q{i}" for i in range(40)],
        scenarios=["s"] * 40,
        task_names=["t"] * 40,
        model_names=models,
        performance=perf,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency=np.ones((40, 3)),
        cost=costs,
        raw_model_order=models,
    )
    sga = RouteForgeSGAPolicy(models, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    sga.fit_warm_start(X[:20], perf[:20], in_tok[:20], out_tok[:20], costs[:20], reg)
    cfg = StreamConfig(feedback_mode="bandit", outage_step_range=(5, 15), outage_models=("m_exp",))
    res = run_prequential_stream(sga, ds.subset(range(20, 40)), X[20:], reg, 0.8, 0.2, 1e-4, cfg)
    assert res.n_eligibility_violations == 0
    assert 2 not in res.chosen_indices[5:15]  # m_exp (index 2) never picked during outage


def test_poison_guard_quarantines_invalid_and_extreme_feedback():
    reg, models, X, perf, in_tok, out_tok, costs = _synthetic_env()
    sga = RouteForgeSGAPolicy(models, alpha=0.8, beta=0.2, cost_scale=1e-4, seed=42)
    sga.fit_warm_start(X, perf, in_tok, out_tok, costs, reg)
    # Out-of-bounds poisoned reward must be quarantined
    sga.observe_bandit(X[0], 0, 5.0, 200.0, 100.0, costs[0, 0], 0.9, reg)
    assert sga.n_quarantined == 1
    assert sga.n_updates == 0
