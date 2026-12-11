"""Regression tests for the single-writer service and conditional assignment law."""
from collections import Counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from routeforge.api.app import create_app
from routeforge.data.routerbench import load_routerbench
from routeforge.evaluation.metrics import off_policy_sndr
from routeforge.policies.safety import AnytimeStrategyArbiter

HEADERS = {"X-API-Key": "rf-demo-admin-key"}


def test_conditional_pair_law_and_frequencies():
    rng = np.random.default_rng(42)
    arb = AnytimeStrategyArbiter(["a", "b", "c"], "a")
    counts = Counter()
    for i in range(10000):
        arb.reset()
        first, p, dist = arb.assign_strategy(str(i), rng)
        assert dist == pytest.approx({"a": .945, "b": .0275, "c": .0275})
        assert p == dist[first]
        counts[first] += 1
        if arb.last_pair:
            pair = arb.last_pair
            assert pair["position"] == 1
            assert arb.assign_strategy("skip", rng, allow_explore=False)[1] == 1
            second, p2, d2 = arb.assign_strategy("second", rng)
            assert second != first and p2 == d2[second] == 1 and sum(d2.values()) == 1
            assert arb.last_pair["id"] == pair["id"] and arb.last_pair["position"] == 2
            arb.discard("second")
            assert not arb._open_pairs and not arb._decision_to_pair
    for name in counts:
        assert counts[name]/10000 == pytest.approx(dist[name], abs=.009)


@pytest.mark.parametrize("policy", ["routeforge_meta", "routeforge_sga", "discounted_tracker"])
def test_logged_distribution_conditioned_on_eligibility(policy):
    app = create_app(warm_start=False)
    state = app.state.rf
    for n in (1, 2, 4):
        allowed = state.registry.model_names[:n]
        for _ in range(12):
            decision = TestClient(app).post("/v1/route", headers=HEADERS, json={
                "prompt": "hello", "allowed_models": allowed, "policy_override": policy}).json()
            rec, _, event = state.store.get_decision(decision["decision_id"])
            assert set(rec["model_probabilities"]) <= set(allowed)
            assert sum(rec["model_probabilities"].values()) == pytest.approx(1)
            assert rec["model_probabilities"][rec["selected_model"]] == pytest.approx(event.model_propensity)
            assert event.eligible_indices == tuple(range(n))
            assert event.conditional_model_propensity == decision["conditional_model_propensity"]
            assert rec["strategy_probabilities"][event.assigned_strategy] == event.strategy_propensity


def test_support_is_required_for_every_target_action():
    actions = np.zeros(20, dtype=int)
    args = (actions, np.ones(20), np.ones(20), actions.copy(), np.zeros((20, 2)))
    probs = np.tile([1., 0.], (20, 1))
    assert not off_policy_sndr(*args)["available"]
    assert off_policy_sndr(*args, action_probabilities=probs)["sndr_estimate"] == 1
    assert not off_policy_sndr(*args, observed_mask=actions.astype(bool), action_probabilities=probs)["available"]
    args[3][0] = 1
    assert off_policy_sndr(*args, action_probabilities=probs)["unsupported_rows"] == 1


def test_rollback_allows_same_signed_retry_after_restart(tmp_path, monkeypatch):
    path = tmp_path / "recovery.sqlite3"
    app = create_app(warm_start=False, db_path=path)
    state = app.state.rf
    client = TestClient(app)
    decision = client.post("/v1/route", headers=HEADERS, json={"prompt": "test retry"}).json()
    payload = dict(decision_id=decision["decision_id"], model_name=decision["selected_model"],
                   decision_token=decision["decision_token"], idempotency_key="retry", observed_quality=.8)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(type(state.meta_policy), "observe_bandit", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            client.post("/v1/feedback", headers=HEADERS, json=payload)
    assert state.sga_policy.n_updates == 0
    assert not state.store.get_decision(payload["decision_id"])[0]["feedback_received"]
    state.store.close()
    app = create_app(warm_start=False, db_path=path)
    client = TestClient(app)
    assert client.post("/v1/feedback", headers=HEADERS, json=payload).status_code == 200
    assert client.post("/v1/feedback", headers=HEADERS, json=payload).status_code == 409
    assert app.state.rf.sga_policy.n_updates == 1
    app.state.rf.store.close()


def test_dry_runs_are_not_learning_data():
    app = create_app(warm_start=False)
    client = TestClient(app)
    answer = client.post("/v1/chat/completions", headers=HEADERS,
                         json={"messages": [{"role": "user", "content": "hello"}]}).json()["routeforge"]
    feedback = dict(decision_id=answer["decision_id"], model_name=answer["executed_model"],
                    decision_token=answer["decision_token"], idempotency_key="dry-run", observed_quality=1)
    assert client.post("/v1/feedback", headers=HEADERS, json=feedback).status_code == 409
    assert app.state.rf.sga_policy.n_updates == 0


def test_pickle_refuses_unknown_bytes(tmp_path):
    (tmp_path / "routerbench_0shot.pkl").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="digest"):
        load_routerbench(tmp_path)


def test_pending_pair_survives_restart_and_closes_out_of_order(tmp_path):
    db = tmp_path / "pair.sqlite3"
    app = create_app(warm_start=False, db_path=db)
    client = TestClient(app)
    for _ in range(90):
        first = client.post("/v1/route", headers=HEADERS, json={"prompt": "pair"}).json()
        if first["pair"]:
            break
    assert first["pair"]["position"] == 1
    app.state.rf.store.close()
    app = create_app(warm_start=False, db_path=db)
    client = TestClient(app)
    second = client.post("/v1/route", headers=HEADERS, json={"prompt": "pair two"}).json()
    assert second["pair"]["id"] == first["pair"]["id"]
    assert second["pair"]["position"] == 2 and second["strategy_propensity"] == 1
    for d in (second, first):
        response = client.post("/v1/feedback", headers=HEADERS, json=dict(
            decision_id=d["decision_id"], model_name=d["selected_model"],
            decision_token=d["decision_token"], idempotency_key=d["decision_id"], observed_quality=.7))
        assert response.status_code == 200
    arb = app.state.rf.sga_policy.arbiter
    assert arb.monitor_only and app.state.rf.meta_policy.arbiter.monitor_only
    assert not arb._open_pairs and arb.cs_diff_vs_base[first["pair"]["challenger"]].n == 1
    app.state.rf.store.close()


def test_server_monitor_cannot_promote_from_selected_completions():
    state = create_app(warm_start=False).state.rf
    for learner in (state.sga_policy, state.meta_policy):
        arb = learner.arbiter
        arb.active_strategy = arb.baseline_strategy
        challenger = arb.challengers[0]
        cs = arb.cs_diff_vs_base[challenger]
        for _ in range(500):
            cs.update(1)
        assert cs.lcb() > 0
        arb.observe(challenger, 1, 1, "test", 501)
        assert arb.active_strategy == arb.baseline_strategy


def test_budget_activation_cannot_refund_an_unreserved_route():
    app = create_app(warm_start=False)
    state = app.state.rf
    client = TestClient(app)
    first = client.post("/v1/route", headers=HEADERS, json={"prompt": "pre-budget"}).json()
    state.store.set_tenant_budget("default", 1)
    second = client.post("/v1/route", headers=HEADERS, json={"prompt": "reserved"}).json()
    assert second["reserved_usd"] > 0
    response = client.post("/v1/feedback", headers=HEADERS, json=dict(
        decision_id=first["decision_id"], model_name=first["selected_model"],
        decision_token=first["decision_token"], idempotency_key="pre-budget", observed_quality=.7,
        observed_input_tokens=0, observed_output_tokens=0))
    assert response.status_code == 200
    assert state.store.get_tenant_budget("default")["spent_usd"] == pytest.approx(second["reserved_usd"])


def test_untrusted_web_origin_has_no_demo_access():
    client = TestClient(create_app(warm_start=False))
    response = client.options("/v1/chat/completions", headers={
        "Origin": "https://example.invalid", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "X-API-Key"})
    assert "access-control-allow-origin" not in response.headers


def test_stale_stage_fails_closed():
    from routeforge.experiments.run_phase2 import _check_stages
    current = dict(run_id="r", git_commit="abc", source_sha256="src", config_sha256="cfg",
                   dependencies={"numpy": "1"}, python_version="3.12",
                   xroutebench_manifest_sha256="x", routerbench_manifest_sha256="y")
    valid = {"provenance": current}
    _check_stages(current, valid)
    for key in current:
        with pytest.raises(ValueError, match=key):
            _check_stages(current, valid, {"provenance": {**current, key: "changed"}})
