"""Per-attempt accounting uses fake provider responses and the actual SQLite API."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from routeforge.api.app import create_app
from routeforge.inference.providers import InferenceResult, RoutedInferenceExecutor

HEADERS = {"X-API-Key": "rf-demo-admin-key"}
BODY = {"messages": [{"role": "user", "content": "hello"}], "policy_override": "cheapest"}
CHAT = "/v1/chat/completions"
SETTLE = "/v1/admin/charges/settle"


class Fake:
    execution_mode = "mock"

    def __init__(self, failures=0, estimated=False):
        self.failures = failures
        self.calls = []
        self.estimated = estimated

    def generate(self, model, messages, **kwargs):
        self.calls.append(model)
        if len(self.calls) <= self.failures:
            raise TimeoutError("do not persist raw provider text")
        return InferenceResult(model, model, "OK", 10, 5, 15, 1, self.execution_mode,
                               usage_estimated=self.estimated)


def service(provider, budget=1, **kwargs):
    app = create_app(warm_start=False, inference_executor=RoutedInferenceExecutor(default_backend=provider), **kwargs)
    state = app.state.rf
    state.store.set_tenant_budget("default", budget)
    return TestClient(app, headers=HEADERS), state


def spent(state):
    return state.store.get_tenant_budget("default")["spent_usd"]


def test_multiple_timeouts_invoice_before_delayed_feedback(tmp_path):
    db = tmp_path / "settlement.sqlite3"
    provider = Fake(2)
    client, state = service(provider, db_path=db)
    res = client.post(CHAT, json=BODY, headers={"Idempotency-Key": "first"})
    assert res.status_code == 200, res.text
    trace = res.json()["routeforge"]
    did = trace["decision_id"]
    rows = trace["settlement"]
    assert [r["model"] for r in rows] == provider.calls
    assert [r["status"] for r in rows] == ["unreconciled", "unreconciled", "metered"]
    assert [r["error"] for r in rows] == ["TimeoutError", "TimeoutError", None]
    assert spent(state) == pytest.approx(sum(r["accounted_usd"] for r in rows))
    assert rows[-1]["accounted_usd"] == trace["registry_cost_usd"]
    assert not state.store.get_decision(did)[0]["feedback_received"]
    state.store.close()

    client, state = service(provider, db_path=db)
    assert client.post(CHAT, json=BODY, headers={"Idempotency-Key": "first"}).status_code == 409
    assert len(provider.calls) == 3
    for i, amount in enumerate((0., .0001, .0002)):
        payload = dict(decision_id=did, attempt=i, amount_usd=amount, receipt=str(i))
        assert client.post(SETTLE, json=payload).json()["applied"]
        assert not client.post(SETTLE, json=payload).json()["applied"]
        assert client.post(SETTLE, json=dict(payload, amount_usd=1.)).status_code == 409
    assert spent(state) == pytest.approx(.0003)
    assert not state.ledger.report()

    feedback = dict(decision_id=did, idempotency_key="late", decision_token=trace["decision_token"],
                    model_name=trace["executed_model"], observed_quality=.9)
    before = state.sga_policy.arm_n.copy()
    assert client.post("/v1/feedback", json=feedback).status_code == 200
    assert client.post("/v1/feedback", json=feedback).status_code == 409
    assert spent(state) == pytest.approx(.0003)
    delta = state.sga_policy.arm_n - state.sga_policy.gamma_arm * before
    for name in provider.calls:
        assert delta[state.registry.model_names.index(name)] == pytest.approx(float(name == provider.calls[-1]))
    record = state.store.get_decision(did)[0]
    assert record["selected_model"] == provider.calls[0]
    assert record["execution"]["execution_propensity"] is None
    assert not sum(state.sga_policy.arbiter.strategy_feedback_counts.values())
    state.store.close()


def test_no_fallback_without_remaining_authorization():
    provider = Fake(4)
    client, state = service(provider)
    assert client.post(CHAT, json=dict(BODY, max_authorized_cost_usd=0.)).status_code == 402
    assert not provider.calls
    assert state.store.count_decisions() == 0
    response = client.post(CHAT, json=dict(BODY, max_authorized_cost_usd=.01))
    assert response.status_code == 402 and len(provider.calls) == 1
    did = response.json()["detail"]["decision_id"]
    assert spent(state) > 0
    assert client.post(f"/v1/admin/charges/{did}/cancel").status_code == 409
    assert state.ledger.report(did)[0]["status"] == "unreconciled"


def test_concurrent_holds_and_invoices_are_serialized():
    provider = Fake(estimated=True)
    client, state = service(provider, .01)
    with ThreadPoolExecutor(max_workers=5) as pool:
        replies = list(pool.map(lambda i: client.post(CHAT, json=BODY), range(10)))
    assert sorted(r.status_code for r in replies) == [200] + [402]*9
    row, = state.ledger.report()
    assert row["status"] == "unreconciled" and row["accounted_usd"] == row["authorized_usd"]
    payload = dict(decision_id=row["decision_id"], attempt=0, receipt="only", amount_usd=.001)
    with ThreadPoolExecutor(max_workers=5) as pool:
        applied = list(pool.map(lambda i: client.post(SETTLE, json=payload).json()["applied"], range(10)))
    assert sum(applied) == 1
    assert spent(state) == pytest.approx(.001)


def test_dry_run_and_frozen_mode():
    provider = Fake()
    client, state = service(provider, frozen=True)
    assert client.get("/ready").json()["active_mode"] == "PRICE_AWARE_FIXED"
    assert client.get("/v1/policies").json()["active_policy"]["policy"] == state.price_fixed_policy.name
    assert client.post(CHAT, json=BODY).status_code == 409
    body = dict(BODY, policy_override=None)
    assert client.post(CHAT, json=dict(body, dry_run=True)).status_code == 200
    assert spent(state) == 0 and not provider.calls
    trace = client.post(CHAT, json=body).json()["routeforge"]
    payload = dict(decision_id=trace["decision_id"], model_name=trace["executed_model"],
                   decision_token=trace["decision_token"], idempotency_key="frozen", observed_quality=.5)
    assert not client.post("/v1/feedback", json=payload).json()["learning"]
    assert state.sga_policy.n_updates == state.tracker_policy.t == state.meta_policy.step == 0


def test_activation_adopts_pending_holds_and_blocks_new_calls(tmp_path):
    provider = Fake(estimated=True)
    db = tmp_path / "late-budget.sqlite3"
    executor = RoutedInferenceExecutor(default_backend=provider)
    app = create_app(warm_start=False, inference_executor=executor, db_path=db)
    client = TestClient(app, headers=HEADERS)
    row, = client.post(CHAT, json=BODY).json()["routeforge"]["settlement"]
    assert row["accounted_usd"] == 0 < row["authorized_usd"]
    cap = row["authorized_usd"]
    for _ in range(2):
        response = client.post("/v1/admin/tenants/budget", json={"tenant_id": "default", "max_spend_usd": cap})
        assert response.json()["budget"]["spent_usd"] == pytest.approx(cap)
    app.state.rf.store.close()
    app = create_app(warm_start=False, inference_executor=executor, db_path=db)
    client = TestClient(app, headers=HEADERS)
    assert spent(app.state.rf) == pytest.approx(cap)
    assert client.post(CHAT, json=BODY).status_code == 402
    assert len(provider.calls) == 1
    receipt = dict(decision_id=row["decision_id"], attempt=0, amount_usd=0, receipt="zero")
    assert client.post(SETTLE, json=receipt).json()["applied"]
    assert spent(app.state.rf) == pytest.approx(0)
    app.state.rf.store.close()


@pytest.mark.parametrize("usage", [{}, {"observed_input_tokens": 0}, {"observed_output_tokens": 0}])
def test_incomplete_external_usage_preserves_hold(usage):
    client, state = service(Fake())
    d = client.post("/v1/route", json={"prompt": "usage unknown"}).json()
    assert d["reserved_usd"] > 0
    payload = dict(decision_id=d["decision_id"], model_name=d["selected_model"],
                   decision_token=d["decision_token"], idempotency_key="quality",
                   observed_quality=.8, **usage)
    response = client.post("/v1/feedback", json=payload)
    assert response.status_code == 200
    row, = state.ledger.report()
    assert row["status"] == "unreconciled"
    assert response.json()["usage_estimated"]
    assert row["accounted_usd"] == d["reserved_usd"] == spent(state)
    receipt = dict(decision_id=d["decision_id"], attempt=0, amount_usd=.001, receipt="verified")
    assert client.post(SETTLE, json=receipt).json()["applied"]
    assert spent(state) == pytest.approx(.001)
    state.store.close()


def test_cancel_before_dispatch_cannot_be_resent(monkeypatch):
    provider = Fake()
    client, state = service(provider)
    dispatch = state.ledger.dispatch

    def cancel_first(did, *args):
        state.ledger.cancel(did)
        dispatch(did, *args)

    monkeypatch.setattr(state.ledger, "dispatch", cancel_first)
    headers = {"Idempotency-Key": "cancel-first"}
    denied = client.post(CHAT, json=BODY, headers=headers)
    assert denied.status_code == 402
    did = denied.json()["detail"]["decision_id"]
    assert state.ledger.report(did)[0]["status"] == "canceled"
    assert client.post(CHAT, json=BODY, headers=headers).status_code == 409
    assert client.post(SETTLE, json=dict(decision_id=did, attempt=0, amount_usd=1,
                                         receipt="invalid")).status_code == 409
    assert not provider.calls and spent(state) == 0
    state.store.close()


def test_excess_invoice_debits_once_and_blocks_subsequent_dispatch():
    provider = Fake()
    client, state = service(provider)
    ids = [client.post(CHAT, json=BODY).json()["routeforge"]["decision_id"] for _ in range(2)]
    remaining = state.ledger.report(ids[1])[0]["accounted_usd"]
    invoice = dict(decision_id=ids[0], attempt=0, amount_usd=1.1, receipt="unique")
    assert client.post(SETTLE, json=invoice).json()["applied"]
    assert client.post(SETTLE, json=dict(invoice, decision_id=ids[1])).status_code == 409
    assert spent(state) == pytest.approx(1.1 + remaining)
    assert client.post(CHAT, json=BODY).status_code == 402
    assert len(provider.calls) == 2
    state.store.close()
