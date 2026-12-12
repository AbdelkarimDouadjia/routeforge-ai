"""Phase 2 production engineering tests: multi-threaded concurrency, SQLite durability,
exactly-once feedback, decision-time pricing snapshots, tenant budgets, and live HTTP fallback.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from routeforge.api.app import create_app
from routeforge.inference.providers import OpenAICompatibleBackend, RoutedInferenceExecutor


def _start_local_openai_server(reply_prefix: str, fail: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_POST(self):
            if fail:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"backend_unavailable"}')
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = {
                "id": "cmpl-test",
                "object": "chat.completion",
                "model": body.get("model", "local-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"{reply_prefix}: OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}"


def test_concurrent_routing_no_shared_weight_mutation(tmp_path: Path):
    """8 concurrent threads sending opposing (alpha, beta) weights must never corrupt each other."""
    app = create_app(warm_start=False, db_path=tmp_path / "concurrent.sqlite3")
    client = TestClient(app)

    def _worker(i: int):
        if i % 2 == 0:
            qw, cw = 1.0, 0.0
        else:
            qw, cw = 0.2, 0.8
        r = client.post(
            "/v1/route",
            headers={"X-API-Key": "rf-demo-admin-key"},
            json={"prompt": f"Solve algebra problem #{i}: x^2 + {i}x = 0", "quality_weight": qw, "cost_weight": cw},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["objective_weights"]["quality_weight"] == qw
        assert body["objective_weights"]["cost_weight"] == cw
        return body

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(40)))

    assert len(results) == 40
    # Shared policy defaults must remain completely untouched
    assert app.state.rf.sga_policy.alpha == 0.8
    assert app.state.rf.sga_policy.beta == 0.2
    assert app.state.rf.store.count_decisions() == 40


def test_sqlite_persistence_and_exactly_once_feedback_and_pricing_snapshot(tmp_path: Path):
    """Verify decisions survive restart, duplicate decision_id feedback is blocked even with new idempotency key,
    and feedback cost uses decision-time pricing snapshot after a 100x price hike."""
    db_file = tmp_path / "durable.sqlite3"
    app1 = create_app(warm_start=False, db_path=db_file)
    c1 = TestClient(app1)

    r = c1.post(
        "/v1/route",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={"prompt": "Write a Python binary search.", "quality_weight": 0.8, "cost_weight": 0.2},
    )
    assert r.status_code == 200
    dec = r.json()
    did = dec["decision_id"]
    sel = dec["selected_model"]
    tok = dec["decision_token"]

    # Record expected cost at decision-time pricing
    sp_before = app1.state.rf.registry.get(sel)
    expected_cost = (200.0 * sp_before.pricing.input_per_1m + 100.0 * sp_before.pricing.output_per_1m) / 1e6

    # Hike price 100x BEFORE feedback arrives!
    r_hike = c1.post(
        "/v1/admin/models/update",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={"model_name": sel, "input_per_1m": sp_before.pricing.input_per_1m * 100.0, "output_per_1m": sp_before.pricing.output_per_1m * 100.0},
    )
    assert r_hike.status_code == 200

    # Submit feedback -> MUST attribute using decision-time pricing snapshot!
    r_fb = c1.post(
        "/v1/feedback",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={
            "decision_id": did,
            "model_name": sel,
            "decision_token": tok,
            "idempotency_key": "idem-first",
            "observed_quality": 1.0,
            "observed_input_tokens": 200.0,
            "observed_output_tokens": 100.0,
        },
    )
    assert r_fb.status_code == 200, r_fb.text
    fb_body = r_fb.json()
    assert fb_body["cost_basis"] == "decision_pricing_snapshot"
    assert abs(fb_body["observed_cost_usd"] - expected_cost) < 1e-6

    # Attempt SECOND feedback for the SAME decision_id with a DIFFERENT idempotency_key -> HTTP 409!
    r_fb2 = c1.post(
        "/v1/feedback",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={
            "decision_id": did,
            "model_name": sel,
            "decision_token": tok,
            "idempotency_key": "idem-second-different-key",
            "observed_quality": 0.0,
            "observed_input_tokens": 200.0,
            "observed_output_tokens": 100.0,
        },
    )
    assert r_fb2.status_code == 409
    assert r_fb2.json()["detail"]["reason"] == "duplicate_decision_feedback"

    # Restart service pointing at the same SQLite DB -> decision and checkpoint survive!
    app1.state.rf.store.close()
    app2 = create_app(warm_start=False, db_path=db_file)
    c2 = TestClient(app2)
    r_get = c2.get(f"/v1/decisions/{did}", headers={"X-API-Key": "rf-demo-admin-key"})
    assert r_get.status_code == 200
    assert r_get.json()["decision_id"] == did
    assert r_get.json()["feedback_received"] is True

    r_rb = c2.post(
        "/v1/policies/rollback",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={"version_id": "warm_start"},
    )
    assert r_rb.status_code == 200
    app2.state.rf.store.close()


def test_strict_per_tenant_budget_enforcement(tmp_path: Path):
    app = create_app(warm_start=False, db_path=tmp_path / "budget.sqlite3")
    client = TestClient(app)

    # Set tiny budget for default tenant (used by rf-demo-user-key)
    r_set = client.post(
        "/v1/admin/tenants/budget",
        headers={"X-API-Key": "rf-demo-admin-key"},
        json={"tenant_id": "default", "max_spend_usd": 1e-9},
    )
    assert r_set.status_code == 200

    r_route = client.post(
        "/v1/route",
        headers={"X-API-Key": "rf-demo-user-key"},
        json={"prompt": "Explain transformers."},
    )
    assert r_route.status_code == 402
    assert r_route.json()["detail"]["error"] == "tenant_budget_exceeded"


def test_real_openai_compatible_backend_and_automatic_fallback(tmp_path: Path):
    """Demonstrates real HTTP completion forwarding AND automatic fallback when primary backend fails."""
    srv_fail, url_fail = _start_local_openai_server("PRIMARY", fail=True)
    srv_ok, url_ok = _start_local_openai_server("SECONDARY_LIVE", fail=False)
    try:
        # Attach failing backend to all models except one healthy backup backend
        b_fail = OpenAICompatibleBackend(base_url=url_fail)
        b_ok = OpenAICompatibleBackend(base_url=url_ok)
        executor = RoutedInferenceExecutor(
            model_backends={
                "gpt-oss-20b": b_fail,
                "llama-4-maverick": b_fail,
                "qwen3-coder-next": b_fail,
                "cogito-v2-1-671b": b_ok,
            },
            default_backend=b_ok,
        )
        app = create_app(warm_start=False, db_path=tmp_path / "live.sqlite3", inference_executor=executor)
        client = TestClient(app)

        r = client.post(
            "/v1/chat/completions",
            headers={"X-API-Key": "rf-demo-admin-key"},
            json={
                "messages": [{"role": "user", "content": "What is 2 + 2?"}],
                "quality_weight": 0.8,
                "cost_weight": 0.2,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["routeforge"]["execution_mode"] == "live_openai_compatible"
        assert body["choices"][0]["message"]["content"] == "SECONDARY_LIVE: OK"
        assert body["usage"]["total_tokens"] == 27
        assert body["routeforge"]["executed_model"] == "cogito-v2-1-671b"
        trace = body["routeforge"]
        assert trace["routed_model"] != trace["executed_model"]
        assert trace["fallback_used"] is True
        state = app.state.rf
        before = state.meta_policy.arm_n.copy()
        sga_before = state.sga_policy.arm_n.copy()
        tracker_before = state.tracker_policy.n_eff.copy()
        headers = {"X-API-Key": "rf-demo-admin-key"}
        feedback = client.post("/v1/feedback", headers=headers, json={
            "decision_id": trace["decision_id"], "model_name": trace["executed_model"],
            "decision_token": trace["decision_token"], "idempotency_key": "fallback-test",
            "observed_quality": 1.0,
        })
        assert feedback.status_code == 200, feedback.text
        delta = state.meta_policy.arm_n - before * state.meta_policy.gamma_arm
        names = state.registry.model_names
        assert delta[names.index(trace["routed_model"])] == pytest.approx(0)
        assert delta[names.index(trace["executed_model"])] == pytest.approx(1)
        for change in (state.sga_policy.arm_n - sga_before * state.sga_policy.gamma_arm,
                       state.tracker_policy.n_eff - tracker_before * state.tracker_policy.gamma):
            assert change == pytest.approx(delta)
        assert not sum(state.sga_policy.arbiter.strategy_feedback_counts.values())
        assert not sum(state.meta_policy.arbiter.strategy_feedback_counts.values())
        rec = client.get("/v1/decisions/" + trace["decision_id"], headers=headers).json()
        assert rec["execution"]["model"] == trace["executed_model"]
        assert rec["execution"]["attempts"] == trace["attempts"]
        assert rec["observed_cost_usd"] == pytest.approx(27 * 1.25 / 1e6)
        assert state.replay_engine.records[-1].observed_utility is None
    finally:
        srv_fail.shutdown()
        srv_ok.shutdown()
