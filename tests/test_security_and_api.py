"""API contract, security regression, feedback-binding, and replay tests."""

from fastapi.testclient import TestClient
from routeforge.api.app import create_app
from routeforge.security.guard import redact_text


def _client() -> TestClient:
    return TestClient(create_app(data_root=None, warm_start=False))


def test_health_ready_models():
    client = _client()
    assert client.get("/health").status_code == 200
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True
    m = client.get("/v1/models")
    assert m.status_code == 200
    assert len(m.json()["data"]) == 4


def test_auth_and_security_regressions():
    client = _client()
    # Unauthenticated request rejected
    assert client.post("/v1/route", json={"prompt": "Hello"}).status_code == 401

    # Valid route request
    r = client.post(
        "/v1/route",
        headers={"X-API-Key": "rf-demo-user-key"},
        json={"prompt": "Write a Python function to sort a list", "local_only": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["selected_model"] == "gpt-oss-20b"  # only local model
    assert "decision_token" in body
    assert "prompt" not in body  # raw prompt NOT echoed/stored

    # Regular user CANNOT submit feedback (role separation)
    fb_payload = {
        "decision_id": body["decision_id"],
        "model_name": body["selected_model"],
        "decision_token": body["decision_token"],
        "idempotency_key": "idem-0001",
        "observed_quality": 1.0,
    }
    assert client.post("/v1/feedback", headers={"X-API-Key": "rf-demo-user-key"}, json=fb_payload).status_code == 401

    # Forged decision token rejected
    bad_tok = dict(fb_payload, decision_token="forged_token_123")
    assert client.post("/v1/feedback", headers={"X-API-Key": "rf-demo-feedback-key"}, json=bad_tok).status_code == 403

    # Model binding mismatch rejected
    bad_mod = dict(fb_payload, model_name="cogito-v2-1-671b")
    assert client.post("/v1/feedback", headers={"X-API-Key": "rf-demo-feedback-key"}, json=bad_mod).status_code == 403

    # Valid authenticated, bound feedback accepted
    ok_fb = client.post("/v1/feedback", headers={"X-API-Key": "rf-demo-feedback-key"}, json=fb_payload)
    assert ok_fb.status_code == 200
    assert ok_fb.json()["accepted"] is True

    # Duplicate idempotency key rejected (409 Conflict)
    dup_fb = client.post("/v1/feedback", headers={"X-API-Key": "rf-demo-feedback-key"}, json=fb_payload)
    assert dup_fb.status_code == 409

    # Regular user CANNOT rollback policies
    assert client.post("/v1/policies/rollback", headers={"X-API-Key": "rf-demo-user-key"}, json={"version_id": "warm_start"}).status_code == 401
    # Admin CAN rollback policies
    rb = client.post("/v1/policies/rollback", headers={"X-API-Key": "rf-demo-admin-key"}, json={"version_id": "warm_start"})
    assert rb.status_code == 200
    assert rb.json()["rolled_back"] is True


def test_openai_compatible_chat_and_replay():
    client = _client()
    r = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer rf-demo-user-key"},
        json={"messages": [{"role": "user", "content": "Explain binary search"}]},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["routeforge"]["execution_mode"] == "offline_dry_run"

    rep = client.post(
        "/v1/replay",
        headers={"X-API-Key": "rf-demo-user-key"},
        json={"candidate_policy": "honest_best_fixed"},
    )
    assert rep.status_code == 200
    assert rep.json()["n_records"] >= 1


def test_secret_redaction():
    s = "Call with sk-abc12345678901234567 and email alice@example.com"
    red = redact_text(s)
    assert "sk-abc" not in red
    assert "alice@example.com" not in red
    assert "[REDACTED]" in red
