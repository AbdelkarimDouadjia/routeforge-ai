from fastapi.testclient import TestClient

from routeforge.api.app import create_app


def test_readiness_omits_local_path(tmp_path):
    app = create_app(warm_start=False, frozen=True, db_path=tmp_path / "private.sqlite3")
    try:
        body = TestClient(app).get("/ready").json()
        assert body["persistence"] == "sqlite"
        assert "private.sqlite3" not in str(body)
        assert not body["automatic_strategy_switching"]
        assert body["routing_mode"] == "frozen_price_aware"
    finally:
        app.state.rf.store.close()


def test_local_request_limits_precede_decision():
    app = create_app(warm_start=False)
    client = TestClient(app, headers={"X-API-Key": "rf-demo-user-key"})
    message = {"role": "user", "content": "test"}
    try:
        for update in ({"max_tokens": 65537}, {"messages": [message]*257}, {"temperature": -1}):
            body = {"messages": [message], **update}
            assert client.post("/v1/chat/completions", json=body).status_code == 422
        assert app.state.rf.store.count_decisions() == 0
    finally:
        app.state.rf.store.close()
