"""Exercise the API across forced exits around irreversible provider dispatch."""
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from routeforge.api.app import create_app
from routeforge.inference.providers import InferenceResult, RoutedInferenceExecutor

HEADERS = {"X-API-Key": "rf-demo-admin-key", "Idempotency-Key": "retry"}
BODY = {"messages": [{"role": "user", "content": "test"}], "policy_override": "cheapest"}


class Provider:
    execution_mode = "mock"

    def generate(self, model, messages, **kwargs):
        return InferenceResult(model, model, "OK", 10, 5, 15, 1, self.execution_mode)


def worker(db, stage):
    app = create_app(warm_start=False, db_path=db,
                     inference_executor=RoutedInferenceExecutor(default_backend=Provider()))
    state = app.state.rf
    state.store.set_tenant_budget("default", 1.)
    state.registry.update_pricing("gpt-oss-20b", 0.1, 0.2, source="fixture")
    if stage != "ack":
        method = "meter" if stage == "meter" else "dispatch"
        original = getattr(state.ledger, method)

        def stop(*args, **kwargs):
            if stage != "reserved":
                original(*args, **kwargs)
            os._exit(73)

        setattr(state.ledger, method, stop)
    assert TestClient(app).post("/v1/chat/completions", headers=HEADERS, json=BODY).status_code == 200
    assert stage == "ack"
    os._exit(73)


def check(folder):
    for stage in ("reserved", "dispatch", "meter", "ack"):
        db = folder / (stage+".sqlite3")
        child = subprocess.run([sys.executable, __file__, str(db), stage], timeout=240)
        assert child.returncode == 73
        app = create_app(warm_start=False, db_path=db)
        state = app.state.rf
        charge, = state.ledger.report()
        did = charge["decision_id"]
        expected = {"reserved": "reserved", "dispatch": "dispatched", "meter": "dispatched", "ack": "metered"}
        assert charge["status"] == expected[stage]
        record = state.store.get_decision(did)[0]
        assert ("execution" in record) == (stage == "ack")
        assert state.registry.get("gpt-oss-20b").pricing.input_per_1m == 0.1
        assert state.sga_policy.checkpoint_ids and state.sga_policy.arbiter.monitor_only
        assert abs(state.store.get_tenant_budget("default")["spent_usd"] - charge["accounted_usd"]) < 1e-12
        retry = TestClient(app).post("/v1/chat/completions", headers=HEADERS, json=BODY)
        assert retry.status_code == 409 and retry.json()["detail"]["decision_id"] == did
        assert state.store.count_decisions() == 1
        # Simulate passage beyond the dispatch deadline without sleeping.
        with state.store.transaction():
            state.store._conn.execute("UPDATE charges SET deadline=?", (time.time()-1,))
        if stage == "reserved":
            assert state.ledger.expire() == 1
        else:
            assert state.ledger.expire() == 0
            assert state.ledger.settle(did, 0, "invoice", 0.0)
            assert not state.ledger.settle(did, 0, "invoice", 0.0)
        assert state.store.get_tenant_budget("default")["spent_usd"] < 1e-12
        state.store.close()
        print(stage, "OK", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*sys.argv[1:])
    else:
        with TemporaryDirectory() as tmp:
            check(Path(tmp))
