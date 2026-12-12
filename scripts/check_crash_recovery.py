"""Kill a worker after each write/update and retry the original signed request."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastapi.testclient import TestClient
from routeforge.api.app import create_app

HEADERS = {"X-API-Key": "rf-demo-admin-key"}
STAGES = ("store.record_feedback_atomic", "store.reconcile_budget_delta", "sga_policy.arbiter.observe",
          "sga_policy.observe_bandit", "meta_policy.observe_bandit", "tracker_policy.observe_bandit",
          "store.save_checkpoint", "store.save_runtime", "ack")


def post(client, route, payload):
    response = client.post("/v1/" + route, headers=HEADERS, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def worker(path, stage, did, token, model):
    app = create_app(warm_start=False, db_path=path)
    state = app.state.rf
    if stage != "ack":
        target = state
        *attrs, method = stage.split(".")
        for attr in attrs:
            target = getattr(target, attr)
        original = getattr(target, method)

        def stop(*args, **kwargs):
            original(*args, **kwargs)
            os._exit(73)

        setattr(target, method, stop)
    post(TestClient(app), "feedback", payload(did, token, model))
    if stage == "ack":
        os._exit(73)
    raise AssertionError("did not reach " + stage)


def payload(did, token, model):
    return dict(decision_id=did, decision_token=token, model_name=model,
                idempotency_key="crash-check", observed_quality=0.8,
                observed_input_tokens=250, observed_output_tokens=120)


def checkpoint_rows(store):
    # Read raw blobs so even changes outside the public checkpoint metadata count.
    return [tuple(row) for row in store._conn.execute(
        "SELECT * FROM checkpoints ORDER BY version_id"
    )]


def check(directory):
    path = directory / "test.sqlite3"
    app = create_app(warm_start=False, db_path=path)
    state = app.state.rf
    state.store.set_tenant_budget("default", 1.0)
    decision = post(TestClient(app), "route", {"prompt": "test retry"})
    args = [decision[k] for k in ("decision_id", "decision_token", "selected_model")]
    reserved = state.store.get_tenant_budget("default")
    before = state.store.load_runtime()
    versions = checkpoint_rows(state.store)
    assert before[1] and versions
    state.store.close()
    for stage in STAGES:
        run = subprocess.run([sys.executable, __file__, str(path), stage, *args], timeout=240)
        assert run.returncode == 73, (stage, run.returncode)
        app = create_app(warm_start=False, db_path=path)
        state = app.state.rf
        committed = stage == "ack"
        assert state.store.get_decision(args[0])[0]["feedback_received"] == committed
        assert state.sga_policy.n_updates == state.meta_policy.step == state.tracker_policy.t == int(committed)
        if not committed:
            # Includes both arbiters, pending assignments, registry, and policy RNGs.
            assert state.store.load_runtime() == before, stage
            assert checkpoint_rows(state.store) == versions, stage
            assert state.store.get_tenant_budget("default") == reserved
        else:
            assert state.generation == before[0] + 1
            after = state.store.load_runtime()
            saved_versions = checkpoint_rows(state.store)
            assert TestClient(app).post("/v1/feedback", headers=HEADERS, json=payload(*args)).status_code == 409
            assert state.store.load_runtime() == after
            assert checkpoint_rows(state.store) == saved_versions
            reference = create_app(warm_start=False)
            expected = reference.state.rf
            expected.store.set_tenant_budget("default", 1.0)
            client = TestClient(reference)
            d = post(client, "route", {"prompt": "test retry"})
            post(client, "feedback", payload(d["decision_id"], d["decision_token"], d["selected_model"]))
            assert state.store.get_tenant_budget("default") == expected.store.get_tenant_budget("default")
            for name in ("sga_policy", "meta_policy", "tracker_policy"):
                for key, value in vars(getattr(expected, name)).items():
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(getattr(getattr(state, name), key), value)
            assert state.sga_policy.rng.bit_generator.state == expected.sga_policy.rng.bit_generator.state
        state.store.close()
        print(stage, "OK", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*sys.argv[1:])
    else:
        with TemporaryDirectory() as tmp:
            check(Path(tmp))
