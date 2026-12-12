"""Loopback-only Studio demo using installed Ollama models. No downloads."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.staticfiles import StaticFiles
import uvicorn

from routeforge.api.app import create_app
from routeforge.inference.providers import OllamaBackend, RoutedInferenceExecutor
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot
from starlette.middleware.trustedhost import TrustedHostMiddleware

MODELS = ("qwen2.5:0.5b", "qwen2.5:1.5b")


def build(db, outage=False, *, frozen=True):
    backend = OllamaBackend(base_url="http://127.0.0.1:11434",
                            options=dict(num_gpu=0, num_thread=2, num_ctx=1024, seed=41))
    if not set(MODELS).issubset(backend.list_installed_models()):
        raise RuntimeError(f"Local Ollama must already serve {MODELS}")
    registry = ModelRegistry([ModelSpec(name, "Ollama", name, name.split(":")[1],
                              PricingSnapshot(0, 0), context_window=1024, supports_tools=False, is_local=True, data_residency="local")
                              for name in MODELS])
    overrides = {MODELS[0]: OllamaBackend(model_map={MODELS[0]: "routeforge-deliberately-missing:0"})} if outage else {}
    app = create_app(custom_registry=registry, db_path=db, frozen=frozen,
                     inference_executor=RoutedInferenceExecutor(overrides, default_backend=backend))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/studio", StaticFiles(directory="dashboard", html=True), name="studio")
    return app


def smoke():
    from fastapi.testclient import TestClient
    headers = {"X-API-Key": "rf-demo-admin-key"}
    with TemporaryDirectory() as tmp, ExitStack() as cleanup:
        db = Path(tmp) / "smoke.sqlite3"
        app = build(db, outage=True, frozen=False)
        cleanup.callback(app.state.rf.store.close)
        client = TestClient(app, base_url="http://127.0.0.1")
        assert client.get("/ready").json()["ready"]
        assert "RouteForge Studio" in client.get("/studio/").text
        assert client.get("/studio/studio.css").status_code == 200
        assert client.get("/ready", headers={"Host": "invalid.example"}).status_code == 400
        res = client.post("/v1/chat/completions", headers=headers, json={
            "messages": [{"role": "user", "content": "What is 2 + 2? Return only the integer."}],
            "timeout_s": 120, "policy_override": "cheapest", "temperature": 0, "max_tokens": 16, "local_only": True,
        })
        res.raise_for_status()
        body = res.json()
        trace = body["routeforge"]
        assert trace["fallback_used"] and trace["executed_model"] == MODELS[1]
        assert trace["execution_mode"] == "live_local_ollama"
        quality = float(body["choices"][0]["message"]["content"].strip() == "4")
        app.state.rf.store.close()
        restarted = build(db, frozen=False)
        cleanup.callback(restarted.state.rf.store.close)
        client = TestClient(restarted, base_url="http://127.0.0.1")
        feedback = client.post("/v1/feedback", headers=headers, json={
            "decision_id": trace["decision_id"], "model_name": trace["executed_model"],
            "decision_token": trace["decision_token"], "idempotency_key": "live-retry",
            "observed_quality": quality})
        feedback.raise_for_status()
        assert feedback.json()["total_updates"] == 1
        assert feedback.json()["evaluated_model"] == trace["executed_model"]
        print(json.dumps(dict(installed=list(MODELS), intended=trace["attempts"][0]["model"],
                              attempts=trace["attempts"], executed=trace["executed_model"],
                              answer=body["choices"][0]["message"]["content"], usage=body["usage"],
                              exact_score=quality, feedback_after_restart=feedback.json()), indent=2))



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--db", default="local-demo.sqlite3")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        uvicorn.run(build(args.db), host="127.0.0.1", port=8000)
