"""Real end-to-end live local multi-LLM execution demonstration for RouteForge AI.

Launches two genuinely distinct open-weights local LLMs via llama.cpp's `llama-server`
(OpenAI-compatible HTTP API, zero paid API keys, zero GPU):
  1. `smollm2-135m-local`  (SmolLM2-135M-Instruct Q4_K_M, port 18081)
  2. `qwen2.5-0.5b-local`  (Qwen2.5-0.5B-Instruct Q4_K_M, port 18082)

Demonstrates through RouteForge's actual FastAPI `/v1/chat/completions` & `/v1/feedback`:
  - Real routed LLM text generation with real token accounting & latency
  - Deterministic automated outcome verification feeding online bandit learning
  - Live backend outage & automatic fallback recovery when one server terminates
  - Clear provenance separation (`execution_mode: "live_openai_compatible"`)
"""

from __future__ import annotations

import json
import os
import shutil
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from fastapi.testclient import TestClient

from routeforge.api.app import create_app
from routeforge.inference.providers import OpenAICompatibleBackend, RoutedInferenceExecutor
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot

LLAMA_SERVER = Path(os.getenv("ROUTEFORGE_LLAMA_SERVER") or shutil.which("llama-server") or "llama-server")
MODELS_DIR = Path(os.getenv("ROUTEFORGE_MODELS_DIR", "models"))
MODEL_SMALL = MODELS_DIR / "SmolLM2-135M-Instruct-Q4_K_M.gguf"
MODEL_STRONG = MODELS_DIR / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
OUT_PATH = Path("results/live_local_inference_demo.json")


def _wait_health(base_url: str, timeout_s: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"llama-server at {base_url} did not become healthy within {timeout_s}s")


def _start_server(model_path: Path, port: int) -> subprocess.Popen:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "1024",
        "-t", "2",
        "--log-disable",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _eval_contains(substr: str) -> Callable[[str], float]:
    def _fn(text: str) -> float:
        return 1.0 if substr.lower() in text.lower() else 0.0
    return _fn


def _eval_json_key(key: str) -> Callable[[str], float]:
    def _fn(text: str) -> float:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return 0.0
        try:
            obj = json.loads(m.group(0))
            return 1.0 if isinstance(obj, dict) and key in obj else 0.0
        except Exception:
            return 0.0
    return _fn


TASKS: List[Tuple[str, str, Callable[[str], float]]] = [
    ("factual_1", "What is the capital of France? Answer with the city name.", _eval_contains("paris")),
    ("factual_2", "What is the chemical symbol for water? Answer concisely.", _eval_contains("h2o")),
    ("math_1", "Compute 17 * 6. State the exact integer answer.", _eval_contains("102")),
    ("math_2", "If a train travels 120 km in 2 hours, what is its average speed in km/h?", _eval_contains("60")),
    ("json_1", 'Return a valid JSON object with a single key "status" set to "ok". Output JSON only.', _eval_json_key("status")),
    ("code_1", "Write a one-line Python function named add(a, b) that returns a + b.", _eval_contains("def add")),
    ("factual_3", "Which planet is known as the Red Planet?", _eval_contains("mars")),
    ("math_3", "What is the square root of 144? Give the number.", _eval_contains("12")),
    ("code_2", "In Python, which keyword defines a class? Answer with the keyword.", _eval_contains("class")),
    ("json_2", 'Output a JSON object with key "language" and value "python".', _eval_json_key("language")),
]


def run_demo() -> Dict[str, Any]:
    if not LLAMA_SERVER.exists():
        raise FileNotFoundError(f"Missing llama-server binary at {LLAMA_SERVER}")
    if not MODEL_SMALL.exists() or not MODEL_STRONG.exists():
        raise FileNotFoundError("Missing GGUF models in ~/.local/models")

    p1 = _start_server(MODEL_SMALL, 18081)
    p2 = _start_server(MODEL_STRONG, 18082)
    try:
        _wait_health("http://127.0.0.1:18081")
        _wait_health("http://127.0.0.1:18082")

        specs = [
            ModelSpec(
                model_name="smollm2-135m-local",
                provider="llama.cpp-local",
                api_model_id="SmolLM2-135M-Instruct-Q4_K_M",
                size_label="135M-Q4",
                pricing=PricingSnapshot(0.02, 0.04, effective_date="2026-12-08", source="local_cpu_amortized_proxy"),
                is_local=True,
                data_residency="local",
                context_window=2048,
            ),
            ModelSpec(
                model_name="qwen2.5-0.5b-local",
                provider="llama.cpp-local",
                api_model_id="Qwen2.5-0.5B-Instruct-Q4_K_M",
                size_label="0.5B-Q4",
                pricing=PricingSnapshot(0.08, 0.16, effective_date="2026-12-08", source="local_cpu_amortized_proxy"),
                is_local=True,
                data_residency="local",
                context_window=4096,
            ),
        ]
        reg = ModelRegistry(specs)
        executor = RoutedInferenceExecutor(
            model_backends={
                "smollm2-135m-local": OpenAICompatibleBackend(base_url="http://127.0.0.1:18081", timeout_s=25.0),
                "qwen2.5-0.5b-local": OpenAICompatibleBackend(base_url="http://127.0.0.1:18082", timeout_s=25.0),
            }
        )
        db_path = Path("results/live_demo_state.sqlite3")
        if db_path.exists():
            db_path.unlink()

        app = create_app(warm_start=False, db_path=db_path, inference_executor=executor, custom_registry=reg)
        # Seed realistic capability separation for local demo: 135M fast/cheap vs 0.5B stronger reasoning
        app.state.rf.sga_policy.q_arm_prior[:] = [0.58, 0.88]
        app.state.rf.sga_policy.q_val_prior[:] = [0.58, 0.88]
        app.state.rf.sga_policy.theta[0, :] = 0.0
        app.state.rf.sga_policy.theta[0, -1] = 0.58
        app.state.rf.sga_policy.theta[1, :] = 0.0
        app.state.rf.sga_policy.theta[1, -1] = 0.88
        client = TestClient(app)

        records: List[Dict[str, Any]] = []
        for idx, (tid, prompt, grader) in enumerate(TASKS):
            # Cost-focused for simple factual QA vs quality-focused for math/JSON/code
            is_simple = tid.startswith("factual")
            qw, cw = (0.35, 0.65) if is_simple else (0.98, 0.02)
            r = client.post(
                "/v1/chat/completions",
                headers={"X-API-Key": "rf-demo-admin-key"},
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 80,
                    "temperature": 0.0,
                    "quality_weight": qw,
                    "cost_weight": cw,
                    "local_only": True,
                },
            )
            assert r.status_code == 200, r.text
            body = r.json()
            reply = body["choices"][0]["message"]["content"]
            rf = body["routeforge"]
            usage = body["usage"]
            score = float(grader(reply))

            # Submit real outcome feedback back into RouteForge's online learner
            r_fb = client.post(
                "/v1/feedback",
                headers={"X-API-Key": "rf-demo-admin-key"},
                json={
                    "decision_id": rf["decision_id"],
                    "model_name": rf["executed_model"],
                    "decision_token": rf["decision_token"],
                    "idempotency_key": f"live-{tid}",
                    "observed_quality": score,
                    "observed_input_tokens": float(usage["prompt_tokens"]),
                    "observed_output_tokens": float(usage["completion_tokens"]),
                    "feedback_source": "automated_eval",
                },
            )
            assert r_fb.status_code == 200, r_fb.text
            records.append(
                {
                    "task_id": tid,
                    "prompt": prompt,
                    "objective_weights": {"quality_weight": qw, "cost_weight": cw},
                    "execution_mode": rf["execution_mode"],
                    "routed_model": rf["routed_model"],
                    "executed_model": rf["executed_model"],
                    "fallback_used": rf["fallback_used"],
                    "response_excerpt": reply.strip()[:200],
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "inference_latency_ms": rf["inference_latency_ms"],
                    "decision_latency_ms": rf["decision_latency_ms"],
                    "verified_outcome_quality": score,
                    "feedback_accepted": r_fb.json()["accepted"],
                }
            )
            print(f"  [{tid}] model={rf['executed_model']} | score={score:.1f} | tok={usage['total_tokens']} | lat={rf['inference_latency_ms']:.0f}ms | reply={reply.strip()[:60]!r}", flush=True)

        # Live Outage Fallback Test: terminate SmolLM2 server and force a request preferring it!
        p1.terminate()
        p1.wait(timeout=5)
        time.sleep(0.5)
        r_outage = client.post(
            "/v1/chat/completions",
            headers={"X-API-Key": "rf-demo-admin-key"},
            json={
                "messages": [{"role": "user", "content": "What is 9 + 10? Answer with the integer."}],
                "max_tokens": 24,
                "temperature": 0.0,
                "quality_weight": 0.1,
                "cost_weight": 0.9,
                "policy_override": "cheapest",
                "local_only": True,
                "timeout_s": 5.0,
            },
        )
        assert r_outage.status_code == 200, r_outage.text
        ob = r_outage.json()
        outage_demo = {
            "simulated_outage_backend": "smollm2-135m-local (port 18081 terminated)",
            "routed_primary_model": ob["routeforge"]["routed_model"],
            "executed_fallback_model": ob["routeforge"]["executed_model"],
            "fallback_used": ob["routeforge"]["fallback_used"],
            "fallback_reason": ob["routeforge"]["fallback_reason"],
            "execution_mode": ob["routeforge"]["execution_mode"],
            "response_excerpt": ob["choices"][0]["message"]["content"].strip()[:160],
            "total_tokens": ob["usage"]["total_tokens"],
            "inference_latency_ms": ob["routeforge"]["inference_latency_ms"],
            "attempts": ob["routeforge"]["attempts"],
        }
        print(f"  [OUTAGE FALLBACK] routed={outage_demo['routed_primary_model']} -> executed={outage_demo['executed_fallback_model']} | fallback_used={outage_demo['fallback_used']} | reply={outage_demo['response_excerpt']!r}", flush=True)

        models_used = sorted({r["executed_model"] for r in records})
        summary = {
            "artifact_type": "live_local_llm_execution_demonstration",
            "note": "Real local CPU inference via llama.cpp llama-server (zero paid API spend). Strictly separated from offline cached benchmarks.",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backends": [
                {"model": "smollm2-135m-local", "gguf": MODEL_SMALL.name, "port": 18081},
                {"model": "qwen2.5-0.5b-local", "gguf": MODEL_STRONG.name, "port": 18082},
            ],
            "n_live_tasks": len(records),
            "distinct_live_models_executed": models_used,
            "mean_verified_quality": round(sum(r["verified_outcome_quality"] for r in records) / len(records), 4),
            "mean_inference_latency_ms": round(sum(r["inference_latency_ms"] for r in records) / len(records), 2),
            "mean_decision_latency_ms": round(sum(r["decision_latency_ms"] for r in records) / len(records), 3),
            "total_tokens_generated": sum(r["completion_tokens"] for r in records),
            "all_feedback_persisted_in_sqlite": app.state.rf.store.count_decisions(),
            "tasks": records,
            "live_outage_fallback_demo": outage_demo,
        }
        OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        app.state.rf.store.close()
        if db_path.exists():
            db_path.unlink()
        print(f"Wrote {OUT_PATH} ({len(records)} live tasks, models={models_used})")
        return summary
    finally:
        for p in (p1, p2):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()


if __name__ == "__main__":
    run_demo()
