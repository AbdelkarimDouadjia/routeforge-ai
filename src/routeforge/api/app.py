"""RouteForge AI FastAPI Service — OpenAI-compatible + Adaptive Decision & Evaluation API.

Endpoints:
  - GET  /health
  - GET  /ready
  - GET  /v1/models
  - POST /v1/route
  - POST /v1/chat/completions   (OpenAI-compatible; offline deterministic replay or optional BYOK)
  - POST /v1/feedback           (Authenticated, decision-bound HMAC token, idempotent)
  - GET  /v1/decisions/{id}     (Grounded trace with privacy-preserving prompt fingerprint)
  - GET  /v1/policies
  - POST /v1/policies/rollback  (Admin-only checkpoint rollback)
  - POST /v1/replay             (Counterfactual SNDR historical replay)
  - GET  /v1/metrics            (Live operational & economic telemetry)
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from routeforge.data.xroutebench import load_xroutebench
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.policies.baselines import DiscountedTrackerPolicy, FixedModelPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot, RoutingConstraints
from routeforge.replay.engine import HistoricalReplayEngine, ReplayRecord
from routeforge.security.guard import AuthPrincipal, SecurityManager, prompt_fingerprint, redact_text


# ---------- Request / Response Schemas ----------

class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    quality_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    cost_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    allowed_providers: Optional[List[str]] = None
    allowed_models: Optional[List[str]] = None
    excluded_models: List[str] = Field(default_factory=list)
    local_only: bool = False
    max_estimated_cost_usd: Optional[float] = Field(default=None, gt=0.0)
    require_tools: bool = False
    require_structured_output: bool = False
    min_context_window: int = Field(default=0, ge=0)
    policy_override: Optional[str] = Field(default=None, description="Optional: routeforge_sga | discounted_tracker | honest_best_fixed | cheapest")
    allow_explore: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "routeforge-auto"
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.2
    quality_weight: float = 0.8
    cost_weight: float = 0.2
    local_only: bool = False
    max_estimated_cost_usd: Optional[float] = None


class FeedbackRequest(BaseModel):
    decision_id: str
    model_name: str
    decision_token: str
    idempotency_key: str
    observed_quality: float = Field(..., ge=0.0, le=1.0)
    observed_input_tokens: float = Field(default=250.0, ge=0.0)
    observed_output_tokens: float = Field(default=120.0, ge=0.0)
    feedback_source: str = Field(default="automated_eval", description="human | automated_eval | unit_test | implicit")


class RollbackRequest(BaseModel):
    version_id: str


class ReplayRequest(BaseModel):
    candidate_policy: str = Field(default="honest_best_fixed", description="honest_best_fixed | discounted_tracker | routeforge_sga")


class ModelPriceUpdateRequest(BaseModel):
    model_name: str
    input_per_1m: float = Field(..., ge=0.0)
    output_per_1m: float = Field(..., ge=0.0)
    available: Optional[bool] = None


# ---------- Service State ----------

class RouteForgeState:
    def __init__(self, data_root: Optional[Path] = None, warm_start: bool = True) -> None:
        self.ready: bool = False
        self.started_at: float = time.time()
        self.security = SecurityManager()
        self.decisions: Dict[str, Dict[str, Any]] = {}
        self.latencies_ms: List[float] = []
        self.total_estimated_spend_usd: float = 0.0
        self.total_observed_spend_usd: float = 0.0
        self.model_selection_counts: Dict[str, int] = {}
        self.cost_scale: float = 1e-4
        self.dataset_source: str = "synthetic_minimal"

        if warm_start and data_root is not None and (data_root / "llm_candidates/train.parquet").exists():
            self._init_from_xroutebench(data_root)
        else:
            self._init_minimal_fallback()
        self.ready = True

    def _init_from_xroutebench(self, data_root: Path) -> None:
        bundle = load_xroutebench(data_root)
        self.registry = bundle.registry.clone()
        self.cost_scale = bundle.cost_scale_warm_p95
        self.featurizer = PreDecisionFeaturizer(n_svd=48, max_features=8000, random_state=42)
        X_wtr = self.featurizer.fit_transform(bundle.warm_train.queries)
        X_wval = self.featurizer.transform(bundle.warm_val.queries)

        mnames = bundle.warm_train.model_names
        self.sga_policy = RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.tracker_policy = DiscountedTrackerPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.fixed_policy = FixedModelPolicy(mnames, "honest_best_fixed", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.cheapest_policy = FixedModelPolicy(mnames, "cheapest", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)

        for p in (self.sga_policy, self.tracker_policy, self.fixed_policy, self.cheapest_policy):
            p.fit_warm_start(
                X_wtr, bundle.warm_train.performance, bundle.warm_train.input_tokens,
                bundle.warm_train.output_tokens, bundle.warm_train.cost, self.registry,
                X_val=X_wval, perf_val=bundle.warm_val.performance, costs_val=bundle.warm_val.cost,
                raw_model_order=bundle.warm_train.raw_model_order,
            )
        self.replay_engine = HistoricalReplayEngine(mnames)
        self.dataset_source = "ulab-ai/xRouteBench (warm-started)"

    def _init_minimal_fallback(self) -> None:
        """Minimal deterministic fallback for isolated unit/API tests without parquet files."""
        specs = [
            ModelSpec("gpt-oss-20b", "Together", "openai/gpt-oss-20b", "20B", PricingSnapshot(0.05, 0.20), is_local=True, data_residency="local"),
            ModelSpec("llama-4-maverick", "Together", "meta-llama/Llama-4-Maverick", "402B", PricingSnapshot(0.27, 0.85), is_local=False),
            ModelSpec("qwen3-coder-next", "Together", "Qwen/Qwen3-Coder-Next", "200B", PricingSnapshot(0.50, 1.20), is_local=False),
            ModelSpec("cogito-v2-1-671b", "Together", "deepcogito/cogito-v2-1-671b", "671B", PricingSnapshot(1.25, 1.25), is_local=False),
        ]
        self.registry = ModelRegistry(specs)
        mnames = self.registry.model_names
        sample_queries = [
            "def quicksort(arr): return sorted(arr)",
            "Write a Python unit test using pytest for binary search.",
            "What is the capital of France?",
            "Summarize this short customer support ticket about billing.",
            "Solve the integral of x^2 * exp(x) dx step by step.",
            "Given a triangle with sides 3, 4, 5 compute the area.",
        ] * 12
        self.featurizer = PreDecisionFeaturizer(n_svd=8, max_features=200, random_state=42)
        X = self.featurizer.fit_transform(sample_queries)
        rng = np.random.default_rng(42)
        N, K = len(sample_queries), len(mnames)
        perf = np.clip(rng.uniform(0.45, 0.92, size=(N, K)), 0.0, 1.0)
        in_tok = np.full((N, K), 200.0)
        out_tok = np.full((N, K), 150.0)
        costs = np.zeros((N, K))
        for k, m in enumerate(mnames):
            costs[:, k] = self.registry.compute_cost(m, 200.0, 150.0)
        self.cost_scale = float(np.percentile(costs, 95))

        self.sga_policy = RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.tracker_policy = DiscountedTrackerPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.fixed_policy = FixedModelPolicy(mnames, "honest_best_fixed", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.cheapest_policy = FixedModelPolicy(mnames, "cheapest", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        for p in (self.sga_policy, self.tracker_policy, self.fixed_policy, self.cheapest_policy):
            p.fit_warm_start(X, perf, in_tok, out_tok, costs, self.registry)
        self.replay_engine = HistoricalReplayEngine(mnames)

    def get_policy(self, name: Optional[str]):
        if not name or name == "routeforge_sga":
            return self.sga_policy
        if name == "discounted_tracker":
            return self.tracker_policy
        if name == "honest_best_fixed":
            return self.fixed_policy
        if name == "cheapest":
            return self.cheapest_policy
        raise ValueError(f"Unknown policy: {name}")


def create_app(data_root: Optional[Path] = Path("data/xroutebench"), warm_start: bool = True) -> FastAPI:
    app = FastAPI(
        title="RouteForge AI",
        version="0.1.0",
        description="Self-learning, cost-aware and uncertainty-gated LLM routing engine.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    state = RouteForgeState(data_root=data_root, warm_start=warm_start)
    app.state.rf = state

    def _auth(required_roles: Optional[Set[str]] = None):
        def _dep(x_api_key: Optional[str] = Header(default=None), authorization: Optional[str] = Header(default=None)) -> AuthPrincipal:
            key = x_api_key
            if not key and authorization and authorization.lower().startswith("bearer "):
                key = authorization[7:].strip()
            try:
                principal = state.security.authenticate(key, required_roles=required_roles)
                state.security.check_rate_limit(principal.principal_id)
                return principal
            except PermissionError as exc:
                raise HTTPException(status_code=401, detail=str(exc))
            except RuntimeError as exc:
                raise HTTPException(status_code=429, detail=str(exc))
        return _dep

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": "0.1.0", "uptime_seconds": round(time.time() - state.started_at, 2)}

    @app.get("/ready")
    def ready() -> Dict[str, Any]:
        if not state.ready:
            raise HTTPException(status_code=503, detail="Service not ready")
        return {
            "ready": True,
            "dataset_source": state.dataset_source,
            "n_models": len(state.registry),
            "active_policy": state.sga_policy.policy_version,
            "active_mode": state.sga_policy.active_mode,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        data = []
        for m in state.registry.model_names:
            sp = state.registry.get(m)
            data.append(
                {
                    "id": sp.model_name,
                    "object": "model",
                    "owned_by": sp.provider,
                    "api_model_id": sp.api_model_id,
                    "size": sp.size_label,
                    "available": sp.available,
                    "is_local": sp.is_local,
                    "data_residency": sp.data_residency,
                    "context_window": sp.context_window,
                    "pricing": {
                        "input_per_1m_usd": sp.pricing.input_per_1m if sp.pricing else None,
                        "output_per_1m_usd": sp.pricing.output_per_1m if sp.pricing else None,
                        "effective_date": sp.pricing.effective_date if sp.pricing else None,
                    },
                }
            )
        return {"object": "list", "data": data}

    @app.post("/v1/route")
    def route_request(req: RouteRequest, principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"}))) -> Dict[str, Any]:
        try:
            state.security.validate_prompt_size(req.prompt)
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc))

        t0 = time.perf_counter()
        x = state.featurizer.transform_one(req.prompt)
        struct_feats = state.featurizer.explain_structural(req.prompt)

        try:
            pol = state.get_policy(req.policy_override)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        # Apply request-level alpha/beta temporarily without mutating global defaults
        old_a, old_b = pol.alpha, pol.beta
        pol.alpha, pol.beta = req.quality_weight, req.cost_weight
        est_in_tok = max(1.0, len(req.prompt) / 3.6)
        try:
            # First estimate costs for max_estimated_cost_usd hard constraint
            est_costs = None
            if req.max_estimated_cost_usd is not None:
                all_idx = list(range(len(state.registry.model_names)))
                probe = pol.select(x, all_idx, state.registry, allow_explore=False, est_input_tokens=est_in_tok)
                est_costs = probe.predicted_cost

            constraints = RoutingConstraints(
                allowed_providers=set(req.allowed_providers) if req.allowed_providers else None,
                allowed_models=set(req.allowed_models) if req.allowed_models else None,
                excluded_models=set(req.excluded_models),
                local_only=req.local_only,
                require_tools=req.require_tools,
                require_structured_output=req.require_structured_output,
                min_context_window=req.min_context_window,
                max_estimated_cost_usd=req.max_estimated_cost_usd,
            )
            elig_names = state.registry.eligible_models(constraints, estimated_costs=est_costs)
            elig_report = state.registry.eligibility_report(constraints, estimated_costs=est_costs)
            if not elig_names:
                raise HTTPException(
                    status_code=422,
                    detail={"error": "no_eligible_models", "eligibility_rejections": elig_report},
                )
            name_to_idx = {m: i for i, m in enumerate(state.registry.model_names)}
            elig_indices = [name_to_idx[m] for m in elig_names]

            dec = pol.select(
                x, elig_indices, state.registry, allow_explore=req.allow_explore, est_input_tokens=est_in_tok
            )
        finally:
            pol.alpha, pol.beta = old_a, old_b

        total_ms = (time.perf_counter() - t0) * 1000.0
        decision_id = f"dec_{uuid.uuid4().hex[:16]}"
        trace_id = f"trc_{uuid.uuid4().hex[:16]}"
        token = state.security.issue_decision_token(decision_id, dec.model_name, principal.tenant_id)

        est_chosen_cost = dec.predicted_cost.get(dec.model_name, 0.0)
        state.latencies_ms.append(total_ms)
        state.total_estimated_spend_usd += est_chosen_cost
        state.model_selection_counts[dec.model_name] = state.model_selection_counts.get(dec.model_name, 0) + 1

        # Store grounded, privacy-safe record (NO raw prompt stored!)
        record = {
            "decision_id": decision_id,
            "trace_id": trace_id,
            "tenant_id": principal.tenant_id,
            "prompt_sha256": prompt_fingerprint(req.prompt),
            "structural_features": struct_feats,
            "selected_model": dec.model_name,
            "model_index": dec.model_index,
            "propensity": round(dec.propensity, 6),
            "policy_name": pol.name,
            "policy_version": dec.policy_version,
            "policy_mode": dec.policy_mode,
            "shrinkage_weight": dec.shrinkage_weight,
            "abstained_to_fallback": dec.abstained_to_fallback,
            "eligible_candidates": elig_names,
            "eligibility_rejections": {k: v for k, v in elig_report.items() if v},
            "predicted_quality": {k: round(v, 5) for k, v in dec.predicted_quality.items()},
            "predicted_cost_usd": {k: round(v, 7) for k, v in dec.predicted_cost.items()},
            "predicted_utility": {k: round(v, 5) for k, v in dec.predicted_utility.items()},
            "uncertainty": {k: round(v, 5) for k, v in dec.uncertainty.items()},
            "reason_codes": dec.reason_codes,
            "decision_latency_ms": round(total_ms, 3),
            "feedback_received": False,
            "observed_quality": None,
            "observed_cost_usd": None,
            "_feature_vec": x,
        }
        state.decisions[decision_id] = record

        # Record for counterfactual historical replay
        u_vec = np.array([dec.predicted_utility.get(m, 0.0) for m in state.registry.model_names], dtype=np.float64)
        state.replay_engine.append(
            ReplayRecord(
                decision_id=decision_id,
                step=len(state.replay_engine.records),
                feature_vec=x,
                logged_model_index=dec.model_index,
                logged_model_name=dec.model_name,
                logged_propensity=dec.propensity,
                observed_perf=None,
                observed_cost=None,
                observed_utility=None,
                predicted_utilities=u_vec,
                policy_version=dec.policy_version,
                policy_mode=dec.policy_mode,
                is_synthetic=False,
            )
        )

        resp = {k: v for k, v in record.items() if not k.startswith("_")}
        resp["decision_token"] = token
        return resp

    @app.post("/v1/chat/completions")
    def chat_completions(
        req: ChatCompletionRequest,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        combined_prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        route_res = route_request(
            RouteRequest(
                prompt=combined_prompt,
                quality_weight=req.quality_weight,
                cost_weight=req.cost_weight,
                local_only=req.local_only,
                max_estimated_cost_usd=req.max_estimated_cost_usd,
            ),
            principal=principal,
        )
        sel = route_res["selected_model"]
        # Zero-paid-API mode: deterministic offline execution stub clearly labeled as offline_replay_stub
        return {
            "id": f"chatcmpl-{route_res['decision_id']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": sel,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"[RouteForge Offline/Dry-Run Response | Selected Model: {sel} | "
                            f"Mode: {route_res['policy_mode']} | Est. Quality: {route_res['predicted_quality'][sel]:.3f} | "
                            f"Est. Cost: ${route_res['predicted_cost_usd'][sel]:.6f}]. "
                            "Configure a BYOK upstream provider adapter to forward live completions."
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": max(1, len(combined_prompt) // 4),
                "completion_tokens": 42,
                "total_tokens": max(1, len(combined_prompt) // 4) + 42,
            },
            "routeforge": {
                "execution_mode": "offline_dry_run",
                "decision_id": route_res["decision_id"],
                "decision_token": route_res["decision_token"],
                "trace_id": route_res["trace_id"],
                "policy_version": route_res["policy_version"],
                "policy_mode": route_res["policy_mode"],
                "reason_codes": route_res["reason_codes"],
                "decision_latency_ms": route_res["decision_latency_ms"],
            },
        }

    @app.post("/v1/feedback")
    def submit_feedback(
        req: FeedbackRequest,
        principal: AuthPrincipal = Depends(_auth({"feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        ok, reason = state.security.verify_feedback_binding(
            decision_id=req.decision_id,
            model_name=req.model_name,
            tenant_id=principal.tenant_id,
            decision_token=req.decision_token,
            idempotency_key=req.idempotency_key,
        )
        if not ok:
            status = 409 if reason == "duplicate_idempotency_key" else 403
            raise HTTPException(status_code=status, detail={"accepted": False, "reason": reason})

        dec = state.decisions[req.decision_id]
        obs_cost = state.registry.compute_cost(req.model_name, req.observed_input_tokens, req.observed_output_tokens)
        state.total_observed_spend_usd += obs_cost

        before_q = state.sga_policy.n_quarantined
        state.sga_policy.observe_bandit(
            x=dec["_feature_vec"],
            chosen_idx=dec["model_index"],
            observed_perf=req.observed_quality,
            observed_in_tokens=req.observed_input_tokens,
            observed_out_tokens=req.observed_output_tokens,
            observed_cost=obs_cost,
            propensity=dec["propensity"],
            registry=state.registry,
        )
        state.tracker_policy.observe_bandit(
            x=dec["_feature_vec"],
            chosen_idx=dec["model_index"],
            observed_perf=req.observed_quality,
            observed_in_tokens=req.observed_input_tokens,
            observed_out_tokens=req.observed_output_tokens,
            observed_cost=obs_cost,
            propensity=dec["propensity"],
            registry=state.registry,
        )
        quarantined = state.sga_policy.n_quarantined > before_q

        dec["feedback_received"] = True
        dec["observed_quality"] = req.observed_quality
        dec["observed_cost_usd"] = round(obs_cost, 7)
        dec["feedback_quarantined"] = quarantined

        obs_u = state.sga_policy.alpha * req.observed_quality - state.sga_policy.beta * (obs_cost / state.cost_scale)
        for r in state.replay_engine._records:
            if r.decision_id == req.decision_id:
                r.observed_perf = req.observed_quality
                r.observed_cost = obs_cost
                r.observed_utility = obs_u
                break

        return {
            "accepted": True,
            "decision_id": req.decision_id,
            "quarantined_by_poison_guard": quarantined,
            "observed_cost_usd": round(obs_cost, 7),
            "active_policy_mode": state.sga_policy.active_mode,
            "policy_version": state.sga_policy.policy_version,
            "total_updates": state.sga_policy.n_updates,
        }

    @app.get("/v1/decisions/{decision_id}")
    def get_decision(
        decision_id: str,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        dec = state.decisions.get(decision_id)
        if not dec:
            raise HTTPException(status_code=404, detail="Decision not found")
        if dec["tenant_id"] != principal.tenant_id and principal.role != "admin":
            raise HTTPException(status_code=403, detail="Tenant isolation violation")
        return {k: v for k, v in dec.items() if not k.startswith("_")}

    @app.get("/v1/policies")
    def get_policies() -> Dict[str, Any]:
        return {
            "active_policy": state.sga_policy.get_diagnostics(),
            "shadow_policies": [
                state.tracker_policy.get_diagnostics(),
                state.fixed_policy.get_diagnostics(),
                state.cheapest_policy.get_diagnostics(),
            ],
        }

    @app.post("/v1/policies/rollback")
    def rollback_policy(
        req: RollbackRequest,
        principal: AuthPrincipal = Depends(_auth({"admin"})),
    ) -> Dict[str, Any]:
        try:
            state.sga_policy.restore_checkpoint(req.version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"rolled_back": True, "policy": state.sga_policy.get_diagnostics()}

    @app.post("/v1/admin/models/update")
    def update_model_registry(
        req: ModelPriceUpdateRequest,
        principal: AuthPrincipal = Depends(_auth({"admin"})),
    ) -> Dict[str, Any]:
        try:
            state.registry.update_pricing(req.model_name, req.input_per_1m, req.output_per_1m, source="admin_api")
            if req.available is not None:
                state.registry.set_availability(req.model_name, req.available)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        sp = state.registry.get(req.model_name)
        return {
            "updated": True,
            "model_name": sp.model_name,
            "available": sp.available,
            "input_per_1m": sp.pricing.input_per_1m,
            "output_per_1m": sp.pricing.output_per_1m,
        }

    @app.post("/v1/replay")
    def replay_decisions(
        req: ReplayRequest,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        try:
            pol = state.get_policy(req.candidate_policy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return state.replay_engine.replay_policy(pol, state.registry)

    @app.get("/v1/metrics")
    def metrics() -> Dict[str, Any]:
        lats = np.asarray(state.latencies_ms, dtype=np.float64) if state.latencies_ms else np.array([0.0])
        return {
            "requests_routed": len(state.decisions),
            "feedback_events_accepted": state.sga_policy.n_updates,
            "feedback_events_quarantined": state.sga_policy.n_quarantined,
            "estimated_spend_usd": round(state.total_estimated_spend_usd, 6),
            "observed_spend_usd": round(state.total_observed_spend_usd, 6),
            "decision_latency_ms": {
                "p50": round(float(np.percentile(lats, 50)), 3),
                "p95": round(float(np.percentile(lats, 95)), 3),
                "p99": round(float(np.percentile(lats, 99)), 3),
            },
            "model_usage": dict(state.model_selection_counts),
            "policy_diagnostics": state.sga_policy.get_diagnostics(),
        }

    return app


app = create_app(warm_start=False)
