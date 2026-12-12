"""RouteForge AI v0.2 FastAPI Service — Experimental Routing, Real Local Inference & Persistence.

Endpoints:
  - GET  /health
  - GET  /ready
  - GET  /v1/models
  - POST /v1/route                 (Concurrency-safe per-request weights, hard eligibility, tenant budget check)
  - POST /v1/chat/completions      (Real local Ollama / OpenAI-compatible execution + timeout fallback, or explicit offline_dry_run)
  - POST /v1/feedback              (Decision-bound HMAC token, atomic SQLite exactly-once, decision-time pricing snapshot)
  - GET  /v1/decisions/{id}        (Tenant-isolated grounded trace from durable SQLite store)
  - GET  /v1/policies
  - POST /v1/policies/rollback     (Admin-only durable checkpoint rollback)
  - POST /v1/admin/models/update   (Admin-only live registry pricing & availability update)
  - POST /v1/admin/tenants/budget  (Admin-only per-tenant estimated budget)
  - POST /v1/replay                (Support status for logged replay)
  - GET  /v1/metrics               (Live operational & economic telemetry)
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import pickle
import secrets
import hashlib
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from routeforge import __version__
from routeforge.data.xroutebench import load_xroutebench
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.inference.providers import (
    OfflineDryRunBackend,
    RoutedInferenceExecutor,
)
from routeforge.policies.baselines import DiscountedTrackerPolicy, FixedModelPolicy
from routeforge.policies.competitors import PriceAwareFixedPolicy
from routeforge.policies.meta_router import RouteForgeMetaPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot, RoutingConstraints
from routeforge.replay.engine import HistoricalReplayEngine, ReplayRecord
from routeforge.security.guard import AuthPrincipal, SecurityManager, prompt_fingerprint
from routeforge.storage.sqlite_store import SQLiteRouteForgeStore
from routeforge.storage.settlement import Ledger, SettlementConflict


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
    policy_override: Optional[str] = Field(
        default=None,
        description="Optional: routeforge_meta | routeforge_sga | price_aware_fixed | discounted_tracker | honest_best_fixed | cheapest",
    )
    allow_explore: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "routeforge-auto"
    messages: List[ChatMessage] = Field(min_length=1, max_length=256)
    max_tokens: Optional[int] = Field(default=256, gt=0, le=65536)
    temperature: Optional[float] = Field(default=0.2, ge=0, allow_inf_nan=False)
    quality_weight: float = Field(default=0.8, ge=0, le=1)
    cost_weight: float = Field(default=0.2, ge=0, le=1)
    local_only: bool = False
    max_estimated_cost_usd: Optional[float] = Field(default=None, gt=0)
    policy_override: Optional[str] = None
    max_authorized_cost_usd: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    dry_run: bool = False
    timeout_s: float = Field(default=45.0, gt=0.1, le=300.0)


class FeedbackRequest(BaseModel):
    decision_id: str
    model_name: str
    decision_token: str
    idempotency_key: str
    observed_quality: float = Field(..., ge=0.0, le=1.0)
    observed_input_tokens: float = Field(default=250.0, ge=0.0, allow_inf_nan=False)
    observed_output_tokens: float = Field(default=120.0, ge=0.0, allow_inf_nan=False)
    feedback_source: str = Field(default="automated_eval", description="human | automated_eval | unit_test | implicit")


class RollbackRequest(BaseModel):
    version_id: str


class ReplayRequest(BaseModel):
    candidate_policy: str = Field(
        default="honest_best_fixed",
        description="honest_best_fixed | price_aware_fixed | discounted_tracker | routeforge_sga | routeforge_meta",
    )


class ModelPriceUpdateRequest(BaseModel):
    model_name: str
    input_per_1m: float = Field(..., ge=0.0, allow_inf_nan=False)
    output_per_1m: float = Field(..., ge=0.0, allow_inf_nan=False)
    available: Optional[bool] = None


class SettlementRequest(BaseModel):
    decision_id: str
    attempt: int = Field(ge=0)
    receipt: str = Field(min_length=1, max_length=256)
    amount_usd: float = Field(ge=0, allow_inf_nan=False)


class TenantBudgetRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1)
    max_spend_usd: float = Field(..., ge=0.0, allow_inf_nan=False)


# ---------- Service State ----------

class RouteForgeState:
    def __init__(
        self,
        data_root: Optional[Path] = None,
        warm_start: bool = True,
        db_path: str | Path = ":memory:",
        inference_executor: Optional[RoutedInferenceExecutor] = None,
        custom_registry: Optional[ModelRegistry] = None,
    ) -> None:
        self.ready: bool = False
        self.started_at: float = time.time()
        self._lock = threading.RLock()
        self.security = SecurityManager(signing_secret=secrets.token_hex(32))
        self.store = SQLiteRouteForgeStore(db_path=db_path)
        self.ledger = Ledger(self.store)
        self.ledger.expire()
        self.executor = inference_executor or RoutedInferenceExecutor(default_backend=OfflineDryRunBackend())
        self.latencies_ms: List[float] = []
        self.total_estimated_spend_usd: float = 0.0
        self.total_observed_spend_usd: float = 0.0
        self.model_selection_counts: Dict[str, int] = {}
        self.cost_scale: float = 1e-4
        self.dataset_source: str = "synthetic_minimal"

        if custom_registry is not None:
            self._init_custom_registry(custom_registry)
        elif warm_start and data_root is not None and (data_root / "llm_candidates/train.parquet").exists():
            self._init_from_xroutebench(data_root)
        else:
            self._init_minimal_fallback()

        for pol in (self.sga_policy, self.meta_policy):
            pol.arbiter.monitor_only = True
        # Only open a trusted, access-controlled local database (pickle snapshots).
        with self.store.transaction():
            self.generation, payload = self.store.load_runtime()
            if payload is None:
                if self.store.count_decisions():
                    raise RuntimeError("Legacy decisions have no learner snapshot. Preserve this DB and start a new one.")
                self._persist_checkpoints()
                self.store.save_runtime(0, self._snapshot())
                self.generation = 1
            else:
                self._restore(payload)
        self.ready = True

    _policies = ("sga_policy", "meta_policy", "tracker_policy", "fixed_policy", "price_fixed_policy", "cheapest_policy")

    def _snapshot(self):
        policies = {
            name: {k: v for k, v in vars(getattr(self, name)).items() if k != "_lock"}
            for name in self._policies
        }
        return pickle.dumps((1, self.dataset_source, self.registry, self.featurizer,
                             self.cost_scale, self.security._secret, policies), protocol=5)

    def _restore(self, payload):
        version, source, registry, features, scale, secret, policies = pickle.loads(payload)
        if version != 1 or source != self.dataset_source or registry.model_names != self.registry.model_names:
            raise RuntimeError("Incompatible learner snapshot. Use the original data source and model order.")
        self.registry, self.featurizer, self.cost_scale = registry, features, scale
        self.security._secret = secret
        for name, attrs in policies.items():
            obj = getattr(self, name)
            lock = getattr(obj, "_lock", None)
            vars(obj).clear()
            vars(obj).update(attrs)
            if lock is not None:
                obj._lock = lock
            if hasattr(obj, "arbiter"):
                obj.arbiter.monitor_only = True

    @contextmanager
    def mutation(self):
        """Publish the complete learner state in the same commit as its SQL effects."""
        with self._lock:
            try:
                with self.store.transaction():
                    yield
                    self.store.save_runtime(self.generation, self._snapshot())
                self.generation += 1
            except BaseException:
                self.generation, payload = self.store.load_runtime()
                self._restore(payload)
                raise

    def _persist_checkpoints(self) -> None:
        for vid in self.sga_policy.checkpoint_ids:
            cp = self.sga_policy._checkpoints[vid]
            self.store.save_checkpoint(vid, self.sga_policy.name, cp.step, cp.mode, cp.state)

    def _fit_all_policies(self, X, perf, in_tok, out_tok, costs, X_val=None, perf_val=None, costs_val=None, raw_order=None) -> None:
        mnames = self.registry.model_names
        self.meta_policy = RouteForgeMetaPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.sga_policy = RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.price_fixed_policy = PriceAwareFixedPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.tracker_policy = DiscountedTrackerPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.fixed_policy = FixedModelPolicy(mnames, "honest_best_fixed", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)
        self.cheapest_policy = FixedModelPolicy(mnames, "cheapest", alpha=0.8, beta=0.2, cost_scale=self.cost_scale, seed=42)

        for p in (
            self.meta_policy,
            self.sga_policy,
            self.price_fixed_policy,
            self.tracker_policy,
            self.fixed_policy,
            self.cheapest_policy,
        ):
            p.fit_warm_start(
                X, perf, in_tok, out_tok, costs, self.registry,
                X_val=X_val, perf_val=perf_val, costs_val=costs_val, raw_model_order=raw_order,
            )
        self.replay_engine = HistoricalReplayEngine(mnames)

    def _init_from_xroutebench(self, data_root: Path) -> None:
        bundle = load_xroutebench(data_root)
        self.registry = bundle.registry.clone()
        self.cost_scale = bundle.cost_scale_warm_p95
        self.featurizer = PreDecisionFeaturizer(n_svd=48, max_features=8000, random_state=42)
        X_wtr = self.featurizer.fit_transform(bundle.warm_train.queries)
        X_wval = self.featurizer.transform(bundle.warm_val.queries)
        self._fit_all_policies(
            X_wtr, bundle.warm_train.performance, bundle.warm_train.input_tokens,
            bundle.warm_train.output_tokens, bundle.warm_train.cost,
            X_val=X_wval, perf_val=bundle.warm_val.performance, costs_val=bundle.warm_val.cost,
            raw_order=bundle.warm_train.raw_model_order,
        )
        self.dataset_source = "ulab-ai/xRouteBench (warm-started)"

    def _init_custom_registry(self, registry: ModelRegistry) -> None:
        self.registry = registry.clone()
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
        N, K = len(sample_queries), len(self.registry.model_names)
        perf = np.clip(rng.uniform(0.55, 0.90, size=(N, K)), 0.0, 1.0)
        in_tok = np.full((N, K), 150.0)
        out_tok = np.full((N, K), 100.0)
        costs = np.zeros((N, K))
        for k, m in enumerate(self.registry.model_names):
            costs[:, k] = max(self.registry.compute_cost(m, 150.0, 100.0), 1e-6)
        self.cost_scale = max(float(np.percentile(costs, 95)), 1e-5)
        self._fit_all_policies(X, perf, in_tok, out_tok, costs)
        self.dataset_source = "custom_local_models"

    def _init_minimal_fallback(self) -> None:
        specs = [
            ModelSpec("gpt-oss-20b", "Together", "openai/gpt-oss-20b", "20B", PricingSnapshot(0.05, 0.20), is_local=True, data_residency="local"),
            ModelSpec("llama-4-maverick", "Together", "meta-llama/Llama-4-Maverick", "402B", PricingSnapshot(0.27, 0.85), is_local=False),
            ModelSpec("qwen3-coder-next", "Together", "Qwen/Qwen3-Coder-Next", "200B", PricingSnapshot(0.50, 1.20), is_local=False),
            ModelSpec("cogito-v2-1-671b", "Together", "deepcogito/cogito-v2-1-671b", "671B", PricingSnapshot(1.25, 1.25), is_local=False),
        ]
        self._init_custom_registry(ModelRegistry(specs))
        self.dataset_source = "synthetic_minimal"

    def get_policy(self, name: Optional[str]):
        if not name or name == "routeforge_sga":
            return self.sga_policy
        if name == "routeforge_meta":
            return self.meta_policy
        if name == "price_aware_fixed":
            return self.price_fixed_policy
        if name == "discounted_tracker":
            return self.tracker_policy
        if name == "honest_best_fixed":
            return self.fixed_policy
        if name == "cheapest":
            return self.cheapest_policy
        raise ValueError(f"Unknown policy: {name}")


def create_app(
    data_root: Optional[Path] = Path("data/xroutebench"),
    warm_start: bool = True,
    db_path: str | Path = ":memory:",
    inference_executor: Optional[RoutedInferenceExecutor] = None,
    custom_registry: Optional[ModelRegistry] = None,
    frozen: bool = False,
) -> FastAPI:
    app = FastAPI(
        title="RouteForge AI",
        version=__version__,
        description="Local research LLM routing service. Trusted single-writer loopback use only; demo API keys are public.",
    )
    state = RouteForgeState(
        data_root=data_root,
        warm_start=warm_start,
        db_path=db_path,
        inference_executor=inference_executor,
        custom_registry=custom_registry,
    )
    app.state.rf = state

    def atomic(handler):
        @wraps(handler)
        def run(*args, **kwargs):
            with state.mutation():
                return handler(*args, **kwargs)
        return run

    def _auth(required_roles: Optional[Set[str]] = None):
        def _dep(
            x_api_key: Optional[str] = Header(default=None),
            authorization: Optional[str] = Header(default=None),
        ) -> AuthPrincipal:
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
        return {"status": "ok", "version": __version__, "uptime_seconds": round(time.time() - state.started_at, 2)}

    @app.get("/ready")
    def ready() -> Dict[str, Any]:
        if not state.ready:
            raise HTTPException(status_code=503, detail="Service not ready")
        return {
            "ready": True,
            "version": __version__,
            "dataset_source": state.dataset_source,
            "n_models": len(state.registry),
            "active_policy": (state.price_fixed_policy if frozen else state.sga_policy).policy_version,
            "active_mode": "PRICE_AWARE_FIXED" if frozen else state.sga_policy.active_mode,
            "persistence": "memory" if str(state.store.db_path) == ":memory:" else "sqlite",
            "automatic_strategy_switching": False,
            "routing_mode": "frozen_price_aware" if frozen else "research_no_strategy_switch",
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
                    "live_backend_attached": state.executor.has_live_backend(sp.model_name),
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
    def route_request(
        req: RouteRequest,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        return decide(req, principal, chat=False)

    @atomic
    def decide(req, principal, chat, key=None):
        state.ledger.expire()
        if key is not None:
            key = hashlib.sha256(key.encode()).hexdigest()
            existing = state.ledger.lookup(principal.tenant_id, key)
            if existing:
                raise HTTPException(409, detail={"error": "already_submitted", "decision_id": existing})
        if frozen:
            if req.policy_override not in (None, "price_aware_fixed"):
                raise HTTPException(409, detail="frozen_policy")
            req = req.model_copy(update={"policy_override": "price_aware_fixed", "allow_explore": False})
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

        est_in_tok = max(1.0, len(req.prompt) / 3.6)
        decision_id = f"dec_{uuid.uuid4().hex[:16]}"
        trace_id = f"trc_{uuid.uuid4().hex[:16]}"

        # Keep eligibility probes from advancing counters, RNG or pair state.
        est_costs = None
        if req.max_estimated_cost_usd is not None:
            all_idx = list(range(len(state.registry.model_names)))
            previous = state._snapshot()
            probe = pol.select(
                x, all_idx, state.registry, allow_explore=False, est_input_tokens=est_in_tok,
                alpha=req.quality_weight, beta=req.cost_weight,
            )
            est_costs = probe.predicted_cost
            state._restore(previous)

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
            x,
            elig_indices,
            state.registry,
            allow_explore=req.allow_explore,
            est_input_tokens=est_in_tok,
            alpha=req.quality_weight,
            beta=req.cost_weight,
            decision_id=decision_id,
            tenant_id=principal.tenant_id,
            decision_timestamp=time.time(),
        )

        # Metered calls reserve the registry context ceiling before each attempt.
        # External route consumers supply no execution cap and reserve an estimate.
        est_chosen_cost = float(dec.predicted_cost.get(dec.model_name, 0.0))
        ceilings = {}
        maximum = chat.max_authorized_cost_usd if chat else None
        if chat:
            for model in elig_names:
                spec = state.registry.get(model)
                pin, pout = dec.event.pricing_snapshot[model]
                cost = (spec.context_window * pin + (chat.max_tokens or 256) * pout) / 1e6
                ceilings[model] = cost if not chat.dry_run and state.executor.has_live_backend(model) else 0.
        reserved = ceilings[dec.model_name] if chat else est_chosen_cost
        if not math.isfinite(reserved) or reserved < 0 or (maximum is not None and reserved > maximum):
            raise HTTPException(402, detail="request_authorization_exhausted")
        ok_budget, budget_info = state.store.check_and_reserve_budget(principal.tenant_id, reserved)
        if not ok_budget:
            raise HTTPException(
                status_code=402,
                detail={"error": "tenant_budget_exceeded", "budget": budget_info},
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        token = state.security.issue_decision_token(decision_id, dec.model_name, principal.tenant_id)

        with state._lock:
            state.latencies_ms.append(total_ms)
            state.total_estimated_spend_usd += est_chosen_cost
            state.model_selection_counts[dec.model_name] = state.model_selection_counts.get(dec.model_name, 0) + 1

        record = {
            "decision_id": decision_id,
            "trace_id": trace_id,
            "tenant_id": principal.tenant_id,
            "prompt_sha256": prompt_fingerprint(req.prompt),
            "structural_features": struct_feats,
            "selected_model": dec.model_name,
            "model_index": dec.model_index,
            "propensity": dec.propensity,
            "strategy_probabilities": dec.strategy_probabilities or {dec.assigned_strategy: 1.0},
            "model_probabilities": dec.model_probabilities or {dec.model_name: 1.0},
            "pair": dec.pair,
            "conditional_model_propensity": dec.event.conditional_model_propensity,
            "eligible_indices": elig_indices,
            "requires_execution": bool(chat),
            "operating_mode": "frozen_price_aware" if frozen else "research_no_strategy_switch",
            "authorization_ceiling_usd": ceilings,
            "max_authorized_cost_usd": maximum,
            "estimate_usd": est_chosen_cost,
            "reserved_usd": reserved if budget_info is not None else 0.0,
            "assigned_strategy": dec.assigned_strategy,
            "strategy_propensity": dec.strategy_propensity,
            "policy_name": pol.name,
            "policy_version": dec.policy_version,
            "policy_mode": dec.policy_mode,
            "objective_weights": {"quality_weight": req.quality_weight, "cost_weight": req.cost_weight},
            "shrinkage_weight": dec.shrinkage_weight,
            "abstained_to_fallback": dec.abstained_to_fallback,
            "eligible_candidates": elig_names,
            "eligibility_rejections": {k: v for k, v in elig_report.items() if v},
            "predicted_quality": dec.predicted_quality,
            "predicted_cost_usd": {k: round(v, 7) for k, v in dec.predicted_cost.items()},
            "predicted_utility": {k: round(v, 5) for k, v in dec.predicted_utility.items()},
            "uncertainty": {k: round(v, 5) for k, v in dec.uncertainty.items()},
            "reason_codes": dec.reason_codes,
            "decision_latency_ms": round(total_ms, 3),
            "feedback_received": False,
            "observed_quality": None,
            "observed_cost_usd": None,
        }
        assert dec.event is not None, "RoutingDecision must carry immutable DecisionEvent"
        state.store.save_decision(record, x, dec.event)
        state.ledger.open(record, reserved, key)

        u_vec = np.array([dec.predicted_utility.get(m, 0.0) for m in state.registry.model_names], dtype=np.float64)
        with state._lock:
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

        resp = dict(record)
        resp["decision_token"] = token
        return resp

    @app.post("/v1/chat/completions")
    def chat_completions(
        req: ChatCompletionRequest,
        idempotency_key: Optional[str] = Header(default=None, min_length=1, max_length=256),
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        combined_prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        route_res = decide(
            RouteRequest(
                prompt=combined_prompt,
                quality_weight=req.quality_weight,
                cost_weight=req.cost_weight,
                local_only=req.local_only,
                max_estimated_cost_usd=req.max_estimated_cost_usd,
                policy_override=req.policy_override,
            ),
            principal=principal, chat=req, key=idempotency_key,
        )
        # Rank eligible candidates by predicted utility for automatic provider fallback
        ranked = [route_res["selected_model"]] + [
            m
            for m, _ in sorted(route_res["predicted_utility"].items(), key=lambda kv: -kv[1])
            if m != route_res["selected_model"] and m in route_res["eligible_candidates"]
        ]
        msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
        did = route_res["decision_id"]

        def authorize(attempt, model):
            state.ledger.dispatch(did, attempt, model, route_res["authorization_ceiling_usd"][model],
                                  req.max_authorized_cost_usd, req.timeout_s)

        try:
            inf = state.executor.execute_with_fallback(
                ranked_models=ranked,
                messages=msg_dicts,
                max_tokens=req.max_tokens or 256,
                temperature=req.temperature if req.temperature is not None else 0.2,
                timeout_s=req.timeout_s,
                force_dry_run=req.dry_run,
                authorize=authorize,
                on_failure=lambda attempt, error: state.ledger.failure(did, attempt, error),
            )
        except Exception as exc:
            with state.store.transaction():
                attempts = [{"model": r["model"], "error": r["error"], "ok": False}
                            for r in state.ledger.report(did) if r["error"]]
                state.store.record_execution(did, {"status": "failed", "attempts": attempts})
            blocked = isinstance(exc, SettlementConflict)
            raise HTTPException(402 if blocked else 502, detail={
                "error": str(exc) if blocked else "upstream_inference_failed", "decision_id": did,
            }) from exc

        executed_model = inf.model_name
        _, _, event = state.store.get_decision(did)
        dry = inf.execution_mode == "offline_dry_run"
        in_rate, out_rate = event.pricing_snapshot[executed_model]
        realized_cost = 0.0 if dry else (inf.prompt_tokens * in_rate + inf.completion_tokens * out_rate) / 1e6
        with state.store.transaction():
            state.store.record_execution(did, {
                "status": "dry_run" if dry else "completed", "model": executed_model,
                "mode": inf.execution_mode, "backend_model_id": inf.backend_model_id,
                "attempts": inf.attempts, "fallback": inf.fallback_used,
                "finish_reason": inf.finish_reason, "latency_ms": inf.latency_ms,
                "input_tokens": inf.prompt_tokens, "output_tokens": inf.completion_tokens,
                "usage_estimated": inf.usage_estimated or dry,
                "cost_usd": realized_cost, "execution_propensity": None,
            })
            # A synthetic answer after all live attempts failed does not release those holds.
            if not (dry and inf.attempts and not inf.attempts[-1]["ok"]):
                state.ledger.meter(did, max(0, len(inf.attempts)-1), realized_cost, inf.usage_estimated, dry)
        token = state.security.issue_decision_token(did, executed_model, principal.tenant_id)

        return {
            "id": f"chatcmpl-{route_res['decision_id']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": executed_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": inf.content},
                    "finish_reason": inf.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": inf.prompt_tokens,
                "completion_tokens": inf.completion_tokens,
                "total_tokens": inf.total_tokens,
            },
            "routeforge": {
                "execution_mode": inf.execution_mode,
                "backend_model_id": inf.backend_model_id,
                "routed_model": route_res["selected_model"],
                "executed_model": executed_model,
                "fallback_used": inf.fallback_used,
                "fallback_reason": inf.fallback_reason,
                "attempts": inf.attempts,
                "inference_latency_ms": inf.latency_ms,
                "usage_estimated": inf.usage_estimated or dry,
                "registry_cost_usd": realized_cost,
                "settlement": state.ledger.report(did),
                "realized_cost_usd": None,  # invoices are supplied independently
                "decision_id": route_res["decision_id"],
                "decision_token": token,
                "trace_id": route_res["trace_id"],
                "policy_version": route_res["policy_version"],
                "policy_mode": route_res["policy_mode"],
                "assigned_strategy": route_res["assigned_strategy"],
                "reason_codes": route_res["reason_codes"],
                "decision_latency_ms": route_res["decision_latency_ms"],
            },
        }

    @app.post("/v1/feedback")
    @atomic
    def submit_feedback(
        req: FeedbackRequest,
        principal: AuthPrincipal = Depends(_auth({"feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        # 1. Verify HMAC decision-binding signature
        ok_sig, reason_sig = state.security.verify_feedback_binding(
            decision_id=req.decision_id,
            model_name=req.model_name,
            tenant_id=principal.tenant_id,
            decision_token=req.decision_token,
            idempotency_key=req.idempotency_key,
        )
        if not ok_sig:
            status = 409 if reason_sig == "duplicate_idempotency_key" else 403
            raise HTTPException(status_code=status, detail={"accepted": False, "reason": reason_sig})

        # 2. Load immutable DecisionEvent from durable SQLite store
        loaded = state.store.get_decision(req.decision_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail={"accepted": False, "reason": "decision_not_found"})
        dec_rec, feat_vec, dec_event = loaded
        if dec_event.tenant_id != principal.tenant_id and principal.role != "admin":
            raise HTTPException(status_code=403, detail={"accepted": False, "reason": "tenant_mismatch"})

        execution = dec_rec.get("execution")
        if dec_rec.get("requires_execution") and (not execution or execution["status"] != "completed"):
            raise HTTPException(status_code=409, detail="No completed live response")
        model = execution["model"] if execution else dec_event.selected_model_name
        if model != req.model_name or dec_event.tenant_id != principal.tenant_id:
            raise HTTPException(status_code=403, detail="execution_binding_mismatch")
        # Legacy defaults may support an exploratory learner update, never a bill.
        usage_estimated = (execution.get("usage_estimated", True) if execution else
                           not {"observed_input_tokens", "observed_output_tokens"} <= req.model_fields_set)
        if execution:
            # Provider usage takes precedence over untrusted feedback token counts.
            req = req.model_copy(update={"observed_input_tokens": execution["input_tokens"],
                                         "observed_output_tokens": execution["output_tokens"]})
        in_r, out_r = dec_event.pricing_snapshot[model]
        obs_cost = (req.observed_input_tokens * in_r + req.observed_output_tokens * out_r) / 1e6
        fallback = model != dec_event.selected_model_name
        arm = state.registry.model_names.index(model)

        # 4. Atomic SQLite exactly-once lock on BOTH decision_id AND idempotency_key
        ok_db, reason_db = state.store.record_feedback_atomic(
            decision_id=req.decision_id,
            tenant_id=principal.tenant_id,
            idempotency_key=req.idempotency_key,
            observed_quality=req.observed_quality,
            observed_input_tokens=req.observed_input_tokens,
            observed_output_tokens=req.observed_output_tokens,
            observed_cost_usd=obs_cost,
            feedback_source=req.feedback_source,
            quarantined=False,
        )
        if not ok_db:
            raise HTTPException(status_code=409, detail={"accepted": False, "reason": reason_db})

        if not execution:
            if "authorization_ceiling_usd" in dec_rec:
                state.ledger.meter(req.decision_id, 0, obs_cost, estimated=usage_estimated)
            else:
                # A pre-ledger standalone route may still receive valid delayed feedback.
                state.store.reconcile_budget_delta(principal.tenant_id, dec_rec["reserved_usd"], obs_cost)
        if frozen or dec_rec.get("operating_mode") == "frozen_price_aware":
            return {"accepted": True, "decision_id": req.decision_id, "learning": False,
                    "usage_estimated": usage_estimated,
                    "evaluated_model": model, "observed_cost_usd": obs_cost, "reason": "frozen_policy"}

        # These are direct outcome regressions, never importance weighted. Only
        # the originating arbiter may consume a matched, non-fallback outcome.
        before_q = state.sga_policy.n_quarantined
        fb_ts = time.time()
        for learner in (state.sga_policy, state.meta_policy, state.tracker_policy):
            extras = {}
            if learner is not state.tracker_policy and fallback:
                extras["executed_prediction"] = dec_rec["predicted_quality"][model]
            if fallback and learner.name == dec_event.policy_name and hasattr(learner, "arbiter"):
                learner.arbiter.discard(req.decision_id)
            learner.observe_bandit(
                x=feat_vec, chosen_idx=arm, observed_perf=req.observed_quality,
                observed_in_tokens=req.observed_input_tokens, observed_out_tokens=req.observed_output_tokens,
                observed_cost=obs_cost, propensity=None if fallback else dec_event.model_propensity,
                registry=state.registry, decision_event=dec_event,
                feedback_timestamp=fb_ts, **extras,
            )
            if state.sga_policy.n_quarantined > before_q:
                state.store.mark_quarantined(req.decision_id)
                break
        quarantined = state.sga_policy.n_quarantined > before_q
        state._persist_checkpoints()

        eff_a, eff_b, eff_cs = dec_event.objective_weights
        obs_u = eff_a * req.observed_quality - eff_b * (obs_cost / eff_cs)
        with state._lock:
            state.total_observed_spend_usd += obs_cost
            for r in state.replay_engine._records:
                if r.decision_id == req.decision_id and not fallback and not quarantined:
                    r.observed_perf = req.observed_quality
                    r.observed_cost = obs_cost
                    r.observed_utility = obs_u
                    break

        return {
            "accepted": True,
            "decision_id": req.decision_id,
            "evaluated_model": model,
            "fallback": fallback,
            "quarantined_by_poison_guard": quarantined,
            "observed_cost_usd": round(obs_cost, 7),
            "usage_estimated": usage_estimated,
            "cost_basis": "decision_pricing_snapshot",
            "active_policy_mode": state.sga_policy.active_mode,
            "policy_version": state.sga_policy.policy_version,
            "total_updates": state.sga_policy.n_updates,
        }

    @app.get("/v1/decisions/{decision_id}")
    def get_decision(
        decision_id: str,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        loaded = state.store.get_decision(decision_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Decision not found")
        rec, _, ev = loaded
        if ev.tenant_id != principal.tenant_id and principal.role != "admin":
            raise HTTPException(status_code=403, detail="Tenant isolation violation")
        return {**rec, "charges": state.ledger.report(decision_id)}

    @app.get("/v1/admin/charges")
    def pending(principal: AuthPrincipal = Depends(_auth({"admin"}))):
        return {"outstanding": state.ledger.report()}

    @app.post("/v1/admin/charges/expire")
    def expire(principal: AuthPrincipal = Depends(_auth({"admin"}))):
        return {"released": state.ledger.expire()}

    @app.post("/v1/admin/charges/{decision_id}/cancel")
    def cancel(decision_id: str, principal: AuthPrincipal = Depends(_auth({"admin"}))):
        try:
            state.ledger.cancel(decision_id)
        except SettlementConflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        return {"canceled": True}

    @app.post("/v1/admin/charges/settle")
    def settle(req: SettlementRequest, principal: AuthPrincipal = Depends(_auth({"admin"}))):
        try:
            applied = state.ledger.settle(req.decision_id, req.attempt, req.receipt, req.amount_usd)
        except SettlementConflict as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        return {"applied": applied, "charges": state.ledger.report(req.decision_id)}

    @app.get("/v1/policies")
    def get_policies() -> Dict[str, Any]:
        return {
            "active_policy": (state.price_fixed_policy if frozen else state.sga_policy).get_diagnostics(),
            "meta_policy": state.meta_policy.get_diagnostics(),
            "durable_checkpoints": state.store.list_checkpoints(),
            "shadow_policies": [
                (state.sga_policy if frozen else state.price_fixed_policy).get_diagnostics(),
                state.tracker_policy.get_diagnostics(),
                state.fixed_policy.get_diagnostics(),
                state.cheapest_policy.get_diagnostics(),
            ],
        }

    @app.post("/v1/policies/rollback")
    @atomic
    def rollback_policy(
        req: RollbackRequest,
        principal: AuthPrincipal = Depends(_auth({"admin"})),
    ) -> Dict[str, Any]:
        try:
            if req.version_id in state.sga_policy._checkpoints:
                state.sga_policy.restore_checkpoint(req.version_id)
            else:
                # Attempt recovery from durable SQLite checkpoint store
                blob_state = state.store.load_checkpoint(req.version_id)
                if blob_state is None:
                    raise KeyError(f"Unknown checkpoint version: {req.version_id}")
                from routeforge.policies.routeforge_sga import PolicyCheckpoint

                state.sga_policy._checkpoints[req.version_id] = PolicyCheckpoint(
                    version_id=req.version_id, step=0, mode="RESTORED", state=blob_state
                )
                state.sga_policy.restore_checkpoint(req.version_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"rolled_back": True, "policy": state.sga_policy.get_diagnostics()}

    @app.post("/v1/admin/models/update")
    @atomic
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

    @app.post("/v1/admin/tenants/budget")
    def set_tenant_budget(
        req: TenantBudgetRequest,
        principal: AuthPrincipal = Depends(_auth({"admin"})),
    ) -> Dict[str, Any]:
        state.store.set_tenant_budget(req.tenant_id, req.max_spend_usd)
        return {"updated": True, "tenant_id": req.tenant_id, "budget": state.store.get_tenant_budget(req.tenant_id)}

    @app.post("/v1/replay")
    def replay_decisions(
        req: ReplayRequest,
        principal: AuthPrincipal = Depends(_auth({"user", "feedback_writer", "admin"})),
    ) -> Dict[str, Any]:
        try:
            pol = state.get_policy(req.candidate_policy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Replaying select() on a live learner would change its random stream
        # and pair assignments. Historical logs also lack full target support.
        with state._lock:
            return {"n_records": state.store.count_decisions(principal.tenant_id),
                    "candidate_policy": pol.name, "evaluation_type": "inconclusive",
                    "policy_change_authorized": False,
                    "reason": "Target support and feedback observation probabilities unverified"}

    @app.get("/v1/metrics")
    def metrics() -> Dict[str, Any]:
        with state._lock:
            lats = np.asarray(state.latencies_ms, dtype=np.float64) if state.latencies_ms else np.array([0.0])
            est_spend = state.total_estimated_spend_usd
            obs_spend = state.total_observed_spend_usd
            usage = dict(state.model_selection_counts)
        return {
            "requests_routed": state.store.count_decisions(),
            "feedback_events_accepted": state.store.count_feedback(),
            "feedback_events_quarantined": state.sga_policy.n_quarantined,
            "spend_scope": "process-local estimates and feedback costs, not invoices",
            "estimated_spend_usd": round(est_spend, 6),
            "observed_spend_usd": round(obs_spend, 6),
            "decision_latency_ms": {
                "p50": round(float(np.percentile(lats, 50)), 3),
                "p95": round(float(np.percentile(lats, 95)), 3),
                "p99": round(float(np.percentile(lats, 99)), 3),
            },
            "model_usage": usage,
            "policy_diagnostics": (state.price_fixed_policy if frozen else state.sga_policy).get_diagnostics(),
            "meta_diagnostics": state.meta_policy.get_diagnostics(),
        }

    return app


# Module-level app for `uvicorn routeforge.api.app:app` (Docker). User-facing
# launchers serve frozen routing. Research mode needs an explicit create_app call.
app = create_app(warm_start=False, frozen=True)
