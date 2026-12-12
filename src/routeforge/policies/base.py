"""Core routing decision contracts, immutable event attribution, and base policy interface."""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from routeforge.registry.models import ModelRegistry


@dataclass(frozen=True)
class DecisionEvent:
    """Immutable per-decision metadata for exact, race-free delayed feedback attribution.

    Captures every pre-decision quantity needed to credit delayed, out-of-order, or
    concurrent feedback to the exact original routing decision, strategy, propensity,
    pricing snapshot, and objective weights.
    """

    decision_id: str
    tenant_id: str
    decision_timestamp: float
    policy_name: str
    policy_version: str
    assigned_strategy: str
    strategy_propensity: float
    selected_model_index: int
    selected_model_name: str
    model_propensity: float
    conditional_model_propensity: float
    pricing_snapshot: Dict[str, Tuple[float, float]]
    objective_weights: Tuple[float, float, float]  # (alpha, beta, cost_scale)
    predicted_quality_chosen: float
    predicted_cost_chosen: float
    predicted_utility_chosen: float
    eligible_indices: Tuple[int, ...] = field(default_factory=tuple)

    def compute_cost_at_decision_pricing(self, input_tokens: float, output_tokens: float) -> float:
        """Compute cost using the immutable pricing snapshot captured at decision time."""
        rates = self.pricing_snapshot.get(self.selected_model_name)
        if rates is None:
            return 0.0
        in_rate, out_rate = rates
        return float((max(input_tokens, 0.0) * in_rate + max(output_tokens, 0.0) * out_rate) / 1e6)


@dataclass(frozen=True)
class FeedbackEvent:
    """Immutable observed outcome event linked strictly by decision_id."""

    decision_id: str
    feedback_timestamp: float
    observed_perf: float
    observed_in_tokens: float
    observed_out_tokens: float
    observed_cost: float
    is_poison_suspect: bool = False


@dataclass
class RoutingDecision:
    model_index: int
    model_name: str
    propensity: float
    predicted_quality: Dict[str, float]
    predicted_cost: Dict[str, float]
    predicted_utility: Dict[str, float]
    uncertainty: Dict[str, float]
    policy_mode: str
    policy_version: str
    reason_codes: List[str] = field(default_factory=list)
    shrinkage_weight: Optional[float] = None
    abstained_to_fallback: bool = False
    decision_latency_ms: float = 0.0
    decision_id: str = field(default_factory=lambda: f"dec_{uuid.uuid4().hex[:16]}")
    assigned_strategy: str = "DEFAULT"
    strategy_propensity: float = 1.0
    event: Optional[DecisionEvent] = None
    strategy_probabilities: Dict[str, float] = field(default_factory=dict)
    model_probabilities: Dict[str, float] = field(default_factory=dict)
    pair: Optional[dict] = None
    pre_assignment_utility: Optional[Dict[str, float]] = None


def snapshot_pricing(registry: ModelRegistry, model_names: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """Capture an immutable (input_per_1m, output_per_1m) snapshot for eligible models."""
    snap: Dict[str, Tuple[float, float]] = {}
    for m in model_names:
        if m in registry.model_names:
            sp = registry.get(m)
            if sp.pricing is not None:
                snap[m] = (float(sp.pricing.input_per_1m), float(sp.pricing.output_per_1m))
    return snap


class RoutingPolicy(ABC):
    """Abstract base interface for all offline, online, and gated routing policies."""

    name: str = "base"

    def __init__(
        self,
        model_names: Sequence[str],
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.model_names = list(model_names)
        self.n_models = len(self.model_names)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.cost_scale = float(cost_scale)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.policy_version = f"{self.name}:v0"

    @abstractmethod
    def fit_warm_start(
        self,
        X: np.ndarray,
        perf: np.ndarray,
        in_tokens: np.ndarray,
        out_tokens: np.ndarray,
        costs: np.ndarray,
        registry: ModelRegistry,
        X_val: Optional[np.ndarray] = None,
        perf_val: Optional[np.ndarray] = None,
        costs_val: Optional[np.ndarray] = None,
        raw_model_order: Optional[Sequence[str]] = None,
    ) -> None:
        """Fit initial warm-start state using ONLY warm_train (and warm_val if needed)."""

    @abstractmethod
    def select(
        self,
        x: np.ndarray,
        eligible_indices: Sequence[int],
        registry: ModelRegistry,
        allow_explore: bool = True,
        est_input_tokens: Optional[float] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        decision_id: Optional[str] = None,
        tenant_id: str = "default",
        decision_timestamp: Optional[float] = None,
    ) -> RoutingDecision:
        """Select one model from eligible_indices using strictly pre-decision features x.

        Per-request alpha/beta overrides MUST NOT mutate shared policy instance attributes.
        """

    def observe_bandit(
        self,
        x: np.ndarray,
        chosen_idx: int,
        observed_perf: float,
        observed_in_tokens: float,
        observed_out_tokens: float,
        observed_cost: float,
        propensity: float,
        registry: ModelRegistry,
        is_poison_suspect: bool = False,
        decision_event: Optional[DecisionEvent] = None,
        feedback_timestamp: Optional[float] = None,
    ) -> None:
        """Update internal online state from selected-action bandit feedback (default: no-op)."""
        return None

    def observe_full_info(
        self,
        x: np.ndarray,
        perf_vec: np.ndarray,
        in_tokens_vec: np.ndarray,
        out_tokens_vec: np.ndarray,
        cost_vec: np.ndarray,
        registry: ModelRegistry,
    ) -> None:
        """Update internal online state when all K arms are observed (offline/PR#209 replay mode)."""
        return None

    def get_diagnostics(self) -> Dict[str, object]:
        return {"policy": self.name, "version": self.policy_version}

    def _build_decision_event(
        self,
        decision_id: Optional[str],
        tenant_id: str,
        decision_timestamp: Optional[float],
        assigned_strategy: str,
        strategy_propensity: float,
        chosen_idx: int,
        model_propensity: float,
        conditional_model_propensity: float,
        registry: ModelRegistry,
        eligible_indices: Sequence[int],
        eff_alpha: float,
        eff_beta: float,
        pred_q: float,
        pred_c: float,
        pred_u: float,
    ) -> DecisionEvent:
        did = decision_id or f"dec_{uuid.uuid4().hex[:16]}"
        ts = time.time() if decision_timestamp is None else float(decision_timestamp)
        elig_names = [self.model_names[i] for i in eligible_indices]
        return DecisionEvent(
            decision_id=did,
            tenant_id=tenant_id,
            decision_timestamp=ts,
            policy_name=self.name,
            policy_version=self.policy_version,
            assigned_strategy=assigned_strategy,
            strategy_propensity=float(strategy_propensity),
            selected_model_index=int(chosen_idx),
            selected_model_name=self.model_names[chosen_idx],
            model_propensity=float(model_propensity),
            conditional_model_propensity=float(conditional_model_propensity),
            pricing_snapshot=snapshot_pricing(registry, elig_names),
            objective_weights=(float(eff_alpha), float(eff_beta), float(self.cost_scale)),
            predicted_quality_chosen=float(pred_q),
            predicted_cost_chosen=float(pred_c),
            predicted_utility_chosen=float(pred_u),
            eligible_indices=tuple(int(i) for i in eligible_indices),
        )
