"""Core routing decision contracts and base policy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np

from routeforge.registry.models import ModelRegistry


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
    ) -> RoutingDecision:
        """Select one model from eligible_indices using strictly pre-decision features x."""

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
