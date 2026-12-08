"""Deterministic historical decision replay & counterfactual SNDR evaluation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np

from routeforge.evaluation.metrics import off_policy_sndr
from routeforge.policies.base import RoutingPolicy
from routeforge.registry.models import ModelRegistry, RoutingConstraints


@dataclass
class ReplayRecord:
    decision_id: str
    step: int
    feature_vec: np.ndarray
    logged_model_index: int
    logged_model_name: str
    logged_propensity: float
    observed_perf: Optional[float]
    observed_cost: Optional[float]
    observed_utility: Optional[float]
    predicted_utilities: np.ndarray  # (K,)
    policy_version: str
    policy_mode: str
    is_synthetic: bool = False


class HistoricalReplayEngine:
    """Replays immutable decision logs against candidate policies with honest counterfactual diagnostics."""

    def __init__(self, model_names: Sequence[str]) -> None:
        self.model_names = list(model_names)
        self._records: List[ReplayRecord] = []

    def append(self, rec: ReplayRecord) -> None:
        self._records.append(rec)

    @property
    def records(self) -> List[ReplayRecord]:
        return list(self._records)

    def replay_policy(
        self,
        candidate_policy: RoutingPolicy,
        registry: ModelRegistry,
        constraints: Optional[RoutingConstraints] = None,
        ground_truth_utility_matrix: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Replay recorded features through candidate_policy deterministically (allow_explore=False).

        Clearly separates:
          - Observed logged policy metrics
          - Counterfactual SNDR off-policy estimate (from logged propensities + observed feedback only)
          - Exact replay oracle utility (ONLY when full ground_truth_utility_matrix is provided in offline benchmarks)
        """
        if not self._records:
            return {"n_records": 0, "error": "no_recorded_decisions"}

        name_to_idx = {m: i for i, m in enumerate(self.model_names)}
        elig_names = registry.eligible_models(constraints)
        elig_indices = [name_to_idx[m] for m in elig_names if m in name_to_idx]

        n = len(self._records)
        logged_a = np.zeros(n, dtype=int)
        logged_p = np.zeros(n, dtype=np.float64)
        logged_r = np.full(n, np.nan, dtype=np.float64)
        obs_mask = np.zeros(n, dtype=bool)
        cand_a = np.zeros(n, dtype=int)
        q_mat = np.zeros((n, len(self.model_names)), dtype=np.float64)

        for i, rec in enumerate(self._records):
            logged_a[i] = rec.logged_model_index
            logged_p[i] = rec.logged_propensity
            if rec.observed_utility is not None:
                logged_r[i] = rec.observed_utility
                obs_mask[i] = True
            q_mat[i] = rec.predicted_utilities
            dec = candidate_policy.select(rec.feature_vec, elig_indices, registry, allow_explore=False)
            cand_a[i] = dec.model_index

        sndr = off_policy_sndr(
            logged_actions=logged_a,
            logged_propensities=logged_p,
            logged_rewards=logged_r,
            target_actions=cand_a,
            predicted_rewards_matrix=q_mat,
            observed_mask=obs_mask,
        )

        agreement_rate = float(np.mean(logged_a == cand_a))
        obs_mean = float(np.nanmean(logged_r)) if obs_mask.any() else None

        result: Dict[str, object] = {
            "n_records": n,
            "n_with_observed_feedback": int(obs_mask.sum()),
            "candidate_policy": candidate_policy.name,
            "action_agreement_rate": round(agreement_rate, 4),
            "observed_logged_mean_utility": round(obs_mean, 6) if obs_mean is not None else None,
            "counterfactual_off_policy": sndr,
            "evaluation_type": "offline_full_matrix_replay" if ground_truth_utility_matrix is not None else "logged_bandit_counterfactual",
        }
        if ground_truth_utility_matrix is not None:
            exact_cand = float(ground_truth_utility_matrix[np.arange(n), cand_a].mean())
            exact_logged = float(ground_truth_utility_matrix[np.arange(n), logged_a].mean())
            result["exact_offline_candidate_utility"] = round(exact_cand, 6)
            result["exact_offline_logged_utility"] = round(exact_logged, 6)
            result["exact_offline_delta"] = round(exact_cand - exact_logged, 6)
        return result
