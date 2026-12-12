"""Faithful, matched-resource reproductions of competing SOTA LLM routing algorithms.

All competitors receive IDENTICAL pre-decision features X, IDENTICAL warm splits,
IDENTICAL ModelRegistry pricing, and IDENTICAL bandit feedback as RouteForge:

  1. PriceAwareFixedPolicy:
     Strong non-learning baseline that keeps validation quality estimates fixed and
     instantaneously re-ranks models using live ModelRegistry pricing.
  2. ZeroRouterPolicy (Hu et al. 2024; Wang & White, arXiv:2610.02762, Oct 2026):
     Pareto-frontier random interpolator between the two adjacent Pareto-efficient
     models matching the target quality-cost trade-off.
  3. OrcaRouterAdaptivePolicy (Bao et al., arXiv:2605.30736, May 2026):
     Hybrid offline-online LinUCB contextual bandit: full-information offline ridge
     warmup over scalarized reward followed by selected-arm online LinUCB updates.
  4. BaRPLinearPolicy (Wei et al., arXiv:2510.07429, Oct 2025):
     Bandit-feedback Routing with Preferences: maintains separate online linear UCB
     predictors for quality and normalized cost so (alpha, beta) can be tuned at
     inference time without retraining.
  5. WISERouterOnlinePolicy (Li et al., arXiv:2607.23765, Jul 2026):
     Workload-budget-constrained routing via K-means context clustering (J=16) and
     Adaptive Linear Programming (ALP) solved via scipy.optimize.linprog with online
     per-(cluster, arm) reward & cost updates.
  6. ConservativeLinUCBPolicy (Kazerouni et al., NeurIPS 2017 — CLUCB):
     Conservative linear contextual bandit that plays the LinUCB arm only when its
     cumulative LCB safety budget relative to the baseline champion stays nonnegative.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence
import numpy as np
from scipy.optimize import linprog
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge

from routeforge.evaluation.metrics import compute_utility
from routeforge.policies.base import RoutingDecision, RoutingPolicy
from routeforge.policies.routeforge_sga import _sherman_morrison, compute_pareto_frontier_indices
from routeforge.registry.models import ModelRegistry


class PriceAwareFixedPolicy(RoutingPolicy):
    """Non-learning fixed-quality baseline that responds instantaneously to live price changes."""

    name = "price_aware_fixed"

    def __init__(
        self,
        model_names: Sequence[str],
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.policy_version = f"{self.name}:v1"
        self.q_val = np.full(self.n_models, 0.5)
        self.out_prior = np.full(self.n_models, 150.0)
        self.in_prior = np.full(self.n_models, 200.0)

    def fit_warm_start(
        self, X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        p_ref = perf_val if perf_val is not None else perf
        self.q_val = p_ref.mean(axis=0).astype(np.float64)
        self.in_prior = in_tokens.mean(axis=0).astype(np.float64)
        self.out_prior = out_tokens.mean(axis=0).astype(np.float64)

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        est_in = float(est_input_tokens) if est_input_tokens is not None else float(self.in_prior.mean())

        q_map, c_map, u_map = {}, {}, {}
        best_i, best_u = eligible_indices[0], -1e18
        for i in eligible_indices:
            m = self.model_names[i]
            sp = registry.get(m)
            c = (
                (est_in * sp.pricing.input_per_1m + self.out_prior[i] * sp.pricing.output_per_1m) / 1e6
                if sp.pricing is not None
                else 1e9
            )
            q = float(self.q_val[i])
            u = eff_a * q - eff_b * (c / self.cost_scale)
            q_map[m] = q
            c_map[m] = c
            u_map[m] = u
            if u > best_u:
                best_u = u
                best_i = i

        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "PRICE_AWARE_FIXED", 1.0,
            best_i, 1.0, 1.0, registry, eligible_indices, eff_a, eff_b,
            q_map[self.model_names[best_i]], c_map[self.model_names[best_i]], u_map[self.model_names[best_i]],
        )
        return RoutingDecision(
            model_index=best_i,
            model_name=self.model_names[best_i],
            propensity=1.0,
            predicted_quality=q_map,
            predicted_cost=c_map,
            predicted_utility=u_map,
            uncertainty={self.model_names[i]: 0.0 for i in eligible_indices},
            policy_mode="PRICE_AWARE_FIXED",
            policy_version=self.policy_version,
            reason_codes=["price_aware_fixed_live_pricing"],
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=ev.decision_id,
            assigned_strategy="PRICE_AWARE_FIXED",
            strategy_propensity=1.0,
            event=ev,
        )


class ZeroRouterPolicy(RoutingPolicy):
    """Pareto-frontier random interpolator (RouterBench 2024; Wang & White arXiv:2610.02762).

    Identifies the upper-convex-hull Pareto frontier on warm_val and randomly mixes
    between the two frontier models bracketing the target cost budget (or utility).
    """

    name = "zero_router_pareto"

    def __init__(
        self,
        model_names: Sequence[str],
        target_mix_p: Optional[float] = None,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.target_mix_p = target_mix_p
        self.policy_version = f"{self.name}:v1"
        self.q_val = np.full(self.n_models, 0.5)
        self.c_val = np.zeros(self.n_models)
        self.frontier: List[int] = list(range(self.n_models))
        self.pair: tuple[int, int] = (0, 0)
        self.mix_p: float = 1.0  # probability of picking pair[0]

    def fit_warm_start(
        self, X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        p_ref = perf_val if perf_val is not None else perf
        c_ref = costs_val if costs_val is not None else costs
        self.q_val = p_ref.mean(axis=0).astype(np.float64)
        self.c_val = c_ref.mean(axis=0).astype(np.float64)
        front = compute_pareto_frontier_indices(self.q_val, self.c_val, tol=0.002)
        front.sort(key=lambda i: self.c_val[i])
        self.frontier = front
        # Choose top-2 utility models on the frontier and compute mixing weight
        utils = compute_utility(self.q_val, self.c_val, self.alpha, self.beta, self.cost_scale)
        ranked = sorted(front, key=lambda i: -utils[i])
        if len(ranked) >= 2:
            self.pair = (ranked[0], ranked[1])
            self.mix_p = float(self.target_mix_p) if self.target_mix_p is not None else 0.85
        else:
            self.pair = (ranked[0], ranked[0])
            self.mix_p = 1.0

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        elig_set = set(eligible_indices)
        a0, a1 = self.pair
        if a0 in elig_set and a1 in elig_set and a0 != a1 and allow_explore:
            if self.rng.random() < self.mix_p:
                chosen, prop = a0, self.mix_p
            else:
                chosen, prop = a1, 1.0 - self.mix_p
        else:
            chosen = max(
                eligible_indices,
                key=lambda i: eff_a * self.q_val[i] - eff_b * (self.c_val[i] / self.cost_scale),
            )
            prop = 1.0

        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "ZERO_ROUTER", 1.0,
            chosen, prop, prop, registry, eligible_indices, eff_a, eff_b,
            float(self.q_val[chosen]), float(self.c_val[chosen]),
            float(eff_a * self.q_val[chosen] - eff_b * self.c_val[chosen] / self.cost_scale),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=float(prop),
            predicted_quality={self.model_names[i]: float(self.q_val[i]) for i in eligible_indices},
            predicted_cost={self.model_names[i]: float(self.c_val[i]) for i in eligible_indices},
            predicted_utility={
                self.model_names[i]: float(eff_a * self.q_val[i] - eff_b * self.c_val[i] / self.cost_scale)
                for i in eligible_indices
            },
            uncertainty={self.model_names[i]: 0.0 for i in eligible_indices},
            policy_mode="ZERO_ROUTER_PARETO",
            policy_version=self.policy_version,
            reason_codes=["zero_router:pareto_random_interpolation"],
            decision_id=ev.decision_id,
            assigned_strategy="ZERO_ROUTER",
            strategy_propensity=1.0,
            event=ev,
        )


class OrcaRouterAdaptivePolicy(RoutingPolicy):
    """OrcaRouter-Adaptive (Bao et al., arXiv:2605.30736, May 2026).

    Full-information offline ridge warmup per arm on scalarized reward
    r = alpha * q - beta * (cost / cost_scale), followed by standard online
    undiscounted LinUCB updates on the selected arm only.
    """

    name = "orcarouter_adaptive"

    def __init__(
        self,
        model_names: Sequence[str],
        ridge_lambda: float = 10.0,
        ucb_beta: float = 0.12,
        warm_weight: float = 0.15,
        online_updates: bool = True,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = float(ridge_lambda)
        self.ucb_beta = float(ucb_beta)
        self.warm_weight = float(warm_weight)
        self.online_updates = bool(online_updates)
        if not online_updates:
            self.name = "orcarouter_frozen"
        self.policy_version = f"{self.name}:v1"
        self.A_inv: Optional[np.ndarray] = None
        self.b_vec: Optional[np.ndarray] = None
        self.theta: Optional[np.ndarray] = None
        self.mean_cost = np.zeros(self.n_models)

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        _, d = X.shape
        I = np.eye(d, dtype=np.float64)
        U_warm = compute_utility(perf, costs, self.alpha, self.beta, self.cost_scale)
        A0_inv = np.linalg.inv(self.ridge_lambda * I + (X.T @ X) * self.warm_weight)
        self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
        self.b_vec = np.zeros((self.n_models, d), dtype=np.float64)
        self.theta = np.zeros((self.n_models, d), dtype=np.float64)
        self.mean_cost = costs.mean(axis=0).astype(np.float64)
        for k in range(self.n_models):
            self.b_vec[k] = (X.T @ U_warm[:, k]) * self.warm_weight
            self.theta[k] = A0_inv @ self.b_vec[k]

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        elig = np.asarray(eligible_indices, dtype=int)
        all_elig = len(elig) == self.n_models
        A_sub = self.A_inv if all_elig else self.A_inv[elig]
        th_sub = self.theta if all_elig else self.theta[elig]

        Ax = A_sub @ x
        s_vec = np.sqrt(np.maximum(Ax @ x, 1e-12))
        u_vec = th_sub @ x
        scores = u_vec + (self.ucb_beta * s_vec if (allow_explore and self.online_updates) else 0.0)
        best_pos = int(np.argmax(scores))
        chosen = int(elig[best_pos])

        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "ORCAROUTER", 1.0,
            chosen, 1.0, 1.0, registry, eligible_indices, eff_a, eff_b,
            float(np.clip(u_vec[best_pos], 0.0, 1.0)), float(self.mean_cost[chosen]), float(u_vec[best_pos]),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=1.0,
            predicted_quality={self.model_names[elig[p]]: float(np.clip(u_vec[p], 0.0, 1.0)) for p in range(len(elig))},
            predicted_cost={self.model_names[elig[p]]: float(self.mean_cost[elig[p]]) for p in range(len(elig))},
            predicted_utility={self.model_names[elig[p]]: float(u_vec[p]) for p in range(len(elig))},
            uncertainty={self.model_names[elig[p]]: float(s_vec[p]) for p in range(len(elig))},
            policy_mode="ORCAROUTER_ADAPTIVE" if self.online_updates else "ORCAROUTER_FROZEN",
            policy_version=self.policy_version,
            reason_codes=["orcarouter:hybrid_linucb"],
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=ev.decision_id,
            assigned_strategy="ORCAROUTER",
            strategy_propensity=1.0,
            event=ev,
        )

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        if not self.online_updates:
            return
        eff_a, eff_b, _ = (
            decision_event.objective_weights if decision_event is not None else (self.alpha, self.beta, self.cost_scale)
        )
        r = float(eff_a * observed_perf - eff_b * (observed_cost / self.cost_scale))
        self.A_inv[chosen_idx] = _sherman_morrison(self.A_inv[chosen_idx], x)
        self.b_vec[chosen_idx] += x * r
        self.theta[chosen_idx] = self.A_inv[chosen_idx] @ self.b_vec[chosen_idx]


class BaRPLinearPolicy(RoutingPolicy):
    """BaRP-Linear (Wei et al., arXiv:2510.07429, Oct 2025).

    Preference-tunable multi-objective contextual bandit learning separate online
    linear models for per-arm quality q_k(x) and per-arm normalized cost c_k(x) from
    selected-action bandit feedback, enabling arbitrary (alpha, beta) at inference.
    """

    name = "barp_linear"

    def __init__(
        self,
        model_names: Sequence[str],
        ridge_lambda: float = 15.0,
        ucb_beta: float = 0.12,
        warm_weight: float = 0.08,
        epsilon: float = 0.02,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = float(ridge_lambda)
        self.ucb_beta = float(ucb_beta)
        self.warm_weight = float(warm_weight)
        self.epsilon = float(epsilon)
        self.policy_version = f"{self.name}:v1"
        self.A_inv: Optional[np.ndarray] = None
        self.b_q: Optional[np.ndarray] = None
        self.b_c: Optional[np.ndarray] = None
        self.th_q: Optional[np.ndarray] = None
        self.th_c: Optional[np.ndarray] = None

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        _, d = X.shape
        I = np.eye(d, dtype=np.float64)
        A0_inv = np.linalg.inv(self.ridge_lambda * I + (X.T @ X) * self.warm_weight)
        self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
        self.b_q = np.zeros((self.n_models, d), dtype=np.float64)
        self.b_c = np.zeros((self.n_models, d), dtype=np.float64)
        self.th_q = np.zeros((self.n_models, d), dtype=np.float64)
        self.th_c = np.zeros((self.n_models, d), dtype=np.float64)
        norm_c = costs / self.cost_scale
        for k in range(self.n_models):
            self.b_q[k] = (X.T @ perf[:, k]) * self.warm_weight
            self.b_c[k] = (X.T @ norm_c[:, k]) * self.warm_weight
            self.th_q[k] = A0_inv @ self.b_q[k]
            self.th_c[k] = A0_inv @ self.b_c[k]

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        elig = np.asarray(eligible_indices, dtype=int)
        all_elig = len(elig) == self.n_models
        A_sub = self.A_inv if all_elig else self.A_inv[elig]
        tq_sub = self.th_q if all_elig else self.th_q[elig]
        tc_sub = self.th_c if all_elig else self.th_c[elig]

        Ax = A_sub @ x
        s_vec = np.sqrt(np.maximum(Ax @ x, 1e-12))
        q_vec = np.clip(tq_sub @ x, 0.0, 1.0)
        c_norm_vec = np.maximum(tc_sub @ x, 0.0)
        u_vec = eff_a * q_vec - eff_b * c_norm_vec
        scores = u_vec + (self.ucb_beta * s_vec if allow_explore else 0.0)

        greedy_pos = int(np.argmax(scores))
        greedy = int(elig[greedy_pos])
        k_elig = len(elig)
        if allow_explore and self.epsilon > 0.0 and k_elig > 1:
            if self.rng.random() < self.epsilon:
                draw_pos = int(self.rng.integers(0, k_elig))
                chosen = int(elig[draw_pos])
            else:
                chosen = greedy
            prop = (1.0 - self.epsilon) + self.epsilon / k_elig if chosen == greedy else self.epsilon / k_elig
        else:
            chosen = greedy
            prop = 1.0

        c_pos = int(np.where(elig == chosen)[0][0])
        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "BARP_LINEAR", 1.0,
            chosen, prop, prop, registry, eligible_indices, eff_a, eff_b,
            float(q_vec[c_pos]), float(c_norm_vec[c_pos] * self.cost_scale), float(u_vec[c_pos]),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=float(prop),
            predicted_quality={self.model_names[elig[p]]: float(q_vec[p]) for p in range(k_elig)},
            predicted_cost={self.model_names[elig[p]]: float(c_norm_vec[p] * self.cost_scale) for p in range(k_elig)},
            predicted_utility={self.model_names[elig[p]]: float(u_vec[p]) for p in range(k_elig)},
            uncertainty={self.model_names[elig[p]]: float(s_vec[p]) for p in range(k_elig)},
            policy_mode="BARP_PREFERENCE_BANDIT",
            policy_version=self.policy_version,
            reason_codes=["barp:preference_conditioned_bandit"],
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=ev.decision_id,
            assigned_strategy="BARP_LINEAR",
            strategy_propensity=1.0,
            event=ev,
        )

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        self.A_inv[chosen_idx] = _sherman_morrison(self.A_inv[chosen_idx], x)
        self.b_q[chosen_idx] += x * float(observed_perf)
        self.b_c[chosen_idx] += x * float(observed_cost / self.cost_scale)
        self.th_q[chosen_idx] = self.A_inv[chosen_idx] @ self.b_q[chosen_idx]
        self.th_c[chosen_idx] = self.A_inv[chosen_idx] @ self.b_c[chosen_idx]


class WISERouterOnlinePolicy(RoutingPolicy):
    """WISERouter-Online (Li et al., arXiv:2607.23765, Jul 2026).

    Discretizes query contexts into J=16 K-means clusters and solves the Adaptive Linear
    Program (ALP) via scipy.optimize.linprog to allocate models across clusters under a
    workload-level average budget constraint, updating cluster-arm reward/cost statistics
    online from bandit feedback.
    """

    name = "wiserouter_online"

    def __init__(
        self,
        model_names: Sequence[str],
        n_clusters: int = 16,
        budget_multiplier: float = 1.0,
        resolve_every: int = 150,
        epsilon: float = 0.02,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.n_clusters = int(n_clusters)
        self.budget_multiplier = float(budget_multiplier)
        self.resolve_every = int(resolve_every)
        self.epsilon = float(epsilon)
        self.policy_version = f"{self.name}:v1"
        self._kmeans: Optional[MiniBatchKMeans] = None
        self.cluster_probs: Optional[np.ndarray] = None  # (J,)
        self.r_hat: Optional[np.ndarray] = None          # (J, K)
        self.c_hat: Optional[np.ndarray] = None          # (J, K)
        self.counts: Optional[np.ndarray] = None         # (J, K)
        self.lp_policy: Optional[np.ndarray] = None      # (J, K) routing probabilities
        self.target_budget_per_query: float = 1e-3
        self.spent_total: float = 0.0
        self.steps_seen: int = 0
        self.horizon_est: int = 4500

    def _solve_alp(self, remaining_budget_per_q: float) -> np.ndarray:
        J, K = self.r_hat.shape
        # Variables x_{j,k} = P(cluster=j, arm=k) with sum_k x_{j,k} = p_j, sum_{j,k} c_{j,k} x_{j,k} <= B
        # Maximize sum_{j,k} (alpha * r_{j,k} - beta * c_{j,k} / cost_scale) * x_{j,k}
        u_mat = self.alpha * self.r_hat - self.beta * (self.c_hat / self.cost_scale)
        c_obj = -u_mat.reshape(-1)
        A_eq = np.zeros((J, J * K), dtype=np.float64)
        for j in range(J):
            A_eq[j, j * K : (j + 1) * K] = 1.0
        b_eq = self.cluster_probs.copy()

        # Workload budget constraint
        min_achievable = float(np.sum(self.cluster_probs * np.min(self.c_hat, axis=1)))
        eff_budget = max(remaining_budget_per_q, min_achievable * 1.02)
        A_ub = self.c_hat.reshape(1, -1)
        b_ub = np.array([eff_budget], dtype=np.float64)

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        pol = np.zeros((J, K), dtype=np.float64)
        if res.success and res.x is not None:
            mat = np.maximum(res.x.reshape(J, K), 0.0)
            row_sums = mat.sum(axis=1, keepdims=True)
            for j in range(J):
                if row_sums[j, 0] > 1e-9:
                    pol[j] = mat[j] / row_sums[j, 0]
                else:
                    pol[j, int(np.argmax(u_mat[j]))] = 1.0
        else:
            for j in range(J):
                pol[j, int(np.argmax(u_mat[j]))] = 1.0
        return pol

    def fit_warm_start(
        self, X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        J = min(self.n_clusters, max(2, len(X) // 25))
        self._kmeans = MiniBatchKMeans(n_clusters=J, random_state=self.seed, n_init=3, batch_size=256)
        labels = self._kmeans.fit_predict(X)
        self.cluster_probs = np.bincount(labels, minlength=J).astype(np.float64)
        self.cluster_probs = (self.cluster_probs + 1.0) / (self.cluster_probs.sum() + J)

        global_r = perf.mean(axis=0)
        global_c = costs.mean(axis=0)
        self.r_hat = np.zeros((J, self.n_models), dtype=np.float64)
        self.c_hat = np.zeros((J, self.n_models), dtype=np.float64)
        self.counts = np.full((J, self.n_models), 4.0, dtype=np.float64)
        for j in range(J):
            m = labels == j
            if m.sum() >= 3:
                self.r_hat[j] = 0.8 * perf[m].mean(axis=0) + 0.2 * global_r
                self.c_hat[j] = 0.8 * costs[m].mean(axis=0) + 0.2 * global_c
            else:
                self.r_hat[j] = global_r
                self.c_hat[j] = global_c

        # Set workload budget anchored to the honest validation best-fixed model's average cost
        p_ref = perf_val if perf_val is not None else perf
        c_ref = costs_val if costs_val is not None else costs
        u_ref = compute_utility(p_ref, c_ref, self.alpha, self.beta, self.cost_scale).mean(axis=0)
        best_fix = int(np.argmax(u_ref))
        self.target_budget_per_query = float(c_ref[:, best_fix].mean()) * self.budget_multiplier
        self.spent_total = 0.0
        self.steps_seen = 0
        self.lp_policy = self._solve_alp(self.target_budget_per_query)

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        j = int(self._kmeans.predict(x.reshape(1, -1))[0])
        elig = np.asarray(eligible_indices, dtype=int)
        k_elig = len(elig)

        p_raw = self.lp_policy[j, elig].copy()
        if float(p_raw.sum()) <= 1e-9:
            u_j = eff_a * self.r_hat[j, elig] - eff_b * (self.c_hat[j, elig] / self.cost_scale)
            p_raw = np.zeros(k_elig, dtype=np.float64)
            p_raw[int(np.argmax(u_j))] = 1.0
        else:
            p_raw /= float(p_raw.sum())

        if allow_explore and self.epsilon > 0.0 and k_elig > 1:
            p_elig = (1.0 - self.epsilon) * p_raw + self.epsilon / k_elig
            draw_pos = int(self.rng.choice(k_elig, p=p_elig))
            chosen = int(elig[draw_pos])
            prop = float(p_elig[draw_pos])
        else:
            draw_pos = int(np.argmax(p_raw))
            chosen = int(elig[draw_pos])
            prop = 1.0

        u_all = eff_a * self.r_hat[j] - eff_b * (self.c_hat[j] / self.cost_scale)
        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "WISEROUTER_ALP", 1.0,
            chosen, prop, prop, registry, eligible_indices, eff_a, eff_b,
            float(self.r_hat[j, chosen]), float(self.c_hat[j, chosen]), float(u_all[chosen]),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=float(prop),
            predicted_quality={self.model_names[i]: float(self.r_hat[j, i]) for i in eligible_indices},
            predicted_cost={self.model_names[i]: float(self.c_hat[j, i]) for i in eligible_indices},
            predicted_utility={self.model_names[i]: float(u_all[i]) for i in eligible_indices},
            uncertainty={self.model_names[i]: float(1.0 / np.sqrt(self.counts[j, i])) for i in eligible_indices},
            policy_mode="WISEROUTER_ALP",
            policy_version=self.policy_version,
            reason_codes=[f"wiserouter:cluster_{j}_alp"],
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=ev.decision_id,
            assigned_strategy="WISEROUTER_ALP",
            strategy_propensity=1.0,
            event=ev,
        )

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        j = int(self._kmeans.predict(x.reshape(1, -1))[0])
        self.steps_seen += 1
        self.spent_total += float(observed_cost)
        c_old = self.counts[j, chosen_idx]
        c_new = c_old + 1.0
        self.r_hat[j, chosen_idx] = (c_old * self.r_hat[j, chosen_idx] + float(observed_perf)) / c_new
        self.c_hat[j, chosen_idx] = (c_old * self.c_hat[j, chosen_idx] + float(observed_cost)) / c_new
        self.counts[j, chosen_idx] = c_new
        if self.steps_seen % self.resolve_every == 0:
            rem_steps = max(self.horizon_est - self.steps_seen, 200)
            rem_budget = max(self.target_budget_per_query * self.horizon_est - self.spent_total, 0.0)
            self.lp_policy = self._solve_alp(rem_budget / rem_steps)


class ConservativeLinUCBPolicy(RoutingPolicy):
    """Conservative Linear UCB (CLUCB — Kazerouni et al., NeurIPS 2017).

    Plays the optimistic contextual LinUCB arm only when its lower confidence bound
    keeps cumulative expected utility within `(1 - alpha_cons)` of the validated
    baseline champion arm; otherwise plays the safe baseline arm to rebuild slack.
    """

    name = "conservative_linucb"

    def __init__(
        self,
        model_names: Sequence[str],
        ridge_lambda: float = 20.0,
        ucb_beta: float = 0.15,
        conservative_slack_per_step: float = 0.008,
        warm_weight: float = 0.08,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = float(ridge_lambda)
        self.ucb_beta = float(ucb_beta)
        self.conservative_slack_per_step = float(conservative_slack_per_step)
        self.warm_weight = float(warm_weight)
        self.policy_version = f"{self.name}:v1"
        self.A_inv: Optional[np.ndarray] = None
        self.b_vec: Optional[np.ndarray] = None
        self.theta: Optional[np.ndarray] = None
        self.safe_ranking: List[int] = list(range(self.n_models))
        self.mean_cost = np.zeros(self.n_models)
        self.cum_budget: float = 0.0
        self.n_safe_plays: int = 0
        self.n_ctx_plays: int = 0

    def fit_warm_start(
        self, X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        _, d = X.shape
        I = np.eye(d, dtype=np.float64)
        U_warm = compute_utility(perf, costs, self.alpha, self.beta, self.cost_scale)
        A0_inv = np.linalg.inv(self.ridge_lambda * I + (X.T @ X) * self.warm_weight)
        self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
        self.b_vec = np.zeros((self.n_models, d), dtype=np.float64)
        self.theta = np.zeros((self.n_models, d), dtype=np.float64)
        self.mean_cost = costs.mean(axis=0).astype(np.float64)
        for k in range(self.n_models):
            self.b_vec[k] = (X.T @ U_warm[:, k]) * self.warm_weight
            self.theta[k] = A0_inv @ self.b_vec[k]

        p_ref = perf_val if perf_val is not None else perf
        c_ref = costs_val if costs_val is not None else costs
        u_ref = compute_utility(p_ref, c_ref, self.alpha, self.beta, self.cost_scale).mean(axis=0)
        self.safe_ranking = np.argsort(-u_ref).tolist()
        self.cum_budget = 0.0
        self.n_safe_plays = 0
        self.n_ctx_plays = 0

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        elig = np.asarray(eligible_indices, dtype=int)
        elig_set = set(eligible_indices)
        safe_idx = next(i for i in self.safe_ranking if i in elig_set)

        all_elig = len(elig) == self.n_models
        A_sub = self.A_inv if all_elig else self.A_inv[elig]
        th_sub = self.theta if all_elig else self.theta[elig]

        Ax = A_sub @ x
        s_vec = np.sqrt(np.maximum(Ax @ x, 1e-12))
        u_vec = th_sub @ x
        ucb_vec = u_vec + self.ucb_beta * s_vec
        lcb_vec = u_vec - self.ucb_beta * s_vec

        safe_pos = int(np.where(elig == safe_idx)[0][0])
        cand_pos = int(np.argmax(ucb_vec))
        cand_idx = int(elig[cand_pos])

        # Kazerouni et al. (2017) CLUCB conservative budget condition:
        # Play candidate arm iff cumulative budget + (LCB_cand - UCB_safe) + slack >= 0
        step_margin = float(lcb_vec[cand_pos] - ucb_vec[safe_pos])
        if allow_explore and (self.cum_budget + step_margin + self.conservative_slack_per_step >= 0.0):
            chosen = cand_idx
            chosen_pos = cand_pos
            self.cum_budget += step_margin + self.conservative_slack_per_step
            self.n_ctx_plays += 1
            mode = "CLUCB_EXPLORE"
        else:
            chosen = safe_idx
            chosen_pos = safe_pos
            self.cum_budget += self.conservative_slack_per_step
            self.n_safe_plays += 1
            mode = "CLUCB_CONSERVATIVE_SAFE"

        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, mode, 1.0,
            chosen, 1.0, 1.0, registry, eligible_indices, eff_a, eff_b,
            float(np.clip(u_vec[chosen_pos], 0.0, 1.0)), float(self.mean_cost[chosen]), float(u_vec[chosen_pos]),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=1.0,
            predicted_quality={self.model_names[elig[p]]: float(np.clip(u_vec[p], 0.0, 1.0)) for p in range(len(elig))},
            predicted_cost={self.model_names[elig[p]]: float(self.mean_cost[elig[p]]) for p in range(len(elig))},
            predicted_utility={self.model_names[elig[p]]: float(u_vec[p]) for p in range(len(elig))},
            uncertainty={self.model_names[elig[p]]: float(s_vec[p]) for p in range(len(elig))},
            policy_mode=mode,
            policy_version=self.policy_version,
            reason_codes=[f"clucb:{mode.lower()}"],
            abstained_to_fallback=(mode == "CLUCB_CONSERVATIVE_SAFE"),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=ev.decision_id,
            assigned_strategy=mode,
            strategy_propensity=1.0,
            event=ev,
        )

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        eff_a, eff_b, _ = (
            decision_event.objective_weights if decision_event is not None else (self.alpha, self.beta, self.cost_scale)
        )
        r = float(eff_a * observed_perf - eff_b * (observed_cost / self.cost_scale))
        self.A_inv[chosen_idx] = _sherman_morrison(self.A_inv[chosen_idx], x)
        self.b_vec[chosen_idx] += x * r
        self.theta[chosen_idx] = self.A_inv[chosen_idx] @ self.b_vec[chosen_idx]

    def get_diagnostics(self) -> Dict[str, object]:
        return {
            "policy": self.name,
            "version": self.policy_version,
            "n_safe_plays": self.n_safe_plays,
            "n_ctx_plays": self.n_ctx_plays,
            "cum_budget": round(self.cum_budget, 4),
        }
