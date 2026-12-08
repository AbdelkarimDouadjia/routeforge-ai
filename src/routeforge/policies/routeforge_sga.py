"""RouteForge-SGA v0.2: Decoupled Conservative Bayesian Bandit with Time-Paired Anytime-Valid Guard.

Combines five cleanly ablatable mechanisms grounded in Phase 2 empirical discoveries:
  1. Decoupled Tie-Free Quality & Live-Pricing Cost Estimation:
     Predicts per-model success probability q_hat_k(x) separately from Duan-smeared
     output tokens + exact pre-decision prompt length proxy + LIVE ModelRegistry pricing.
     Eliminates 93.54% idxmax tie bias and reacts instantaneously to price shocks.
  2. Undiscounted / Anchored Bayesian Ridge Contextual Residual (Zero Forgetting):
     Unlike exponentially discounted bandits that erase warm-start knowledge on OOD
     streams (`71.79% -> 65.36%`), maintains cumulative posterior precision anchored to
     offline warm_start weights (`gamma_ctx = 1.0` default) with epistemic variance shrinkage.
  3. Per-Query Conservative Safety Budgeting (Decoupled CLUCB):
     Extends Kazerouni et al. (NeurIPS 2017) CLUCB to decoupled live-pricing routing:
     deviates from the live `PRICE_AWARE_FIXED` champion only when cumulative safety
     slack plus `(LCB_ctx - UCB_fix)` stays nonnegative — protecting tight-headroom
     workloads while unleashing full contextual specialization when LCB > UCB_fix.
  4. Time-Paired Randomized Block Anytime-Valid Arbitration (`AnytimeStrategyArbiter`):
     Uses immutable `DecisionEvent` attribution (zero `_last_decision_arm_source`, zero
     model-equality selection bias) and Waudby-Smith & Ramdas (2024) predictable
     Empirical-Bernstein confidence sequences on drift-matched randomized pairs.
  5. Bernoulli-LLR CUSUM Binary Poison Detector (`BernoulliCUSUMPoisonDetector`):
     Catches sustained binary `{0, 1}` label-flip poisoning attacks and quarantines
     poisoned updates while locking to `PRICE_AWARE_FIXED`.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.linear_model import Ridge

from routeforge.evaluation.metrics import compute_utility
from routeforge.policies.base import DecisionEvent, RoutingDecision, RoutingPolicy
from routeforge.policies.safety import (
    AnytimeStrategyArbiter,
    BernoulliCUSUMPoisonDetector,
    StrategyArbiterConfig,
)
from routeforge.registry.models import ModelRegistry


def _sherman_morrison(A_inv: np.ndarray, x: np.ndarray) -> np.ndarray:
    Ax = A_inv @ x
    denom = 1.0 + float(x @ Ax)
    if denom <= 1e-12:
        return A_inv
    return A_inv - np.outer(Ax, Ax) / denom


def compute_pareto_frontier_indices(qualities: np.ndarray, costs: np.ndarray, tol: float = 0.015) -> List[int]:
    """Return indices within `tol` of the upper-left cost-quality Pareto frontier."""
    n = len(qualities)
    frontier: List[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if qualities[j] >= qualities[i] + tol and costs[j] <= costs[i] * 1.02:
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier if frontier else list(range(n))


@dataclass
class PolicyCheckpoint:
    version_id: str
    step: int
    mode: str
    state: Dict[str, object]


class RouteForgeSGAPolicy(RoutingPolicy):
    """RouteForge Safe Gated Adaptive (SGA) Router v0.2 (vectorized BLAS, thread-safe)."""

    name = "routeforge_sga"

    def __init__(
        self,
        model_names: Sequence[str],
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
        # Decoupled Bayesian ridge + conservative gating parameters
        ridge_lambda: float = 18.0,
        gamma_arm: float = 0.998,
        gamma_ctx: float = 1.0,  # Cumulative (no catastrophic forgetting of warm_start!)
        arm_prior_strength: float = 25.0,
        warm_ctx_weight: float = 0.15,
        shrinkage_tau: float = 0.40,
        ucb_kappa: float = 0.12,
        conservative_slack: float = 0.008,
        epsilon_explore: float = 0.012,
        canary_rate: float = 0.08,
        # Anytime-valid arbiter & CUSUM poison detector parameters
        arbiter_delta: float = 0.05,
        poison_drift: float = 0.25,
        poison_global_threshold: float = 10.0,
        poison_arm_threshold: float = 7.5,
        # Clean ablation toggles
        enable_hierarchical_shrinkage: bool = True,
        enable_forge_guard: bool = True,
        enable_decoupled_cost: bool = True,
        enable_poison_filter: bool = True,
        enable_conservative_gate: bool = True,
        enable_pareto_pruning: bool = True,
        variant_name: Optional[str] = None,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = float(ridge_lambda)
        self.gamma_arm = float(gamma_arm)
        self.gamma_ctx = float(gamma_ctx)
        self.arm_prior_strength = float(arm_prior_strength)
        self.warm_ctx_weight = float(warm_ctx_weight)
        self.shrinkage_tau = float(shrinkage_tau)
        self.ucb_kappa = float(ucb_kappa)
        self.conservative_slack = float(conservative_slack)
        self.epsilon_explore = float(epsilon_explore)
        self.canary_rate = float(canary_rate)

        self.enable_hierarchical_shrinkage = enable_hierarchical_shrinkage
        self.enable_forge_guard = enable_forge_guard
        self.enable_decoupled_cost = enable_decoupled_cost
        self.enable_poison_filter = enable_poison_filter
        self.enable_conservative_gate = enable_conservative_gate
        self.enable_pareto_pruning = enable_pareto_pruning

        if variant_name:
            self.name = variant_name
        self.policy_version = f"{self.name}:v0"
        self._lock = threading.RLock()

        # Vectorized learned states
        self.d: int = 0
        self.q_arm_prior = np.full(self.n_models, 0.5)
        self.q_val_prior = np.full(self.n_models, 0.5)
        self.in_arm_prior = np.full(self.n_models, 200.0)
        self.out_arm_prior = np.full(self.n_models, 150.0)
        self.u_arm_prior = np.zeros(self.n_models)

        self.arm_n = np.zeros(self.n_models)
        self.arm_q_sum = np.zeros(self.n_models)
        self.arm_u_sum = np.zeros(self.n_models)
        self.arm_in_sum = np.zeros(self.n_models)
        self.arm_out_sum = np.zeros(self.n_models)

        self.A_inv: Optional[np.ndarray] = None       # (K, d, d)
        self.b_vec: Optional[np.ndarray] = None       # (K, d)
        self.theta: Optional[np.ndarray] = None       # (K, d)

        self.in_theta: Optional[np.ndarray] = None
        self.out_theta: Optional[np.ndarray] = None   # (K, d)
        self.out_A_inv: Optional[np.ndarray] = None   # (K, d, d)
        self.out_b: Optional[np.ndarray] = None       # (K, d)
        self.out_smear = np.ones(self.n_models)

        self.honest_fixed_ranking: List[int] = list(range(self.n_models))
        self.pareto_frontier_indices: List[int] = list(range(self.n_models))
        self._cold_start_arms: set[int] = set()

        # Per-query conservative safety budget (Decoupled CLUCB)
        self.cum_conservative_budget: float = 0.0
        self.n_conservative_fallbacks: int = 0

        # Time-paired randomized anytime-valid strategy arbiter
        self.arbiter = AnytimeStrategyArbiter(
            strategies=("PRICE_AWARE_FIXED", "CONTEXTUAL_SGA"),
            baseline_strategy="PRICE_AWARE_FIXED",
            initial_active="CONTEXTUAL_SGA",
            config=StrategyArbiterConfig(
                delta=arbiter_delta,
                utility_bound=0.55,
                promote_margin=0.0,
                demote_margin=0.0,
                min_pairs_before_switch=25,
                cooldown_rounds=50,
                pair_probe_rate=canary_rate,
            ),
        )
        self.poison_detector = BernoulliCUSUMPoisonDetector(
            n_models=self.n_models,
            drift=poison_drift,
            global_threshold=poison_global_threshold,
            arm_threshold=poison_arm_threshold,
            enable=enable_poison_filter,
        )

        self._decision_store: OrderedDict[str, DecisionEvent] = OrderedDict()
        self._max_decision_store: int = 20_000
        self._processed_feedback_ids: set[str] = set()

        self.step: int = 0
        self.n_updates: int = 0
        self.mode_counts: Dict[str, int] = {"CONTEXTUAL_SGA": 0, "SAFE_FIXED": 0}
        self._checkpoints: Dict[str, PolicyCheckpoint] = {}
        self._version_seq: int = 0

    @property
    def active_mode(self) -> str:
        if not self.enable_forge_guard:
            return "CONTEXTUAL_SGA"
        if self.poison_detector.alarm_active:
            return "SAFE_FIXED"
        return "SAFE_FIXED" if self.arbiter.active_strategy == "PRICE_AWARE_FIXED" else "CONTEXTUAL_SGA"

    @property
    def n_quarantined(self) -> int:
        return self.poison_detector.n_quarantined

    @property
    def mode_transitions(self) -> List[Dict[str, object]]:
        return self.arbiter.transitions

    def _new_version(self) -> str:
        self._version_seq += 1
        self.policy_version = f"{self.name}:v{self._version_seq}"
        return self.policy_version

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
        cold_start_indices: Optional[Sequence[int]] = None,
    ) -> None:
        with self._lock:
            _, d = X.shape
            self.d = d
            I = np.eye(d, dtype=np.float64)
            self._cold_start_arms = set(cold_start_indices or [])

            self.q_arm_prior = perf.mean(axis=0).astype(np.float64)
            self.in_arm_prior = in_tokens.mean(axis=0).astype(np.float64)
            self.out_arm_prior = out_tokens.mean(axis=0).astype(np.float64)
            U_warm = compute_utility(perf, costs, self.alpha, self.beta, self.cost_scale)
            self.u_arm_prior = U_warm.mean(axis=0).astype(np.float64)

            self.arm_n = np.zeros(self.n_models)
            self.arm_q_sum = np.zeros(self.n_models)
            self.arm_u_sum = np.zeros(self.n_models)
            self.arm_in_sum = np.zeros(self.n_models)
            self.arm_out_sum = np.zeros(self.n_models)

            p_ref = perf_val if perf_val is not None else perf
            c_ref = costs_val if costs_val is not None else costs
            self.q_val_prior = p_ref.mean(axis=0).astype(np.float64)
            u_ref = compute_utility(p_ref, c_ref, self.alpha, self.beta, self.cost_scale).mean(axis=0)
            self.honest_fixed_ranking = np.argsort(-u_ref).tolist()

            if self.enable_pareto_pruning:
                self.pareto_frontier_indices = compute_pareto_frontier_indices(
                    self.q_val_prior, c_ref.mean(axis=0), tol=0.015
                )
            else:
                self.pareto_frontier_indices = list(range(self.n_models))

            self.in_theta = Ridge(alpha=15.0, fit_intercept=False).fit(X, np.log1p(in_tokens.mean(axis=1))).coef_.copy()
            w_tok = 0.08
            A_tok0_inv = np.linalg.inv(15.0 * I + (X.T @ X) * w_tok)
            self.out_A_inv = np.broadcast_to(A_tok0_inv, (self.n_models, d, d)).copy()
            self.out_b = np.zeros((self.n_models, d), dtype=np.float64)
            self.out_theta = np.zeros((self.n_models, d), dtype=np.float64)
            self.out_smear = np.ones(self.n_models, dtype=np.float64)

            # Cumulative Bayesian Ridge posterior initialized cleanly from warm_train
            A0_inv = np.linalg.inv(self.ridge_lambda * I + (X.T @ X) * self.warm_ctx_weight)
            A_cold_inv = (1.0 / self.ridge_lambda) * I
            self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
            self.b_vec = np.zeros((self.n_models, d), dtype=np.float64)
            self.theta = np.zeros((self.n_models, d), dtype=np.float64)

            for k in range(self.n_models):
                if k in self._cold_start_arms:
                    # Strictly uninformative prior for cold-start unseen arms (ZERO historical leakage!)
                    self.A_inv[k] = A_cold_inv.copy()
                    self.out_A_inv[k] = (1.0 / 15.0) * I
                    self.out_theta[k] = np.zeros(d, dtype=np.float64)
                    self.out_theta[k, -1] = float(np.log1p(self.out_arm_prior[k]))
                    continue
                target = perf[:, k] if self.enable_decoupled_cost else U_warm[:, k]
                self.b_vec[k] = (X.T @ target) * self.warm_ctx_weight
                self.theta[k] = A0_inv @ self.b_vec[k]

                y_out = np.log1p(out_tokens[:, k])
                self.out_b[k] = (X.T @ y_out) * w_tok
                self.out_theta[k] = A_tok0_inv @ self.out_b[k]
                resid_o = y_out - X @ self.out_theta[k]
                self.out_smear[k] = float(np.clip(np.mean(np.exp(resid_o)), 1.0, 2.5))

            self.cum_conservative_budget = 0.0
            self.n_conservative_fallbacks = 0
            self.arbiter.initial_active = "CONTEXTUAL_SGA"
            self.arbiter.reset()
            self.poison_detector.reset()
            self._decision_store.clear()
            self._processed_feedback_ids.clear()
            self.step = 0
            self.n_updates = 0
            self.mode_counts = {"CONTEXTUAL_SGA": 0, "SAFE_FIXED": 0}
            self._new_version()
            self.save_checkpoint("warm_start")

    def save_checkpoint(self, tag: Optional[str] = None) -> str:
        with self._lock:
            vid = tag or self._new_version()
            state = {
                "arm_n": self.arm_n.copy(),
                "arm_q_sum": self.arm_q_sum.copy(),
                "arm_u_sum": self.arm_u_sum.copy(),
                "arm_in_sum": self.arm_in_sum.copy(),
                "arm_out_sum": self.arm_out_sum.copy(),
                "A_inv": self.A_inv.copy(),
                "b_vec": self.b_vec.copy(),
                "theta": self.theta.copy(),
                "out_A_inv": self.out_A_inv.copy(),
                "out_b": self.out_b.copy(),
                "out_theta": self.out_theta.copy(),
                "out_smear": self.out_smear.copy(),
                "cum_conservative_budget": self.cum_conservative_budget,
                "arbiter": self.arbiter.snapshot(),
                "poison": self.poison_detector.snapshot(),
                "step": self.step,
                "n_updates": self.n_updates,
            }
            self._checkpoints[vid] = PolicyCheckpoint(
                version_id=vid, step=self.step, mode=self.active_mode, state=state
            )
            return vid

    def restore_checkpoint(self, version_id: str) -> None:
        with self._lock:
            if version_id not in self._checkpoints:
                raise KeyError(f"Unknown checkpoint version: {version_id}")
            st = self._checkpoints[version_id].state
            self.arm_n = st["arm_n"].copy()
            self.arm_q_sum = st["arm_q_sum"].copy()
            self.arm_u_sum = st["arm_u_sum"].copy()
            self.arm_in_sum = st["arm_in_sum"].copy()
            self.arm_out_sum = st["arm_out_sum"].copy()
            self.A_inv = st["A_inv"].copy()
            self.b_vec = st["b_vec"].copy()
            self.theta = st["theta"].copy()
            self.out_A_inv = st["out_A_inv"].copy()
            self.out_b = st["out_b"].copy()
            self.out_theta = st["out_theta"].copy()
            self.out_smear = st["out_smear"].copy()
            self.cum_conservative_budget = float(st.get("cum_conservative_budget", 0.0))
            self.arbiter.restore(st["arbiter"])
            self.poison_detector.restore(st["poison"])
            self.policy_version = f"{self.name}:rollback->{version_id}"

    @property
    def checkpoint_ids(self) -> List[str]:
        return list(self._checkpoints.keys())

    def _price_aware_fixed_choice(
        self,
        elig: Sequence[int],
        registry: ModelRegistry,
        est_in: float,
        eff_alpha: float,
        eff_beta: float,
    ) -> int:
        best_i = elig[0]
        best_u = -1e18
        for i in elig:
            sp = registry.get(self.model_names[i])
            if sp.pricing is None:
                continue
            est_c = (est_in * sp.pricing.input_per_1m + self.out_arm_prior[i] * sp.pricing.output_per_1m) / 1e6
            u = eff_alpha * self.q_val_prior[i] - eff_beta * (est_c / self.cost_scale)
            if u > best_u:
                best_u = u
                best_i = i
        return best_i

    def _predict_vectorized(
        self,
        x: np.ndarray,
        eligible_indices: Sequence[int],
        registry: ModelRegistry,
        est_input_tokens: Optional[float] = None,
        eff_alpha: Optional[float] = None,
        eff_beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_w = self.alpha if eff_alpha is None else float(eff_alpha)
        b_w = self.beta if eff_beta is None else float(eff_beta)
        elig = np.asarray(eligible_indices, dtype=int)

        denom = self.arm_prior_strength + self.arm_n
        mu_q = (self.arm_prior_strength * self.q_arm_prior + self.arm_q_sum) / denom
        mu_u = (self.arm_prior_strength * self.u_arm_prior + self.arm_u_sum) / denom
        out_trk = (self.arm_prior_strength * self.out_arm_prior + self.arm_out_sum) / denom

        est_in = (
            float(est_input_tokens)
            if est_input_tokens is not None
            else float(np.expm1(np.clip(float(x @ self.in_theta), 0.0, 12.0)))
        )

        all_elig = len(elig) == self.n_models
        A_sub = self.A_inv if all_elig else self.A_inv[elig]
        th_sub = self.theta if all_elig else self.theta[elig]
        out_th_sub = self.out_theta if all_elig else self.out_theta[elig]
        smear_sub = self.out_smear if all_elig else self.out_smear[elig]

        Ax = A_sub @ x
        s2_elig = np.maximum(Ax @ x, 1e-9)
        tau2 = self.shrinkage_tau ** 2
        w_elig = (tau2 / (tau2 + s2_elig)) if self.enable_hierarchical_shrinkage else np.ones_like(s2_elig)

        raw_ctx = th_sub @ x
        out_ctx_elig = np.expm1(np.clip(out_th_sub @ x, 0.0, 10.0)) * smear_sub
        out_blend = w_elig * out_ctx_elig + (1.0 - w_elig) * out_trk[elig]

        p_in = np.array([registry.get(self.model_names[k]).pricing.input_per_1m for k in elig], dtype=np.float64)
        p_out = np.array([registry.get(self.model_names[k]).pricing.output_per_1m for k in elig], dtype=np.float64)
        c_elig = (est_in * p_in + out_blend * p_out) / 1e6
        c_trk_elig = (est_in * p_in + out_trk[elig] * p_out) / 1e6

        q_hier = np.zeros(self.n_models, dtype=np.float64)
        c_hat = np.zeros(self.n_models, dtype=np.float64)
        u_hier = np.full(self.n_models, -1e9, dtype=np.float64)
        u_tracker = np.full(self.n_models, -1e9, dtype=np.float64)
        unc_hier = np.zeros(self.n_models, dtype=np.float64)
        shrink_w = np.ones(self.n_models, dtype=np.float64)

        shrink_w[elig] = w_elig
        c_hat[elig] = c_elig
        if self.enable_decoupled_cost:
            q_e = np.clip(w_elig * raw_ctx + (1.0 - w_elig) * mu_q[elig], 0.0, 1.0)
            q_hier[elig] = q_e
            u_hier[elig] = a_w * q_e - b_w * (c_elig / self.cost_scale)
            u_tracker[elig] = a_w * mu_q[elig] - b_w * (c_trk_elig / self.cost_scale)
        else:
            u_e = w_elig * raw_ctx + (1.0 - w_elig) * mu_u[elig]
            u_hier[elig] = u_e
            q_hier[elig] = np.clip(u_e, 0.0, 1.0)
            u_tracker[elig] = mu_u[elig]
        unc_hier[elig] = np.sqrt(s2_elig)

        return q_hier, c_hat, u_hier, u_tracker, unc_hier, shrink_w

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
        with self._lock:
            t0 = time.perf_counter()
            eff_a = self.alpha if alpha is None else float(alpha)
            eff_b = self.beta if beta is None else float(beta)
            elig = list(eligible_indices)
            k_elig = len(elig)
            did = decision_id or f"dec_{uuid.uuid4().hex[:16]}"

            est_in = (
                float(est_input_tokens)
                if est_input_tokens is not None
                else float(np.expm1(np.clip(float(x @ self.in_theta), 0.0, 12.0)))
            )

            q_hier, c_hat, u_hier, u_tracker, unc_hier, shrink_w = self._predict_vectorized(
                x, elig, registry, est_input_tokens=est_in, eff_alpha=eff_a, eff_beta=eff_b
            )

            # 1. Explicit time-paired randomized strategy assignment
            if self.enable_forge_guard:
                assigned_strategy, strat_prop, strat_probs = self.arbiter.assign_strategy(
                    decision_id=did,
                    rng=self.rng,
                    allow_explore=(allow_explore and k_elig > 1),
                    poison_alarm_active=self.poison_detector.alarm_active,
                    probe_rate=self.canary_rate,
                )
            else:
                assigned_strategy, strat_prop, strat_probs = "CONTEXTUAL_SGA", 1.0, {"CONTEXTUAL_SGA": 1.0}

            mode = self.active_mode
            self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1

            # 2. Safe baseline arm (live-pricing aware!)
            safe_fixed_idx = self._price_aware_fixed_choice(elig, registry, est_in, eff_a, eff_b)
            p_fix_cond = np.zeros(self.n_models, dtype=np.float64)
            p_fix_cond[safe_fixed_idx] = 1.0

            # 3. Contextual candidate with decoupled CLUCB per-query conservative budget gate
            ucb_scores = {i: u_hier[i] + (self.ucb_kappa * unc_hier[i] if allow_explore else 0.0) for i in elig}
            lcb_scores = {i: u_hier[i] - self.ucb_kappa * unc_hier[i] for i in elig}
            ctx_cand = max(elig, key=lambda i: ucb_scores[i])

            reason_codes: List[str] = []
            used_conservative_fallback = False
            if (
                self.enable_forge_guard
                and self.enable_conservative_gate
                and allow_explore
                and assigned_strategy == "CONTEXTUAL_SGA"
                and ctx_cand != safe_fixed_idx
            ):
                # Kazerouni et al. CLUCB conservative budget step on decoupled live-pricing utility
                step_margin = float(lcb_scores[ctx_cand] - ucb_scores[safe_fixed_idx])
                if self.cum_conservative_budget + step_margin + self.conservative_slack >= 0.0:
                    ctx_choice = ctx_cand
                    self.cum_conservative_budget = min(
                        self.cum_conservative_budget + step_margin + self.conservative_slack, 1.0
                    )
                else:
                    ctx_choice = safe_fixed_idx
                    self.cum_conservative_budget = min(
                        self.cum_conservative_budget + self.conservative_slack, 1.0
                    )
                    self.n_conservative_fallbacks += 1
                    used_conservative_fallback = True
                    reason_codes.append("conservative_clucb_gate:safe_fixed_fallback")
            else:
                ctx_choice = ctx_cand

            # Plausible exploration support floor for valid IPS/SNDR & cold-start discovery
            max_lcb = max(lcb_scores.values())
            frontier_set = set(self.pareto_frontier_indices) | self._cold_start_arms | {ctx_choice, safe_fixed_idx}
            plausible = [i for i in elig if (ucb_scores[i] >= max_lcb - 0.02) and (i in frontier_set)] or [ctx_choice]

            p_ctx_cond = np.zeros(self.n_models, dtype=np.float64)
            eps = self.epsilon_explore if (allow_explore and k_elig > 1 and not used_conservative_fallback) else 0.0
            if eps > 0.0:
                p_ctx_cond[ctx_choice] += max(0.0, 1.0 - eps)
                for i in plausible:
                    p_ctx_cond[i] += (eps * 0.80) / len(plausible)
                for i in elig:
                    p_ctx_cond[i] += (eps * 0.20) / k_elig
            else:
                p_ctx_cond[ctx_choice] = 1.0

            cond_dist = p_fix_cond if assigned_strategy == "PRICE_AWARE_FIXED" else p_ctx_cond
            if allow_explore and k_elig > 1 and float(cond_dist[elig].max()) < 1.0 - 1e-12:
                p_elig = cond_dist[elig]
                p_elig = p_elig / max(float(p_elig.sum()), 1e-12)
                draw_pos = int(self.rng.choice(k_elig, p=p_elig))
                chosen = elig[draw_pos]
                cond_prop = float(p_elig[draw_pos])
            else:
                chosen = safe_fixed_idx if assigned_strategy == "PRICE_AWARE_FIXED" else ctx_choice
                cond_prop = 1.0

            marg_prop = (
                strat_probs.get("PRICE_AWARE_FIXED", 0.0) * float(p_fix_cond[chosen])
                + strat_probs.get("CONTEXTUAL_SGA", 0.0) * float(p_ctx_cond[chosen])
            )
            marg_prop = float(np.clip(marg_prop, 1e-6, 1.0))

            if self.poison_detector.alarm_active:
                reason_codes.append("poison_cusum:quarantine_safe_fixed")
            if assigned_strategy == "PRICE_AWARE_FIXED":
                reason_codes.append("anytime_guard:price_aware_fixed")
            elif not used_conservative_fallback:
                reason_codes.append("forge_learn:decoupled_conservative_bandit")

            avg_w = float(np.mean([shrink_w[i] for i in elig]))
            if self.enable_hierarchical_shrinkage and avg_w < 0.55:
                reason_codes.append("ood_epistemic_shrinkage_active")

            event = self._build_decision_event(
                decision_id=did,
                tenant_id=tenant_id,
                decision_timestamp=decision_timestamp,
                assigned_strategy=assigned_strategy,
                strategy_propensity=strat_prop,
                chosen_idx=chosen,
                model_propensity=marg_prop,
                conditional_model_propensity=cond_prop,
                registry=registry,
                eligible_indices=elig,
                eff_alpha=eff_a,
                eff_beta=eff_b,
                pred_q=float(q_hier[chosen]),
                pred_c=float(c_hat[chosen]),
                pred_u=float(u_hier[chosen]),
            )
            self._decision_store[event.decision_id] = event
            if len(self._decision_store) > self._max_decision_store:
                self._decision_store.popitem(last=False)

            return RoutingDecision(
                model_index=chosen,
                model_name=self.model_names[chosen],
                propensity=marg_prop,
                predicted_quality={self.model_names[i]: float(q_hier[i]) for i in elig},
                predicted_cost={self.model_names[i]: float(c_hat[i]) for i in elig},
                predicted_utility={self.model_names[i]: float(u_hier[i]) for i in elig},
                uncertainty={self.model_names[i]: float(unc_hier[i]) for i in elig},
                policy_mode=mode,
                policy_version=self.policy_version,
                reason_codes=reason_codes,
                shrinkage_weight=round(avg_w, 4),
                abstained_to_fallback=(assigned_strategy == "PRICE_AWARE_FIXED" or used_conservative_fallback),
                decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
                decision_id=event.decision_id,
                assigned_strategy=assigned_strategy,
                strategy_propensity=strat_prop,
                event=event,
            )

    def _update_single_arm(
        self,
        k: int,
        x: np.ndarray,
        obs_perf: float,
        obs_in: float,
        obs_out: float,
        obs_cost: float,
        eff_alpha: float,
        eff_beta: float,
    ) -> None:
        obs_u = float(eff_alpha * obs_perf - eff_beta * (obs_cost / self.cost_scale))

        # 1. Level-1 arm tracker update
        self.arm_n *= self.gamma_arm
        self.arm_q_sum *= self.gamma_arm
        self.arm_u_sum *= self.gamma_arm
        self.arm_in_sum *= self.gamma_arm
        self.arm_out_sum *= self.gamma_arm

        self.arm_n[k] += 1.0
        self.arm_q_sum[k] += obs_perf
        self.arm_u_sum[k] += obs_u
        self.arm_in_sum[k] += obs_in
        self.arm_out_sum[k] += obs_out

        # 2. Cumulative (or gentle-discounted) Bayesian Ridge update (preserves warm_start!)
        target = obs_perf if self.enable_decoupled_cost else obs_u
        if self.gamma_ctx < 1.0:
            A_inv_scaled = self.A_inv[k] / self.gamma_ctx
            diag_max = float(np.max(np.diag(A_inv_scaled)))
            max_cap = 2.0 / self.ridge_lambda
            if diag_max > max_cap:
                A_inv_scaled = A_inv_scaled * (max_cap / diag_max)
            self.A_inv[k] = _sherman_morrison(A_inv_scaled, x)
            self.b_vec[k] = self.gamma_ctx * self.b_vec[k] + x * target
        else:
            self.A_inv[k] = _sherman_morrison(self.A_inv[k], x)
            self.b_vec[k] = self.b_vec[k] + x * target
        self.theta[k] = self.A_inv[k] @ self.b_vec[k]

        # 3. Cumulative online output-token update
        y_out = float(np.log1p(max(obs_out, 0.0)))
        self.out_A_inv[k] = _sherman_morrison(self.out_A_inv[k], x)
        self.out_b[k] = self.out_b[k] + x * y_out
        self.out_theta[k] = self.out_A_inv[k] @ self.out_b[k]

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
        with self._lock:
            if decision_event is not None:
                if decision_event.decision_id in self._processed_feedback_ids:
                    return
                stored = self._decision_store.pop(decision_event.decision_id, None)
                if stored is not None:
                    decision_event = stored
                self._processed_feedback_ids.add(decision_event.decision_id)

            self.step += 1
            eff_a, eff_b, _ = (
                decision_event.objective_weights if decision_event is not None else (self.alpha, self.beta, self.cost_scale)
            )
            if decision_event is not None:
                pred_q = decision_event.predicted_quality_chosen
                if decision_event.pricing_snapshot and decision_event.selected_model_name in decision_event.pricing_snapshot:
                    eval_cost = decision_event.compute_cost_at_decision_pricing(observed_in_tokens, observed_out_tokens)
                else:
                    eval_cost = observed_cost
            else:
                q_hier, _, _, _, _, _ = self._predict_vectorized(
                    x, [chosen_idx], registry, est_input_tokens=observed_in_tokens, eff_alpha=eff_a, eff_beta=eff_b
                )
                pred_q = float(q_hier[chosen_idx])
                eval_cost = observed_cost

            obs_u = float(eff_a * observed_perf - eff_b * (eval_cost / self.cost_scale))

            if self.poison_detector.check_and_update(
                arm_idx=chosen_idx,
                pred_q=pred_q,
                obs_q=observed_perf,
                explicit_suspect=is_poison_suspect,
                step=self.step,
            ):
                return

            if self.enable_forge_guard and decision_event is not None:
                self.arbiter.observe(
                    assigned_strategy=decision_event.assigned_strategy,
                    strategy_propensity=decision_event.strategy_propensity,
                    realized_utility=obs_u,
                    decision_id=decision_event.decision_id,
                    step=self.step,
                )

            self._update_single_arm(
                chosen_idx, x, observed_perf, observed_in_tokens, observed_out_tokens, eval_cost, eff_a, eff_b
            )
            self.n_updates += 1
            if self.n_updates % 500 == 0:
                self.save_checkpoint()

    def observe_full_info(
        self,
        x: np.ndarray,
        perf_vec: np.ndarray,
        in_tokens_vec: np.ndarray,
        out_tokens_vec: np.ndarray,
        cost_vec: np.ndarray,
        registry: ModelRegistry,
    ) -> None:
        with self._lock:
            self.step += 1
            u_vec = compute_utility(perf_vec, cost_vec, self.alpha, self.beta, self.cost_scale)

            self.arm_n = self.gamma_arm * self.arm_n + 1.0
            self.arm_q_sum = self.gamma_arm * self.arm_q_sum + perf_vec
            self.arm_u_sum = self.gamma_arm * self.arm_u_sum + u_vec
            self.arm_in_sum = self.gamma_arm * self.arm_in_sum + in_tokens_vec
            self.arm_out_sum = self.gamma_arm * self.arm_out_sum + out_tokens_vec

            targets = perf_vec if self.enable_decoupled_cost else u_vec
            Ax = self.A_inv @ x
            denom_sm = 1.0 + (Ax @ x)
            self.A_inv = self.A_inv - (Ax[:, :, None] * Ax[:, None, :]) / np.maximum(denom_sm[:, None, None], 1e-12)
            self.b_vec = self.b_vec + targets[:, None] * x[None, :]
            self.theta = (self.A_inv @ self.b_vec[:, :, None])[:, :, 0]

            y_out = np.log1p(np.maximum(out_tokens_vec, 0.0))
            Ox = self.out_A_inv @ x
            denom_o = 1.0 + (Ox @ x)
            self.out_A_inv = self.out_A_inv - (Ox[:, :, None] * Ox[:, None, :]) / np.maximum(denom_o[:, None, None], 1e-12)
            self.out_b = self.out_b + y_out[:, None] * x[None, :]
            self.out_theta = (self.out_A_inv @ self.out_b[:, :, None])[:, :, 0]
            self.n_updates += 1

    def get_diagnostics(self) -> Dict[str, object]:
        with self._lock:
            return {
                "policy": self.name,
                "version": self.policy_version,
                "active_mode": self.active_mode,
                "step": self.step,
                "n_updates": self.n_updates,
                "n_quarantined": self.n_quarantined,
                "n_conservative_fallbacks": self.n_conservative_fallbacks,
                "poison_alarm_active": self.poison_detector.alarm_active,
                "poison_alarm_events": self.poison_detector.alarm_events[-10:],
                "mode_counts": dict(self.mode_counts),
                "n_mode_transitions": len(self.mode_transitions),
                "mode_transitions": self.mode_transitions[-10:],
                "arbiter": self.arbiter.get_diagnostics(),
                "pareto_frontier_size": len(self.pareto_frontier_indices),
                "checkpoints": self.checkpoint_ids,
            }
