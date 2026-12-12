"""RouteForge-Meta (v0.2 Contribution A): Policy-Level Adaptive Meta-Router.

Explicitly arbitrates among four distinct decision strategies using Time-Paired
Randomized Block experimental monitors (`AnytimeStrategyArbiter`):

  1. PRICE_AWARE_FIXED     : Validation-selected fixed quality champion, re-ranked
                             instantaneously on live ModelRegistry pricing.
  2. FROZEN_OFFLINE_SGA    : Decoupled warm-start ridge quality + Duan-smeared output
                             token cost (frozen parameters).
  3. NONCONTEXTUAL_TRACKER : Discounted empirical arm quality tracker + live pricing.
  4. ONLINE_SGA_BANDIT     : Cumulative decoupled Bayesian ridge bandit with per-query
                             frontier exploration.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.linear_model import Ridge

from routeforge.evaluation.metrics import compute_utility
from routeforge.policies.base import DecisionEvent, RoutingDecision, RoutingPolicy
from routeforge.policies.routeforge_sga import (
    PolicyCheckpoint,
    _sherman_morrison,
    compute_pareto_frontier_indices,
)
from routeforge.policies.safety import (
    AnytimeStrategyArbiter,
    BernoulliCUSUMPoisonDetector,
    StrategyArbiterConfig,
)
from routeforge.registry.models import ModelRegistry


class RouteForgeMetaPolicy(RoutingPolicy):
    """Policy-level adaptive meta-router learning when contextual routing provides value."""

    name = "routeforge_meta"
    STRATEGIES = (
        "PRICE_AWARE_FIXED",
        "FROZEN_OFFLINE_SGA",
        "NONCONTEXTUAL_TRACKER",
        "ONLINE_SGA_BANDIT",
    )

    def __init__(
        self,
        model_names: Sequence[str],
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
        ridge_lambda: float = 18.0,
        gamma_arm: float = 0.996,
        arm_prior_strength: float = 20.0,
        warm_ctx_weight: float = 0.15,
        shrinkage_tau: float = 0.40,
        ucb_kappa: float = 0.12,
        conservative_slack: float = 0.008,
        epsilon_bandit: float = 0.012,
        meta_probe_rate: float = 0.14,
        arbiter_delta: float = 0.05,
        enable_poison_filter: bool = True,
        variant_name: Optional[str] = None,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = float(ridge_lambda)
        self.gamma_arm = float(gamma_arm)
        self.arm_prior_strength = float(arm_prior_strength)
        self.warm_ctx_weight = float(warm_ctx_weight)
        self.shrinkage_tau = float(shrinkage_tau)
        self.ucb_kappa = float(ucb_kappa)
        self.conservative_slack = float(conservative_slack)
        self.epsilon_bandit = float(epsilon_bandit)
        self.meta_probe_rate = float(meta_probe_rate)
        self.enable_poison_filter = bool(enable_poison_filter)

        if variant_name:
            self.name = variant_name
        self.policy_version = f"{self.name}:v0"
        self._lock = threading.RLock()

        self.d: int = 0
        self.q_arm_prior = np.full(self.n_models, 0.5)
        self.q_val_prior = np.full(self.n_models, 0.5)
        self.in_arm_prior = np.full(self.n_models, 200.0)
        self.out_arm_prior = np.full(self.n_models, 150.0)
        self.theta_warm: Optional[np.ndarray] = None
        self.in_theta: Optional[np.ndarray] = None
        self.out_theta_warm: Optional[np.ndarray] = None
        self.out_smear = np.ones(self.n_models)
        self.pareto_frontier: List[int] = list(range(self.n_models))
        self._cold_start_arms: set[int] = set()

        self.arm_n = np.zeros(self.n_models)
        self.arm_q_sum = np.zeros(self.n_models)
        self.arm_out_sum = np.zeros(self.n_models)
        self.A_inv: Optional[np.ndarray] = None
        self.b_vec: Optional[np.ndarray] = None
        self.theta_on: Optional[np.ndarray] = None
        self.out_A_inv: Optional[np.ndarray] = None
        self.out_b: Optional[np.ndarray] = None
        self.out_theta: Optional[np.ndarray] = None
        self.cum_conservative_budget: float = 0.0

        self.arbiter = AnytimeStrategyArbiter(
            strategies=self.STRATEGIES,
            baseline_strategy="PRICE_AWARE_FIXED",
            initial_active="ONLINE_SGA_BANDIT",
            config=StrategyArbiterConfig(
                delta=arbiter_delta,
                utility_bound=0.55,
                promote_margin=0.0,
                demote_margin=0.0,
                min_pairs_before_switch=25,
                cooldown_rounds=50,
                pair_probe_rate=meta_probe_rate,
            ),
        )
        self.poison_detector = BernoulliCUSUMPoisonDetector(
            n_models=self.n_models,
            drift=0.25,
            global_threshold=10.0,
            arm_threshold=7.5,
            enable=enable_poison_filter,
        )

        self._decision_store: OrderedDict[str, DecisionEvent] = OrderedDict()
        self._max_decision_store: int = 20_000
        self._processed_feedback_ids: set[str] = set()
        self._checkpoints: Dict[str, PolicyCheckpoint] = {}
        self._version_seq: int = 0
        self.step: int = 0
        self.n_updates: int = 0

    @property
    def active_mode(self) -> str:
        if self.poison_detector.alarm_active:
            return "PRICE_AWARE_FIXED"
        return self.arbiter.active_strategy

    @property
    def n_quarantined(self) -> int:
        return self.poison_detector.n_quarantined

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

            p_ref = perf_val if perf_val is not None else perf
            c_ref = costs_val if costs_val is not None else costs
            self.q_val_prior = p_ref.mean(axis=0).astype(np.float64)
            self.pareto_frontier = compute_pareto_frontier_indices(self.q_val_prior, c_ref.mean(axis=0), tol=0.015)

            self.in_theta = Ridge(alpha=15.0, fit_intercept=False).fit(X, np.log1p(in_tokens.mean(axis=1))).coef_.copy()
            w_tok = 0.08
            A_tok0_inv = np.linalg.inv(15.0 * I + (X.T @ X) * w_tok)
            self.out_A_inv = np.broadcast_to(A_tok0_inv, (self.n_models, d, d)).copy()
            self.out_b = np.zeros((self.n_models, d), dtype=np.float64)
            self.out_theta_warm = np.zeros((self.n_models, d), dtype=np.float64)
            self.out_theta = np.zeros((self.n_models, d), dtype=np.float64)
            self.out_smear = np.ones(self.n_models, dtype=np.float64)

            A0_inv = np.linalg.inv(self.ridge_lambda * I + (X.T @ X) * self.warm_ctx_weight)
            A_cold_inv = (1.0 / self.ridge_lambda) * I
            self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
            self.b_vec = np.zeros((self.n_models, d), dtype=np.float64)
            self.theta_warm = np.zeros((self.n_models, d), dtype=np.float64)
            self.theta_on = np.zeros((self.n_models, d), dtype=np.float64)

            for k in range(self.n_models):
                if k in self._cold_start_arms:
                    self.A_inv[k] = A_cold_inv.copy()
                    self.out_A_inv[k] = (1.0 / 15.0) * I
                    self.out_theta_warm[k, -1] = float(np.log1p(self.out_arm_prior[k]))
                    self.out_theta[k] = self.out_theta_warm[k].copy()
                    continue
                self.b_vec[k] = (X.T @ perf[:, k]) * self.warm_ctx_weight
                self.theta_warm[k] = A0_inv @ self.b_vec[k]
                self.theta_on[k] = self.theta_warm[k].copy()

                y_out = np.log1p(out_tokens[:, k])
                self.out_b[k] = (X.T @ y_out) * w_tok
                self.out_theta_warm[k] = A_tok0_inv @ self.out_b[k]
                self.out_theta[k] = self.out_theta_warm[k].copy()
                resid_o = y_out - X @ self.out_theta_warm[k]
                self.out_smear[k] = float(np.clip(np.mean(np.exp(resid_o)), 1.0, 2.5))

            self.arm_n = np.zeros(self.n_models)
            self.arm_q_sum = np.zeros(self.n_models)
            self.arm_out_sum = np.zeros(self.n_models)
            self.cum_conservative_budget = 0.0

            # Safe-by-Default warm-validation certification (ZERO test leakage!):
            # Start on ONLINE_SGA_BANDIT ONLY if offline contextual routing proves statistically
            # significant paired lift (lower 95% bound > +0.030) over PRICE_AWARE_FIXED on warm_val;
            # otherwise start conservatively on PRICE_AWARE_FIXED and require anytime-valid CS
            # certification online before promoting any challenger.
            init_active = "PRICE_AWARE_FIXED"
            if X_val is not None and perf_val is not None and costs_val is not None and len(X_val) >= 30:
                elig_all = list(range(self.n_models))
                in_mean = float(in_tokens.mean())
                diffs = np.zeros(len(X_val), dtype=np.float64)
                for i in range(len(X_val)):
                    _, _, u_off, u_fix, _, _, _ = self._strategy_scores(
                        X_val[i], elig_all, registry, in_mean, self.alpha, self.beta
                    )
                    p_off = int(np.argmax(u_off))
                    p_fix = int(np.argmax(u_fix))
                    u_real_off = self.alpha * perf_val[i, p_off] - self.beta * (costs_val[i, p_off] / self.cost_scale)
                    u_real_fix = self.alpha * perf_val[i, p_fix] - self.beta * (costs_val[i, p_fix] / self.cost_scale)
                    diffs[i] = float(u_real_off - u_real_fix)
                se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) + 1e-9
                if float(diffs.mean()) - 1.96 * se > 0.030:
                    init_active = "ONLINE_SGA_BANDIT"

            self.arbiter.initial_active = init_active
            self.arbiter.reset()
            self.poison_detector.reset()
            self._decision_store.clear()
            self._processed_feedback_ids.clear()
            self.step = 0
            self.n_updates = 0
            self._new_version()
            self.save_checkpoint("warm_start")

    def _strategy_scores(
        self,
        x: np.ndarray,
        elig: Sequence[int],
        registry: ModelRegistry,
        est_in: float,
        eff_a: float,
        eff_b: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        elig_arr = np.asarray(elig, dtype=int)
        p_in = np.array([registry.get(self.model_names[k]).pricing.input_per_1m for k in elig_arr], dtype=np.float64)
        p_out = np.array([registry.get(self.model_names[k]).pricing.output_per_1m for k in elig_arr], dtype=np.float64)

        # 1. PRICE_AWARE_FIXED
        c_fix_e = (est_in * p_in + self.out_arm_prior[elig_arr] * p_out) / 1e6
        u_fix = np.full(self.n_models, -1e9)
        u_fix[elig_arr] = eff_a * self.q_val_prior[elig_arr] - eff_b * (c_fix_e / self.cost_scale)

        # 2. FROZEN_OFFLINE_SGA
        all_elig = len(elig_arr) == self.n_models
        th_w = self.theta_warm if all_elig else self.theta_warm[elig_arr]
        out_tw = self.out_theta_warm if all_elig else self.out_theta_warm[elig_arr]
        sm_sub = self.out_smear if all_elig else self.out_smear[elig_arr]
        q_off_e = np.clip(th_w @ x, 0.0, 1.0)
        out_off_e = np.expm1(np.clip(out_tw @ x, 0.0, 10.0)) * sm_sub
        c_off_e = (est_in * p_in + out_off_e * p_out) / 1e6
        u_off = np.full(self.n_models, -1e9)
        u_off[elig_arr] = eff_a * q_off_e - eff_b * (c_off_e / self.cost_scale)

        # 3. NONCONTEXTUAL_TRACKER
        denom = self.arm_prior_strength + self.arm_n
        mu_q = (self.arm_prior_strength * self.q_arm_prior + self.arm_q_sum) / denom
        out_trk = (self.arm_prior_strength * self.out_arm_prior + self.arm_out_sum) / denom
        c_trk_e = (est_in * p_in + out_trk[elig_arr] * p_out) / 1e6
        u_trk = np.full(self.n_models, -1e9)
        u_trk[elig_arr] = eff_a * mu_q[elig_arr] - eff_b * (c_trk_e / self.cost_scale)

        # 4. ONLINE_SGA_BANDIT (cumulative decoupled Bayesian ridge + epistemic shrinkage)
        A_sub = self.A_inv if all_elig else self.A_inv[elig_arr]
        th_o = self.theta_on if all_elig else self.theta_on[elig_arr]
        out_to = self.out_theta if all_elig else self.out_theta[elig_arr]
        Ax = A_sub @ x
        s2_e = np.maximum(Ax @ x, 1e-9)
        tau2 = self.shrinkage_tau ** 2
        w_e = tau2 / (tau2 + s2_e)
        q_on_e = np.clip(w_e * (th_o @ x) + (1.0 - w_e) * mu_q[elig_arr], 0.0, 1.0)
        out_on_e = w_e * (np.expm1(np.clip(out_to @ x, 0.0, 10.0)) * sm_sub) + (1.0 - w_e) * out_trk[elig_arr]
        c_on_e = (est_in * p_in + out_on_e * p_out) / 1e6
        u_on = np.full(self.n_models, -1e9)
        u_on[elig_arr] = eff_a * q_on_e - eff_b * (c_on_e / self.cost_scale)

        unc = np.zeros(self.n_models)
        unc[elig_arr] = np.sqrt(s2_e)

        q_out = np.zeros(self.n_models)
        c_out = np.zeros(self.n_models)
        q_out[elig_arr] = q_on_e
        c_out[elig_arr] = c_on_e
        return q_out, c_out, u_off, u_fix, u_trk, u_on, unc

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

            q_on, c_on, u_off, u_fix, u_trk, u_on, unc = self._strategy_scores(
                x, elig, registry, est_in, eff_a, eff_b
            )

            assigned, strat_prop, strat_probs = self.arbiter.assign_strategy(
                decision_id=did,
                rng=self.rng,
                allow_explore=(allow_explore and k_elig > 1),
                poison_alarm_active=self.poison_detector.alarm_active,
                probe_rate=self.meta_probe_rate,
            )

            p_cond: Dict[str, np.ndarray] = {}
            fix_choice = max(elig, key=lambda i: u_fix[i])
            p_f = np.zeros(self.n_models)
            p_f[fix_choice] = 1.0
            p_cond["PRICE_AWARE_FIXED"] = p_f

            off_choice = max(elig, key=lambda i: u_off[i])
            p_o = np.zeros(self.n_models)
            p_o[off_choice] = 1.0
            p_cond["FROZEN_OFFLINE_SGA"] = p_o

            trk_choice = max(elig, key=lambda i: u_trk[i] + (0.06 * unc[i] if allow_explore else 0.0))
            p_t = np.zeros(self.n_models)
            p_t[trk_choice] = 1.0
            p_cond["NONCONTEXTUAL_TRACKER"] = p_t

            # Pure ONLINE_SGA_BANDIT challenger (outer AnytimeStrategyArbiter IS the safety gate!)
            ucb_s = {i: u_on[i] + (self.ucb_kappa * unc[i] if allow_explore else 0.0) for i in elig}
            lcb_s = {i: u_on[i] - self.ucb_kappa * unc[i] for i in elig}
            on_choice = max(elig, key=lambda i: ucb_s[i])
            used_cons_fb = False

            max_lcb = max(lcb_s.values())
            frontier_set = set(self.pareto_frontier) | self._cold_start_arms | {on_choice, fix_choice}
            plausible = [i for i in elig if (ucb_s[i] >= max_lcb - 0.02) and (i in frontier_set)] or [on_choice]
            p_b = np.zeros(self.n_models)
            eps = self.epsilon_bandit if (allow_explore and k_elig > 1 and not used_cons_fb) else 0.0
            if eps > 0.0:
                p_b[on_choice] += max(0.0, 1.0 - eps)
                for i in plausible:
                    p_b[i] += (eps * 0.80) / len(plausible)
                for i in elig:
                    p_b[i] += (eps * 0.20) / k_elig
            else:
                p_b[on_choice] = 1.0
            p_cond["ONLINE_SGA_BANDIT"] = p_b

            dist = p_cond[assigned]
            if allow_explore and k_elig > 1 and float(dist[elig].max()) < 1.0 - 1e-12:
                p_e = dist[elig]
                p_e /= max(float(p_e.sum()), 1e-12)
                pos = int(self.rng.choice(k_elig, p=p_e))
                chosen = elig[pos]
                cond_prop = float(p_e[pos])
            else:
                chosen = max(elig, key=lambda i: dist[i])
                cond_prop = 1.0

            marginal = sum(strat_probs[s] * p_cond[s] for s in self.STRATEGIES)
            marg_prop = float(marginal[chosen])

            u_active = {
                "PRICE_AWARE_FIXED": u_fix,
                "FROZEN_OFFLINE_SGA": u_off,
                "NONCONTEXTUAL_TRACKER": u_trk,
                "ONLINE_SGA_BANDIT": u_on,
            }[assigned]

            event = self._build_decision_event(
                decision_id=did,
                tenant_id=tenant_id,
                decision_timestamp=decision_timestamp,
                assigned_strategy=assigned,
                strategy_propensity=strat_prop,
                chosen_idx=chosen,
                model_propensity=marg_prop,
                conditional_model_propensity=cond_prop,
                registry=registry,
                eligible_indices=elig,
                eff_alpha=eff_a,
                eff_beta=eff_b,
                pred_q=float(q_on[chosen]),
                pred_c=float(c_on[chosen]),
                pred_u=float(u_active[chosen]),
            )
            self._decision_store[event.decision_id] = event
            if len(self._decision_store) > self._max_decision_store:
                self._decision_store.popitem(last=False)

            reasons = [f"meta_router:active={self.active_mode}", f"meta_router:assigned={assigned}"]
            if used_cons_fb:
                reasons.append("meta_router:conservative_clucb_fallback")
            if self.poison_detector.alarm_active:
                reasons.append("poison_cusum:quarantine_price_aware_fixed")

            return RoutingDecision(
                model_index=chosen,
                model_name=self.model_names[chosen],
                propensity=marg_prop,
                predicted_quality={self.model_names[i]: float(q_on[i]) for i in elig},
                predicted_cost={self.model_names[i]: float(c_on[i]) for i in elig},
                predicted_utility={self.model_names[i]: float(u_active[i]) for i in elig},
                pre_assignment_utility={self.model_names[i]: float(u_on[i]) for i in elig},
                uncertainty={self.model_names[i]: float(unc[i]) for i in elig},
                policy_mode=self.active_mode,
                policy_version=self.policy_version,
                reason_codes=reasons,
                abstained_to_fallback=(assigned == "PRICE_AWARE_FIXED" or used_cons_fb),
                decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
                decision_id=event.decision_id,
                assigned_strategy=assigned,
                strategy_propensity=strat_prop,
                strategy_probabilities=strat_probs,
                model_probabilities={self.model_names[i]: float(marginal[i]) for i in elig},
                pair=getattr(self.arbiter, "last_pair", None),
                event=event,
            )

    def observe_bandit(
        self,
        x: np.ndarray,
        chosen_idx: int,
        observed_perf: float,
        observed_in_tokens: float,
        observed_out_tokens: float,
        observed_cost: float,
        propensity: Optional[float],
        registry: ModelRegistry,
        is_poison_suspect: bool = False,
        decision_event: Optional[DecisionEvent] = None,
        feedback_timestamp: Optional[float] = None,
        executed_prediction: Optional[float] = None,
    ) -> None:
        with self._lock:
            if decision_event is not None:
                if decision_event.decision_id in self._processed_feedback_ids:
                    return
                stored = self._decision_store.pop(decision_event.decision_id, None)
                if stored is not None:
                    decision_event = stored
                self._processed_feedback_ids.add(decision_event.decision_id)

            matched = decision_event is not None and decision_event.selected_model_index == chosen_idx
            if decision_event is not None and not matched and executed_prediction is None:
                raise ValueError("Fallback requires the executed model's pre-decision prediction")
            self.step += 1
            eff_a, eff_b, _ = (
                decision_event.objective_weights if decision_event is not None else (self.alpha, self.beta, self.cost_scale)
            )
            if executed_prediction is not None:
                pred_q = executed_prediction
                eval_cost = observed_cost
            elif decision_event is not None and decision_event.pricing_snapshot and decision_event.selected_model_name in decision_event.pricing_snapshot:
                eval_cost = decision_event.compute_cost_at_decision_pricing(observed_in_tokens, observed_out_tokens)
                pred_q = decision_event.predicted_quality_chosen
            else:
                eval_cost = observed_cost
                pred_q = float(self.q_arm_prior[chosen_idx])

            obs_u = float(eff_a * observed_perf - eff_b * (eval_cost / self.cost_scale))

            if self.poison_detector.check_and_update(
                arm_idx=chosen_idx,
                pred_q=pred_q,
                obs_q=observed_perf,
                explicit_suspect=is_poison_suspect,
                step=self.step,
            ):
                return

            if matched and decision_event.policy_name == self.name:
                self.arbiter.observe(
                    assigned_strategy=decision_event.assigned_strategy,
                    strategy_propensity=decision_event.strategy_propensity,
                    realized_utility=obs_u,
                    decision_id=decision_event.decision_id,
                    step=self.step,
                )

            self.arm_n *= self.gamma_arm
            self.arm_q_sum *= self.gamma_arm
            self.arm_out_sum *= self.gamma_arm
            self.arm_n[chosen_idx] += 1.0
            self.arm_q_sum[chosen_idx] += observed_perf
            self.arm_out_sum[chosen_idx] += observed_out_tokens

            # Cumulative decoupled Bayesian Ridge update (retains historical sufficient statistics)
            self.A_inv[chosen_idx] = _sherman_morrison(self.A_inv[chosen_idx], x)
            self.b_vec[chosen_idx] += x * float(observed_perf)
            self.theta_on[chosen_idx] = self.A_inv[chosen_idx] @ self.b_vec[chosen_idx]

            y_out = float(np.log1p(max(observed_out_tokens, 0.0)))
            self.out_A_inv[chosen_idx] = _sherman_morrison(self.out_A_inv[chosen_idx], x)
            self.out_b[chosen_idx] += x * y_out
            self.out_theta[chosen_idx] = self.out_A_inv[chosen_idx] @ self.out_b[chosen_idx]
            self.n_updates += 1
            if self.n_updates % 500 == 0:
                self.save_checkpoint()

    def save_checkpoint(self, tag: Optional[str] = None) -> str:
        with self._lock:
            vid = tag or self._new_version()
            st = {
                "arm_n": self.arm_n.copy(),
                "arm_q_sum": self.arm_q_sum.copy(),
                "arm_out_sum": self.arm_out_sum.copy(),
                "A_inv": self.A_inv.copy(),
                "b_vec": self.b_vec.copy(),
                "theta_on": self.theta_on.copy(),
                "out_A_inv": self.out_A_inv.copy(),
                "out_b": self.out_b.copy(),
                "out_theta": self.out_theta.copy(),
                "cum_conservative_budget": self.cum_conservative_budget,
                "arbiter": self.arbiter.snapshot(),
                "poison": self.poison_detector.snapshot(),
            }
            self._checkpoints[vid] = PolicyCheckpoint(vid, self.step, self.active_mode, st)
            return vid

    def restore_checkpoint(self, version_id: str) -> None:
        with self._lock:
            if version_id not in self._checkpoints:
                raise KeyError(f"Unknown checkpoint version: {version_id}")
            st = self._checkpoints[version_id].state
            self.arm_n = st["arm_n"].copy()
            self.arm_q_sum = st["arm_q_sum"].copy()
            self.arm_out_sum = st["arm_out_sum"].copy()
            self.A_inv = st["A_inv"].copy()
            self.b_vec = st["b_vec"].copy()
            self.theta_on = st["theta_on"].copy()
            self.out_A_inv = st["out_A_inv"].copy()
            self.out_b = st["out_b"].copy()
            self.out_theta = st["out_theta"].copy()
            self.cum_conservative_budget = float(st.get("cum_conservative_budget", 0.0))
            self.arbiter.restore(st["arbiter"])
            self.poison_detector.restore(st["poison"])
            self.policy_version = f"{self.name}:rollback->{version_id}"

    @property
    def checkpoint_ids(self) -> List[str]:
        return list(self._checkpoints.keys())

    def get_diagnostics(self) -> Dict[str, object]:
        with self._lock:
            return {
                "policy": self.name,
                "version": self.policy_version,
                "active_mode": self.active_mode,
                "step": self.step,
                "n_updates": self.n_updates,
                "n_quarantined": self.n_quarantined,
                "poison_alarm_active": self.poison_detector.alarm_active,
                "arbiter": self.arbiter.get_diagnostics(),
                "checkpoints": self.checkpoint_ids,
            }
