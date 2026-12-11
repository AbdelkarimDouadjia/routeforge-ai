"""Strong reproducible routing baselines for fair matched-pool comparisons.

Includes:
  - FixedModelPolicy (Cheapest, MostExpensive, HonestBestFixed on warm_val)
  - UniformRandomPolicy
  - WinnerKNNPolicy (reproduces ulab-uiuc/LLMRouter idxmax winner-label kNN, repo & cheapest tie rules)
  - RewardRegressionKNNPolicy (reproduces PR #209 knnreg baseline)
  - LightGBMRewardCostPolicy (strong decoupled GBDT quality + token/cost baseline)
  - DiscountedTrackerPolicy (fast non-contextual discounted bandit/EWMA tracker)
  - DiscountedLinUCBPolicy (standard un-gated contextual bandit baseline)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from routeforge.evaluation.metrics import compute_utility
from routeforge.policies.base import RoutingDecision, RoutingPolicy
from routeforge.registry.models import ModelRegistry


def _sherman_morrison_update(A_inv: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rank-1 inverse covariance update: (A + x x^T)^{-1} in O(d^2)."""
    Ax = A_inv @ x
    denom = 1.0 + float(x @ Ax)
    if denom <= 1e-12:
        return A_inv
    return A_inv - np.outer(Ax, Ax) / denom


class FixedModelPolicy(RoutingPolicy):
    """Selects a fixed preferred model (falls back to next highest-ranked eligible model)."""

    def __init__(
        self,
        model_names: Sequence[str],
        mode: str = "honest_best_fixed",
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.mode = mode
        self.name = mode
        self.policy_version = f"{mode}:v1"
        self.ranked_indices: List[int] = list(range(self.n_models))
        self.mean_perf = np.full(self.n_models, 0.5)
        self.mean_cost = np.zeros(self.n_models)

    def fit_warm_start(
        self,
        X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        # HonestBestFixed uses warm_val if supplied, else warm_train (NEVER test!)
        p_ref = perf_val if perf_val is not None else perf
        c_ref = costs_val if costs_val is not None else costs
        self.mean_perf = p_ref.mean(axis=0)
        self.mean_cost = c_ref.mean(axis=0)
        if self.mode == "cheapest":
            prices = np.array([
                (registry.get(m).pricing.input_per_1m + registry.get(m).pricing.output_per_1m)
                if registry.get(m).pricing is not None else 1e9
                for m in self.model_names
            ])
            self.ranked_indices = np.argsort(prices).tolist()
        elif self.mode == "most_expensive":
            prices = np.array([
                (registry.get(m).pricing.input_per_1m + registry.get(m).pricing.output_per_1m)
                if registry.get(m).pricing is not None else -1.0
                for m in self.model_names
            ])
            self.ranked_indices = np.argsort(-prices).tolist()
        else:
            util = compute_utility(p_ref, c_ref, self.alpha, self.beta, self.cost_scale).mean(axis=0)
            self.ranked_indices = np.argsort(-util).tolist()

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        elig_set = set(eligible_indices)
        if alpha is not None or beta is not None:
            if self.mode in ("cheapest", "most_expensive"):
                chosen = next(i for i in self.ranked_indices if i in elig_set)
            else:
                chosen = max(
                    eligible_indices,
                    key=lambda i: eff_a * self.mean_perf[i] - eff_b * self.mean_cost[i] / self.cost_scale,
                )
        else:
            chosen = next(i for i in self.ranked_indices if i in elig_set)
        q_map = {self.model_names[i]: float(self.mean_perf[i]) for i in eligible_indices}
        c_map = {self.model_names[i]: float(self.mean_cost[i]) for i in eligible_indices}
        u_map = {
            self.model_names[i]: float(eff_a * self.mean_perf[i] - eff_b * self.mean_cost[i] / self.cost_scale)
            for i in eligible_indices
        }
        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, self.mode.upper(), 1.0,
            chosen, 1.0, 1.0, registry, eligible_indices, eff_a, eff_b,
            q_map[self.model_names[chosen]], c_map[self.model_names[chosen]], u_map[self.model_names[chosen]],
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=1.0,
            predicted_quality=q_map,
            predicted_cost=c_map,
            predicted_utility=u_map,
            uncertainty={self.model_names[i]: 0.0 for i in eligible_indices},
            policy_mode=self.mode.upper(),
            policy_version=self.policy_version,
            reason_codes=[f"fixed_policy:{self.mode}"],
            decision_id=ev.decision_id,
            assigned_strategy=self.mode.upper(),
            strategy_propensity=1.0,
            event=ev,
        )


class UniformRandomPolicy(RoutingPolicy):
    name = "uniform_random"

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        return None

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        chosen = int(self.rng.choice(eligible_indices))
        p = 1.0 / len(eligible_indices)
        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "RANDOM", 1.0,
            chosen, p, p, registry, eligible_indices, eff_a, eff_b, 0.5, 0.0, 0.0,
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=p,
            predicted_quality={self.model_names[i]: 0.5 for i in eligible_indices},
            predicted_cost={self.model_names[i]: 0.0 for i in eligible_indices},
            predicted_utility={self.model_names[i]: 0.0 for i in eligible_indices},
            uncertainty={self.model_names[i]: 1.0 for i in eligible_indices},
            policy_mode="RANDOM",
            policy_version=self.policy_version,
            reason_codes=["uniform_random_eligible"],
            decision_id=ev.decision_id,
            assigned_strategy="RANDOM",
            strategy_propensity=1.0,
            event=ev,
        )


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


class WinnerKNNPolicy(RoutingPolicy):
    """Exact reproduction of ulab-uiuc/LLMRouter winner-label idxmax kNN router.

    Demonstrates Issue #210: when 93.5% of queries tie, tie_rule='repo' (source row order)
    biases labels heavily toward early models, whereas tie_rule='cheapest' picks cheapest winner.
    """

    def __init__(
        self,
        model_names: Sequence[str],
        n_neighbors: int = 15,
        tie_rule: str = "cheapest",  # "repo" or "cheapest"
        incremental: bool = False,
        max_memory: int = 6000,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.n_neighbors = n_neighbors
        self.tie_rule = tie_rule
        self.incremental = incremental
        self.max_memory = max_memory
        self.name = f"winner_knn_{tie_rule}{'_inc' if incremental else '_static'}"
        self.policy_version = f"{self.name}:v1"
        self._X_norm: Optional[np.ndarray] = None
        self._y_mem: Optional[np.ndarray] = None
        self._raw_order_idx: List[int] = list(range(self.n_models))
        self._mean_cost = np.zeros(self.n_models)
        self._pending_X: List[np.ndarray] = []
        self._pending_y: List[int] = []
        self._refit_every = 100

    def _winner_label(self, perf_row: np.ndarray, cost_row: np.ndarray) -> int:
        util = compute_utility(perf_row, cost_row, self.alpha, self.beta, self.cost_scale)
        max_u = util.max()
        tied = np.where(np.isclose(util, max_u, atol=1e-12))[0]
        if len(tied) == 1:
            return int(tied[0])
        if self.tie_rule == "repo":
            rank_map = {idx: pos for pos, idx in enumerate(self._raw_order_idx)}
            return int(min(tied, key=lambda idx: rank_map.get(idx, idx)))
        return int(min(tied, key=lambda idx: (cost_row[idx], idx)))

    def _flush(self) -> None:
        if self._pending_X:
            X_new = _l2_normalize_rows(np.vstack(self._pending_X))
            y_new = np.array(self._pending_y, dtype=int)
            self._X_norm = np.vstack([self._X_norm, X_new])[-self.max_memory:]
            self._y_mem = np.concatenate([self._y_mem, y_new])[-self.max_memory:]
            self._pending_X.clear()
            self._pending_y.clear()

    def fit_warm_start(
        self, X, perf, in_tokens, out_tokens, costs, registry,
        X_val=None, perf_val=None, costs_val=None, raw_model_order=None,
    ) -> None:
        if raw_model_order is not None:
            m2i = {m: i for i, m in enumerate(self.model_names)}
            self._raw_order_idx = [m2i[m] for m in raw_model_order if m in m2i]
        self._mean_cost = costs.mean(axis=0)
        y = np.array([self._winner_label(perf[i], costs[i]) for i in range(len(X))], dtype=int)
        self._X_norm = _l2_normalize_rows(X.astype(np.float64))
        self._y_mem = y
        self._pending_X.clear()
        self._pending_y.clear()

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        if len(self._pending_X) >= self._refit_every:
            self._flush()
        xn = x / max(float(np.linalg.norm(x)), 1e-12)
        sims = self._X_norm @ xn
        k = min(self.n_neighbors, len(sims))
        top_idx = np.argpartition(sims, -k)[-k:]
        dists = np.maximum(1.0 - sims[top_idx], 1e-6)
        w = 1.0 / dists
        probs = np.zeros(self.n_models, dtype=np.float64)
        np.add.at(probs, self._y_mem[top_idx], w)
        probs /= max(float(probs.sum()), 1e-12)
        chosen = max(eligible_indices, key=lambda i: (probs[i], -self._mean_cost[i]))
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=1.0,
            predicted_quality={self.model_names[i]: float(probs[i]) for i in eligible_indices},
            predicted_cost={self.model_names[i]: float(self._mean_cost[i]) for i in eligible_indices},
            predicted_utility={self.model_names[i]: float(probs[i]) for i in eligible_indices},
            uncertainty={self.model_names[i]: float(1.0 - probs[i]) for i in eligible_indices},
            policy_mode="WINNER_KNN",
            policy_version=self.policy_version,
            reason_codes=[f"winner_knn:{self.tie_rule}"],
        )

    def observe_full_info(self, x, perf_vec, in_tokens_vec, out_tokens_vec, cost_vec, registry) -> None:
        if not self.incremental:
            return
        self._pending_X.append(x.copy())
        self._pending_y.append(self._winner_label(perf_vec, cost_vec))

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        if not self.incremental:
            return
        if observed_perf >= 0.5:
            self._pending_X.append(x.copy())
            self._pending_y.append(int(chosen_idx))


class RewardRegressionKNNPolicy(RoutingPolicy):
    """Per-model reward regression kNN (reproduces and extends PR #209 knnreg)."""

    def __init__(
        self,
        model_names: Sequence[str],
        n_neighbors: int = 15,
        incremental: bool = False,
        max_memory: int = 6000,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.n_neighbors = n_neighbors
        self.incremental = incremental
        self.max_memory = max_memory
        self.name = f"reward_knn{'_inc' if incremental else '_static'}"
        self.policy_version = f"{self.name}:v1"
        self._X_norm: Optional[np.ndarray] = None
        self._U_mem: Optional[np.ndarray] = None
        self._mean_u = np.zeros(self.n_models)
        self._mean_cost = np.zeros(self.n_models)
        self._pending_X: List[np.ndarray] = []
        self._pending_U: List[np.ndarray] = []
        self._refit_every = 100

    def _flush(self) -> None:
        if self._pending_X:
            self._X_norm = np.vstack([self._X_norm, _l2_normalize_rows(np.vstack(self._pending_X))])[-self.max_memory:]
            self._U_mem = np.vstack([self._U_mem, np.vstack(self._pending_U)])[-self.max_memory:]
            self._pending_X.clear()
            self._pending_U.clear()

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        U = compute_utility(perf, costs, self.alpha, self.beta, self.cost_scale)
        self._X_norm = _l2_normalize_rows(X.astype(np.float64))
        self._U_mem = U.copy()
        self._mean_u = U.mean(axis=0)
        self._mean_cost = costs.mean(axis=0)
        self._pending_X.clear()
        self._pending_U.clear()

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        if len(self._pending_X) >= self._refit_every:
            self._flush()
        xn = x / max(float(np.linalg.norm(x)), 1e-12)
        sims = self._X_norm @ xn
        k = min(self.n_neighbors, len(sims))
        top_idx = np.argpartition(sims, -k)[-k:]
        dists = np.maximum(1.0 - sims[top_idx], 1e-6)
        w = 1.0 / dists
        U_nbr = self._U_mem[top_idx]
        valid = np.isfinite(U_nbr)
        w_mat = np.where(valid, w[:, None], 0.0)
        w_sum = w_mat.sum(axis=0)
        num = np.where(valid, U_nbr, 0.0) * w_mat
        pred_u = np.where(w_sum > 0, num.sum(axis=0) / np.maximum(w_sum, 1e-12), self._mean_u)
        chosen = max(eligible_indices, key=lambda i: (pred_u[i], -self._mean_cost[i]))
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=1.0,
            predicted_quality={self.model_names[i]: float(pred_u[i]) for i in eligible_indices},
            predicted_cost={self.model_names[i]: float(self._mean_cost[i]) for i in eligible_indices},
            predicted_utility={self.model_names[i]: float(pred_u[i]) for i in eligible_indices},
            uncertainty={self.model_names[i]: float(dists.mean()) for i in eligible_indices},
            policy_mode="REWARD_KNN",
            policy_version=self.policy_version,
            reason_codes=["reward_regression_knn"],
        )

    def observe_full_info(self, x, perf_vec, in_tokens_vec, out_tokens_vec, cost_vec, registry) -> None:
        if not self.incremental:
            return
        u = compute_utility(perf_vec, cost_vec, self.alpha, self.beta, self.cost_scale)
        self._pending_X.append(x.copy())
        self._pending_U.append(u)

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        if not self.incremental:
            return
        u_row = np.full(self.n_models, np.nan, dtype=np.float64)
        u_row[chosen_idx] = float(self.alpha * observed_perf - self.beta * (observed_cost / self.cost_scale))
        self._pending_X.append(x.copy())
        self._pending_U.append(u_row)


class LightGBMRewardCostPolicy(RoutingPolicy):
    """Strong offline decoupled GBDT baseline predicting per-model quality & output tokens."""

    name = "lgbm_decoupled_static"

    def __init__(
        self,
        model_names: Sequence[str],
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self._q_models: List[object] = []
        self._out_models: List[Ridge] = []
        self._out_smear = np.ones(self.n_models)
        self._in_model: Optional[Ridge] = None
        self.policy_version = f"{self.name}:v1"

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        import lightgbm as lgb

        self._q_models = []
        self._out_models = []
        self._in_model = Ridge(alpha=10.0)
        self._in_model.fit(X, np.log1p(in_tokens.mean(axis=1)))

        for k in range(self.n_models):
            reg = lgb.LGBMRegressor(
                n_estimators=60,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.06,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=25,
                random_state=self.seed + k,
                verbose=-1,
                n_jobs=1,
            )
            reg.fit(X, perf[:, k])
            self._q_models.append(reg)

            y_log = np.log1p(out_tokens[:, k])
            out_r = Ridge(alpha=10.0).fit(X, y_log)
            resid = y_log - out_r.predict(X)
            self._out_smear[k] = float(np.clip(np.mean(np.exp(resid)), 1.0, 2.5))
            self._out_models.append(out_r)

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        x2 = x.reshape(1, -1)
        est_in = float(est_input_tokens) if est_input_tokens is not None else float(np.expm1(np.clip(self._in_model.predict(x2)[0], 0.0, 12.0)))
        q_map, c_map, u_map = {}, {}, {}
        best_i, best_u = eligible_indices[0], -1e18
        for i in eligible_indices:
            m = self.model_names[i]
            q = float(np.clip(self._q_models[i].predict(x2)[0], 0.0, 1.0))
            est_out = float(np.expm1(np.clip(self._out_models[i].predict(x2)[0], 0.0, 10.0))) * self._out_smear[i]
            c = registry.compute_cost(m, est_in, est_out)
            u = eff_a * q - eff_b * (c / self.cost_scale)
            q_map[m] = q
            c_map[m] = c
            u_map[m] = u
            if u > best_u:
                best_u = u
                best_i = i
        return RoutingDecision(
            model_index=best_i,
            model_name=self.model_names[best_i],
            propensity=1.0,
            predicted_quality=q_map,
            predicted_cost=c_map,
            predicted_utility=u_map,
            uncertainty={self.model_names[i]: 0.0 for i in eligible_indices},
            policy_mode="LGBM_STATIC",
            policy_version=self.policy_version,
            reason_codes=["lgbm_decoupled_static"],
        )

    def predict_batch(self, X: np.ndarray, queries: Sequence[str], registry: ModelRegistry) -> tuple:
        """Vectorized batch prediction of (Q_hat, C_hat) matrices in <50ms."""
        N = len(X)
        Q_hat = np.zeros((N, self.n_models), dtype=np.float64)
        C_hat = np.zeros((N, self.n_models), dtype=np.float64)
        est_in = np.array([max(1.0, len(q) / 3.6) for q in queries], dtype=np.float64)
        for k, m in enumerate(self.model_names):
            Q_hat[:, k] = np.clip(self._q_models[k].predict(X), 0.0, 1.0)
            est_out = np.expm1(np.clip(self._out_models[k].predict(X), 0.0, 10.0)) * self._out_smear[k]
            sp = registry.get(m)
            C_hat[:, k] = (est_in * sp.pricing.input_per_1m + est_out * sp.pricing.output_per_1m) / 1e6
        return Q_hat, C_hat


class DiscountedTrackerPolicy(RoutingPolicy):
    """Non-contextual discounted bandit tracker (Discounted UCB + decoupled live cost)."""

    name = "discounted_tracker"

    def __init__(
        self,
        model_names: Sequence[str],
        gamma: float = 0.994,
        ucb_c: float = 0.10,
        prior_strength: float = 6.0,
        epsilon: float = 0.02,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.gamma = gamma
        self.ucb_c = ucb_c
        self.prior_strength = prior_strength
        self.epsilon = epsilon
        self.policy_version = f"{self.name}:v1"
        self.q_prior = np.full(self.n_models, 0.5)
        self.in_prior = np.full(self.n_models, 300.0)
        self.out_prior = np.full(self.n_models, 150.0)
        self.n_eff = np.zeros(self.n_models)
        self.q_sum = np.zeros(self.n_models)
        self.in_sum = np.zeros(self.n_models)
        self.out_sum = np.zeros(self.n_models)
        self.t = 0

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        self.q_prior = perf.mean(axis=0).astype(np.float64)
        self.in_prior = in_tokens.mean(axis=0).astype(np.float64)
        self.out_prior = out_tokens.mean(axis=0).astype(np.float64)
        self.n_eff = np.zeros(self.n_models)
        self.q_sum = np.zeros(self.n_models)
        self.in_sum = np.zeros(self.n_models)
        self.out_sum = np.zeros(self.n_models)
        self.t = 0

    def _arm_estimates(self, registry: ModelRegistry, est_input_tokens: Optional[float]):
        denom = self.prior_strength + self.n_eff
        q_hat = (self.prior_strength * self.q_prior + self.q_sum) / denom
        in_hat = (
            np.full(self.n_models, float(est_input_tokens))
            if est_input_tokens is not None
            else (self.prior_strength * self.in_prior + self.in_sum) / denom
        )
        out_hat = (self.prior_strength * self.out_prior + self.out_sum) / denom
        c_hat = np.array([
            registry.compute_cost(self.model_names[i], in_hat[i], out_hat[i])
            if registry.get(self.model_names[i]).has_valid_pricing else 1e9
            for i in range(self.n_models)
        ])
        unc = np.sqrt(1.0 / np.maximum(denom, 1.0))
        return q_hat, c_hat, unc

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        q_hat, c_hat, unc = self._arm_estimates(registry, est_input_tokens)
        u_hat = eff_a * q_hat - eff_b * (c_hat / self.cost_scale)
        scores = u_hat + (self.ucb_c * unc if allow_explore else 0.0)

        greedy = max(eligible_indices, key=lambda i: scores[i])
        k_elig = len(eligible_indices)
        if allow_explore and self.epsilon > 0.0 and k_elig > 1:
            if self.rng.random() < self.epsilon:
                chosen = int(self.rng.choice(eligible_indices))
            else:
                chosen = greedy
            prop = (1.0 - self.epsilon) + self.epsilon / k_elig if chosen == greedy else self.epsilon / k_elig
        else:
            chosen = greedy
            prop = 1.0

        ev = self._build_decision_event(
            decision_id, tenant_id, decision_timestamp, "NONCONTEXTUAL_TRACKER", 1.0,
            chosen, prop, prop, registry, eligible_indices, eff_a, eff_b,
            float(q_hat[chosen]), float(c_hat[chosen]), float(u_hat[chosen]),
        )
        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=float(prop),
            predicted_quality={self.model_names[i]: float(q_hat[i]) for i in eligible_indices},
            predicted_cost={self.model_names[i]: float(c_hat[i]) for i in eligible_indices},
            predicted_utility={self.model_names[i]: float(u_hat[i]) for i in eligible_indices},
            uncertainty={self.model_names[i]: float(unc[i]) for i in eligible_indices},
            policy_mode="NONCONTEXTUAL_TRACKER",
            policy_version=self.policy_version,
            reason_codes=["discounted_noncontextual_tracker"],
            decision_id=ev.decision_id,
            model_probabilities={
                self.model_names[i]: ((1-self.epsilon if i == greedy else 0) + self.epsilon/k_elig)
                if allow_explore and k_elig > 1 else float(i == greedy)
                for i in eligible_indices
            },
            assigned_strategy="NONCONTEXTUAL_TRACKER",
            strategy_propensity=1.0,
            event=ev,
        )

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        self.t += 1
        self.n_eff *= self.gamma
        self.q_sum *= self.gamma
        self.in_sum *= self.gamma
        self.out_sum *= self.gamma
        self.n_eff[chosen_idx] += 1.0
        self.q_sum[chosen_idx] += observed_perf
        self.in_sum[chosen_idx] += observed_in_tokens
        self.out_sum[chosen_idx] += observed_out_tokens

    def observe_full_info(self, x, perf_vec, in_tokens_vec, out_tokens_vec, cost_vec, registry) -> None:
        self.t += 1
        self.n_eff = self.gamma * self.n_eff + 1.0
        self.q_sum = self.gamma * self.q_sum + perf_vec
        self.in_sum = self.gamma * self.in_sum + in_tokens_vec
        self.out_sum = self.gamma * self.out_sum + out_tokens_vec


class DiscountedLinUCBPolicy(RoutingPolicy):
    """Standard un-gated Discounted LinUCB contextual bandit baseline (vectorized BLAS)."""

    name = "discounted_linucb"

    def __init__(
        self,
        model_names: Sequence[str],
        ridge_lambda: float = 15.0,
        gamma: float = 0.996,
        ucb_alpha: float = 0.15,
        warm_prior_weight: float = 0.05,
        epsilon: float = 0.02,
        coupled_reward: bool = False,
        alpha: float = 0.8,
        beta: float = 0.2,
        cost_scale: float = 1e-4,
        seed: int = 42,
    ) -> None:
        super().__init__(model_names, alpha, beta, cost_scale, seed)
        self.ridge_lambda = ridge_lambda
        self.gamma = gamma
        self.ucb_alpha = ucb_alpha
        self.warm_prior_weight = warm_prior_weight
        self.epsilon = epsilon
        self.coupled_reward = coupled_reward
        if coupled_reward:
            self.name = "discounted_linucb_coupled"
        self.policy_version = f"{self.name}:v1"
        self.d = 0
        self.A_inv: Optional[np.ndarray] = None  # (K, d, d)
        self.b_vec: Optional[np.ndarray] = None  # (K, d)
        self.theta: Optional[np.ndarray] = None  # (K, d)
        self.in_theta: Optional[np.ndarray] = None
        self.out_theta: Optional[np.ndarray] = None
        self.out_smear = np.ones(self.n_models)

    def fit_warm_start(self, X, perf, in_tokens, out_tokens, costs, registry, **kwargs) -> None:
        n, d = X.shape
        self.d = d
        I = np.eye(d, dtype=np.float64)
        self.in_theta = Ridge(alpha=10.0, fit_intercept=False).fit(X, np.log1p(in_tokens.mean(axis=1))).coef_.copy()

        w = self.warm_prior_weight
        A0 = self.ridge_lambda * I + (X.T @ X) * w
        A0_inv = np.linalg.inv(A0)

        self.A_inv = np.broadcast_to(A0_inv, (self.n_models, d, d)).copy()
        self.b_vec = np.zeros((self.n_models, d), dtype=np.float64)
        self.theta = np.zeros((self.n_models, d), dtype=np.float64)
        self.out_theta = np.zeros((self.n_models, d), dtype=np.float64)
        U_warm = compute_utility(perf, costs, self.alpha, self.beta, self.cost_scale)

        for k in range(self.n_models):
            target = U_warm[:, k] if self.coupled_reward else perf[:, k]
            self.b_vec[k] = (X.T @ target) * w
            self.theta[k] = A0_inv @ self.b_vec[k]
            y_log = np.log1p(out_tokens[:, k])
            out_r = Ridge(alpha=10.0, fit_intercept=False).fit(X, y_log)
            self.out_theta[k] = out_r.coef_.copy()
            resid = y_log - X @ self.out_theta[k]
            self.out_smear[k] = float(np.clip(np.mean(np.exp(resid)), 1.0, 2.5))

    def select(
        self, x, eligible_indices, registry, allow_explore=True, est_input_tokens=None,
        alpha=None, beta=None, decision_id=None, tenant_id="default", decision_timestamp=None,
    ) -> RoutingDecision:
        eff_a = self.alpha if alpha is None else float(alpha)
        eff_b = self.beta if beta is None else float(beta)
        est_in = float(est_input_tokens) if est_input_tokens is not None else float(np.expm1(np.clip(float(x @ self.in_theta), 0.0, 12.0)))
        elig = np.asarray(eligible_indices, dtype=int)
        all_elig = len(elig) == self.n_models
        A_sub = self.A_inv if all_elig else self.A_inv[elig]
        th_sub = self.theta if all_elig else self.theta[elig]
        out_th_sub = self.out_theta if all_elig else self.out_theta[elig]
        smear_sub = self.out_smear if all_elig else self.out_smear[elig]
        Ax = A_sub @ x
        s_vec = np.sqrt(np.maximum(Ax @ x, 1e-12))
        raw_pred = th_sub @ x
        out_pred = np.expm1(np.clip(out_th_sub @ x, 0.0, 10.0)) * smear_sub

        q_map, c_map, u_map, unc_map = {}, {}, {}, {}
        scores = {}
        for idx_pos, i in enumerate(eligible_indices):
            m = self.model_names[i]
            s = float(s_vec[idx_pos])
            c = registry.compute_cost(m, est_in, float(out_pred[idx_pos]))
            if self.coupled_reward:
                u = float(raw_pred[idx_pos])
                q = float(np.clip(u, 0.0, 1.0))
            else:
                q = float(np.clip(raw_pred[idx_pos], 0.0, 1.0))
                u = eff_a * q - eff_b * (c / self.cost_scale)
            q_map[m] = q
            c_map[m] = c
            u_map[m] = u
            unc_map[m] = s
            scores[i] = u + (self.ucb_alpha * s if allow_explore else 0.0)

        greedy = max(eligible_indices, key=lambda i: scores[i])
        k_elig = len(eligible_indices)
        if allow_explore and self.epsilon > 0.0 and k_elig > 1:
            if self.rng.random() < self.epsilon:
                chosen = int(self.rng.choice(eligible_indices))
            else:
                chosen = greedy
            prop = (1.0 - self.epsilon) + self.epsilon / k_elig if chosen == greedy else self.epsilon / k_elig
        else:
            chosen = greedy
            prop = 1.0

        return RoutingDecision(
            model_index=chosen,
            model_name=self.model_names[chosen],
            propensity=float(prop),
            predicted_quality=q_map,
            predicted_cost=c_map,
            predicted_utility=u_map,
            uncertainty=unc_map,
            policy_mode="LINUCB_UNGATED",
            policy_version=self.policy_version,
            reason_codes=["discounted_linucb_ungated"],
        )

    def _update_arm(self, k: int, x: np.ndarray, target: float) -> None:
        A_inv_scaled = self.A_inv[k] / self.gamma
        diag_max = float(np.max(np.diag(A_inv_scaled)))
        max_cap = 2.0 / self.ridge_lambda
        if diag_max > max_cap:
            A_inv_scaled = A_inv_scaled * (max_cap / diag_max)
        self.A_inv[k] = _sherman_morrison_update(A_inv_scaled, x)
        self.b_vec[k] = self.gamma * self.b_vec[k] + x * target
        self.theta[k] = self.A_inv[k] @ self.b_vec[k]

    def observe_bandit(
        self, x, chosen_idx, observed_perf, observed_in_tokens, observed_out_tokens,
        observed_cost, propensity, registry, is_poison_suspect=False,
        decision_event=None, feedback_timestamp=None,
    ) -> None:
        target = (
            float(self.alpha * observed_perf - self.beta * (observed_cost / self.cost_scale))
            if self.coupled_reward
            else float(observed_perf)
        )
        self._update_arm(chosen_idx, x, target)

    def observe_full_info(self, x, perf_vec, in_tokens_vec, out_tokens_vec, cost_vec, registry) -> None:
        u_vec = compute_utility(perf_vec, cost_vec, self.alpha, self.beta, self.cost_scale)
        targets = u_vec if self.coupled_reward else perf_vec
        A_scaled = self.A_inv / self.gamma
        dmax = np.max(np.diagonal(A_scaled, axis1=1, axis2=2), axis=1)
        cap = 2.0 / self.ridge_lambda
        scale = np.where(dmax > cap, cap / np.maximum(dmax, 1e-12), 1.0)
        A_scaled = A_scaled * scale[:, None, None]
        Ax = A_scaled @ x
        denom = 1.0 + (Ax @ x)
        self.A_inv = A_scaled - (Ax[:, :, None] * Ax[:, None, :]) / np.maximum(denom[:, None, None], 1e-12)
        self.b_vec = self.gamma * self.b_vec + targets[:, None] * x[None, :]
        self.theta = (self.A_inv @ self.b_vec[:, :, None])[:, :, 0]
