"""Anytime-valid sequential statistical safety, time-paired randomized policy arbitration,
and sequential Bernoulli-LLR CUSUM binary/continuous poison detection.

Mathematical guarantees:
1. `EmpiricalBernsteinCS`:
   Waudby-Smith & Ramdas (2024, JRSS-B) / Howard et al. (2021, AoS) predictable
   plug-in Empirical-Bernstein / Kelly-betting anytime-valid confidence sequence for
   bounded martingale difference sequences Z_t in [-B, B]:
     P(exists t >= 1: |mu_hat_t - mu_t| > w_t) <= delta
   Valid simultaneously at ALL stopping times under continuous every-step peeking.

2. `TimePairedStrategyArbiter`:
   Eliminates BOTH the 1/p IPS variance explosion AND non-stationary block-drift
   confounding via **Time-Paired Randomized Blocks**:
     - Evaluation probe blocks pair adjacent traffic into randomized 2-step blocks
       `[baseline, challenger]` or `[challenger, baseline]` (50/50 coin flip), tagged
       with an immutable `(pair_id, pair_role)` in `DecisionEvent`.
     - When BOTH members of a pair receive feedback (in ANY order, after ANY delay!),
       the pair closes and emits a single bounded paired difference
         D_m = u_challenger - u_baseline  clipped to [-2*utility_bound, +2*utility_bound] (default [-1.1, +1.1]).
     - Runs a single anytime-valid `EmpiricalBernsteinCS` directly on {D_m}, guaranteeing
       exact time-uniform Type I error <= delta with zero window confounding and zero
       selection bias even when policies select identical models.

3. `BernoulliCUSUMPoisonDetector`:
   Exact sequential log-likelihood ratio (LLR) Page-CUSUM detector for binary {0, 1}
   label-flip poisoning:
     llr_t = (1 - 2*y_t) * log(p_t / (1 - p_t))
   combined with range checks and hysteresis recovery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


class EmpiricalBernsteinCS:
    """Anytime-valid predictable Empirical-Bernstein confidence sequence
    (Waudby-Smith & Ramdas, JRSS-B 2024, Theorem 2) for bounded observations
    Z_t in [-bound, +bound].

    Maps Z_t linearly to X_t = (Z_t + bound) / (2 * bound) in [0, 1], runs the
    exact non-asymptotic predictable plug-in Empirical-Bernstein supermartingale
    on [0, 1], and maps [LCB_X, UCB_X] back to [-bound, +bound]:
      P(exists t >= 1: |mu_hat_t - mu_t| > w_t) <= delta
    """

    def __init__(
        self,
        delta: float = 0.05,
        bound: float = 1.0,
        v0: float = 0.05,
    ) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError("delta must be in (0, 1)")
        self.delta = float(delta)
        self.bound = float(max(bound, 1e-6))
        self.v0 = float(max(v0, 1e-6))
        self.reset()

    def reset(self) -> None:
        self.n: int = 0
        self.sum_z: float = 0.0
        self.sum_x: float = 0.0
        self.v_sum_x: float = 0.0
        self._lam_sum: float = 0.0
        self._lam_x_sum: float = 0.0
        self._psi_sum: float = 0.0

    def update(self, z: float) -> None:
        zc = float(np.clip(z, -self.bound, self.bound))
        x = (zc + self.bound) / (2.0 * self.bound)  # strictly in [0, 1]
        # Predictable mean and variance in [0, 1] (strictly F_{t-1}-measurable!)
        prev_mu_x = (self.sum_x + 0.5) / (self.n + 1.0)
        sig2_x = (self.v_sum_x + 0.0625) / (self.n + 1.0)
        # Predictable plug-in betting weight lam_t in (0, 0.5] (Waudby-Smith & Ramdas Eq. 14)
        t_idx = self.n + 1.0
        log_term = math.log(2.0 / self.delta)
        lam = math.sqrt((2.0 * log_term) / (max(sig2_x, 1e-4) * t_idx * math.log(t_idx + 1.0)))
        lam = min(lam, 0.5)

        # Exact sub-exponential cumulant on [0, 1]: psi_E(lam) = -log(1 - lam) - lam
        # With exact factor 4 * (x - prev_mu_x)^2? No: Theorem 2 uses (x - prev_mu_x)^2 with psi_E(lam)
        # for |x - prev_mu_x| <= 1, where E[exp(lam*(X - mu) - psi_E(lam)*(X - prev_mu)^2)] <= 1!
        psi_e = -math.log(max(1.0 - lam, 1e-9)) - lam
        sq_err_x = (x - prev_mu_x) ** 2

        self._lam_sum += lam
        self._lam_x_sum += lam * x
        self._psi_sum += psi_e * sq_err_x
        self.v_sum_x += sq_err_x
        self.sum_x += x
        self.sum_z += zc
        self.n += 1

    @property
    def mean(self) -> float:
        if self._lam_sum > 1e-12:
            mu_x = self._lam_x_sum / self._lam_sum
            return float(mu_x * (2.0 * self.bound) - self.bound)
        return (self.sum_z / self.n) if self.n > 0 else 0.0

    @property
    def raw_mean(self) -> float:
        return (self.sum_z / self.n) if self.n > 0 else 0.0

    def half_width(self, delta: Optional[float] = None) -> float:
        if self.n <= 0 or self._lam_sum <= 1e-12:
            return float("inf")
        d = self.delta if delta is None else float(delta)
        w_x = (math.log(2.0 / max(d, 1e-12)) + self._psi_sum) / self._lam_sum
        return float(w_x * (2.0 * self.bound))

    def lcb(self, delta: Optional[float] = None) -> float:
        return self.mean - self.half_width(delta)

    def ucb(self, delta: Optional[float] = None) -> float:
        return self.mean + self.half_width(delta)

    def snapshot(self) -> Dict[str, float]:
        return {
            "n": float(self.n),
            "sum_z": float(self.sum_z),
            "sum_x": float(self.sum_x),
            "v_sum_x": float(self.v_sum_x),
            "lam_sum": float(self._lam_sum),
            "lam_x_sum": float(self._lam_x_sum),
            "psi_sum": float(self._psi_sum),
        }

    def restore(self, snap: Dict[str, float]) -> None:
        self.n = int(snap["n"])
        self.sum_z = float(snap["sum_z"])
        self.sum_x = float(snap["sum_x"])
        self.v_sum_x = float(snap["v_sum_x"])
        self._lam_sum = float(snap["lam_sum"])
        self._lam_x_sum = float(snap["lam_x_sum"])
        self._psi_sum = float(snap["psi_sum"])


class BernoulliCUSUMPoisonDetector:
    """Sequential Bernoulli-LLR CUSUM detector for binary & continuous feedback poisoning."""

    def __init__(
        self,
        n_models: int,
        drift: float = 0.25,
        global_threshold: float = 10.0,
        arm_threshold: float = 7.5,
        recovery_threshold: float = 3.0,
        p_clip: float = 0.12,
        enable: bool = True,
    ) -> None:
        self.n_models = int(n_models)
        self.drift = float(drift)
        self.global_threshold = float(global_threshold)
        self.arm_threshold = float(arm_threshold)
        self.recovery_threshold = float(recovery_threshold)
        self.p_clip = float(p_clip)
        self.enable = bool(enable)
        self.reset()

    def reset(self) -> None:
        self.global_cusum: float = 0.0
        self.arm_cusum = np.zeros(self.n_models, dtype=np.float64)
        self.alarm_active: bool = False
        self.arm_alarm = np.zeros(self.n_models, dtype=bool)
        self.n_quarantined: int = 0
        self.n_evaluated: int = 0
        self.alarm_events: List[Dict[str, object]] = []

    def check_and_update(
        self,
        arm_idx: int,
        pred_q: float,
        obs_q: float,
        explicit_suspect: bool = False,
        step: int = 0,
    ) -> bool:
        if not self.enable:
            return False
        self.n_evaluated += 1

        if explicit_suspect or obs_q < -0.05 or obs_q > 1.05:
            self.n_quarantined += 1
            self.global_cusum = min(self.global_threshold * 1.5, self.global_cusum + 4.0)
            self.alarm_active = self.global_cusum >= self.global_threshold
            return True

        p = float(np.clip(pred_q, self.p_clip, 1.0 - self.p_clip))
        y = float(np.clip(obs_q, 0.0, 1.0))
        logit_p = math.log(p / (1.0 - p))
        llr = (1.0 - 2.0 * y) * logit_p if abs(p - 0.5) >= 0.06 else 0.0

        cap_global = self.global_threshold + 6.0
        cap_arm = self.arm_threshold + 5.0
        self.global_cusum = float(np.clip(self.global_cusum + llr - self.drift, 0.0, cap_global))
        self.arm_cusum[arm_idx] = float(np.clip(self.arm_cusum[arm_idx] + llr - self.drift, 0.0, cap_arm))

        was_active = self.alarm_active
        if self.global_cusum >= self.global_threshold:
            self.alarm_active = True
        elif self.alarm_active and self.global_cusum <= self.recovery_threshold:
            self.alarm_active = False

        if self.arm_cusum[arm_idx] >= self.arm_threshold:
            self.arm_alarm[arm_idx] = True
        elif self.arm_alarm[arm_idx] and self.arm_cusum[arm_idx] <= self.recovery_threshold * 0.7:
            self.arm_alarm[arm_idx] = False

        if self.alarm_active and not was_active:
            self.alarm_events.append(
                {
                    "step": int(step),
                    "type": "global_cusum_alarm",
                    "global_cusum": round(self.global_cusum, 3),
                    "arm_idx": int(arm_idx),
                }
            )

        is_quarantined = bool((self.alarm_active or self.arm_alarm[arm_idx]) and llr > 0.0)
        if is_quarantined:
            self.n_quarantined += 1
        return is_quarantined

    def snapshot(self) -> Dict[str, object]:
        return {
            "global_cusum": self.global_cusum,
            "arm_cusum": self.arm_cusum.copy(),
            "alarm_active": self.alarm_active,
            "arm_alarm": self.arm_alarm.copy(),
            "n_quarantined": self.n_quarantined,
            "n_evaluated": self.n_evaluated,
        }

    def restore(self, snap: Dict[str, object]) -> None:
        self.global_cusum = float(snap["global_cusum"])
        self.arm_cusum = np.asarray(snap["arm_cusum"], dtype=np.float64).copy()
        self.alarm_active = bool(snap["alarm_active"])
        self.arm_alarm = np.asarray(snap["arm_alarm"], dtype=bool).copy()
        self.n_quarantined = int(snap["n_quarantined"])
        self.n_evaluated = int(snap["n_evaluated"])


@dataclass
class StrategyArbiterConfig:
    delta: float = 0.05
    utility_bound: float = 0.55
    promote_margin: float = 0.0
    demote_margin: float = 0.0
    min_pairs_before_switch: int = 25
    cooldown_rounds: int = 50
    pair_probe_rate: float = 0.14  # fraction of traffic allocated to time-paired A/B blocks


class AnytimeStrategyArbiter:
    """Time-Paired Randomized Block Anytime-Valid Confidence Sequence Policy Arbiter.

    Allocates a small fraction (`pair_probe_rate`) of incoming requests into adjacent
    2-request randomized pairs comparing `challenger` vs `baseline_strategy` in random
    order `[challenger, baseline]` or `[baseline, challenger]`.
    When both halves of a pair receive feedback (regardless of arrival order or delay!),
    the completed pair emits an unbiased, drift-matched paired difference:
        D_m(challenger) = u_challenger - u_baseline
    monitored by a Waudby-Smith & Ramdas (2024) anytime-valid Empirical-Bernstein CS.
    """

    def __init__(
        self,
        strategies: Sequence[str],
        baseline_strategy: str,
        initial_active: Optional[str] = None,
        config: Optional[StrategyArbiterConfig] = None,
    ) -> None:
        self.strategies = list(strategies)
        if baseline_strategy not in self.strategies:
            raise ValueError(f"baseline_strategy {baseline_strategy} must be in strategies")
        self.baseline_strategy = baseline_strategy
        self.challengers = [s for s in self.strategies if s != baseline_strategy]
        self.config = config or StrategyArbiterConfig()
        self.initial_active = initial_active or baseline_strategy
        self.reset()

    def reset(self) -> None:
        self.active_strategy: str = self.initial_active
        self.rounds_observed: int = 0
        self.last_switch_round: int = -10_000
        self.transitions: List[Dict[str, object]] = []
        self.strategy_counts: Dict[str, int] = {s: 0 for s in self.strategies}
        self.strategy_feedback_counts: Dict[str, int] = {s: 0 for s in self.strategies}
        self._pair_seq: int = 0
        self._pending_second_half: Optional[Tuple[int, str, str]] = None  # (pair_id, challenger_name, strategy_to_assign)
        self._open_pairs: Dict[int, Dict[str, object]] = {}
        self._decision_to_pair: Dict[str, Tuple[int, str, str]] = {}  # decision_id -> (pair_id, challenger, role)
        per_cs_delta = self.config.delta / max(len(self.challengers), 1)
        self.cs_diff_vs_base: Dict[str, EmpiricalBernsteinCS] = {
            s: EmpiricalBernsteinCS(delta=per_cs_delta, bound=2.0 * self.config.utility_bound, v0=0.05)
            for s in self.challengers
        }

    def assign_strategy(
        self,
        decision_id: str,
        rng: np.random.Generator,
        allow_explore: bool = True,
        poison_alarm_active: bool = False,
        probe_rate: Optional[float] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        """Assign strategy with exact probability and optional time-paired A/B tag."""
        if poison_alarm_active:
            probs = {s: (1.0 if s == self.baseline_strategy else 0.0) for s in self.strategies}
            self.strategy_counts[self.baseline_strategy] += 1
            return self.baseline_strategy, 1.0, probs

        if not allow_explore or not self.challengers:
            probs = {s: (1.0 if s == self.active_strategy else 0.0) for s in self.strategies}
            self.strategy_counts[self.active_strategy] += 1
            return self.active_strategy, 1.0, probs

        # If a 2-step randomized pair is half-open, immediately serve its randomized partner!
        if self._pending_second_half is not None:
            pair_id, chall, second_strat = self._pending_second_half
            self._pending_second_half = None
            role = "challenger" if second_strat == chall else "baseline"
            self._decision_to_pair[decision_id] = (pair_id, chall, role)
            probs = {s: 0.0 for s in self.strategies}
            probs[chall] = 0.5
            probs[self.baseline_strategy] = 0.5
            self.strategy_counts[second_strat] += 1
            return second_strat, 0.5, probs

        eff_rate = self.config.pair_probe_rate if probe_rate is None else float(probe_rate)
        # During initial certification while on baseline, use slightly faster paired probe rate
        # then taper cleanly once certified or after 1200 rounds.
        if self.active_strategy == self.baseline_strategy and self.rounds_observed < 1400:
            eff_rate = min(0.26, max(eff_rate, 0.22))
        elif self.rounds_observed >= 1800:
            eff_rate = max(0.06, eff_rate * 0.5)

        p_start_pair = min(max(eff_rate * 0.5, 0.0), 0.25)
        if rng.random() < p_start_pair:
            # F_{t-1}-measurable challenger selection (preserves exact 50/50 martingale validity):
            # Prioritize active challenger when active != base, else pick highest-UCB challenger
            # (with minimum exploration so every challenger gets at least min_pairs_before_switch).
            if self.active_strategy != self.baseline_strategy and (len(self.challengers) == 1 or rng.random() < 0.70):
                chall = self.active_strategy
            else:
                under = [s for s in self.challengers if self.cs_diff_vs_base[s].n < 15]
                if under:
                    chall = under[int(rng.integers(0, len(under)))]
                else:
                    chall = max(self.challengers, key=lambda s: self.cs_diff_vs_base[s].ucb())
            self._pair_seq += 1
            pair_id = self._pair_seq
            self._open_pairs[pair_id] = {"challenger": chall, "challenger_u": None, "baseline_u": None}
            if rng.random() < 0.5:
                first_strat, second_strat, role = chall, self.baseline_strategy, "challenger"
            else:
                first_strat, second_strat, role = self.baseline_strategy, chall, "baseline"
            self._pending_second_half = (pair_id, chall, second_strat)
            self._decision_to_pair[decision_id] = (pair_id, chall, role)
            probs = {s: 0.0 for s in self.strategies}
            probs[chall] = 0.5
            probs[self.baseline_strategy] = 0.5
            self.strategy_counts[first_strat] += 1
            return first_strat, 0.5, probs

        # Standard production exploitation of active_strategy
        probs = {s: (1.0 if s == self.active_strategy else 0.0) for s in self.strategies}
        self.strategy_counts[self.active_strategy] += 1
        return self.active_strategy, 1.0, probs

    def observe(
        self,
        assigned_strategy: str,
        strategy_propensity: float,
        realized_utility: float,
        decision_id: Optional[str] = None,
        step: int = 0,
    ) -> str:
        """Close completed time-paired blocks and update anytime-valid CS strictly by decision_id."""
        if assigned_strategy not in self.strategy_counts:
            return self.active_strategy
        self.rounds_observed += 1
        self.strategy_feedback_counts[assigned_strategy] += 1

        if decision_id is not None and decision_id in self._decision_to_pair:
            pair_id, chall, role = self._decision_to_pair.pop(decision_id)
            slot = self._open_pairs.get(pair_id)
            if slot is not None:
                slot[f"{role}_u"] = float(realized_utility)
                if slot["challenger_u"] is not None and slot["baseline_u"] is not None:
                    diff = float(slot["challenger_u"]) - float(slot["baseline_u"])
                    self.cs_diff_vs_base[chall].update(diff)
                    self._open_pairs.pop(pair_id, None)
                    # Prune very old unclosed pairs (missing feedback) to bound memory
                    if len(self._open_pairs) > 2000:
                        oldest_key = next(iter(self._open_pairs))
                        self._open_pairs.pop(oldest_key, None)

        if (self.rounds_observed - self.last_switch_round) < self.config.cooldown_rounds:
            return self.active_strategy

        base = self.baseline_strategy
        min_p = self.config.min_pairs_before_switch
        new_active = self.active_strategy
        reason = ""

        # 1. Demote active challenger to baseline if anytime-valid UCB(chall - base) < -demote_margin
        if self.active_strategy != base:
            cs_cur = self.cs_diff_vs_base[self.active_strategy]
            if cs_cur.n >= min_p and cs_cur.ucb() < -self.config.demote_margin:
                new_active = base
                reason = "anytime_paired_cs_demote_to_baseline"

        # 2. Promote best challenger with strictly positive anytime-valid LCB(chall - base) > promote_margin
        best_cand = None
        best_mean = -1e9
        for s, cs in self.cs_diff_vs_base.items():
            if cs.n >= min_p and cs.lcb() > self.config.promote_margin and cs.mean > best_mean:
                best_mean = cs.mean
                best_cand = s
        if best_cand is not None and best_cand != new_active:
            if new_active == base or best_mean > self.cs_diff_vs_base[new_active].mean + 0.005:
                new_active = best_cand
                reason = "anytime_paired_cs_promote_superior"

        if new_active != self.active_strategy:
            diag = {
                s: {"pairs": cs.n, "mean_diff": round(cs.mean, 5), "lcb": round(cs.lcb(), 5), "ucb": round(cs.ucb(), 5)}
                for s, cs in self.cs_diff_vs_base.items()
            }
            self.transitions.append(
                {
                    "step": int(step),
                    "round": self.rounds_observed,
                    "from": self.active_strategy,
                    "to": new_active,
                    "reason": reason,
                    "paired_cs": diag,
                }
            )
            self.active_strategy = new_active
            self.last_switch_round = self.rounds_observed

        return self.active_strategy

    def get_diagnostics(self) -> Dict[str, object]:
        return {
            "active_strategy": self.active_strategy,
            "baseline_strategy": self.baseline_strategy,
            "rounds_observed": self.rounds_observed,
            "strategy_counts": dict(self.strategy_counts),
            "strategy_feedback_counts": dict(self.strategy_feedback_counts),
            "n_transitions": len(self.transitions),
            "transitions": self.transitions[-10:],
            "paired_confidence_sequences": {
                s: {
                    "pairs": cs.n,
                    "mean_diff_vs_base": round(cs.mean, 5),
                    "lcb_95": round(cs.lcb(), 5),
                    "ucb_95": round(cs.ucb(), 5),
                }
                for s, cs in self.cs_diff_vs_base.items()
            },
        }

    def snapshot(self) -> Dict[str, object]:
        return {
            "active_strategy": self.active_strategy,
            "rounds_observed": self.rounds_observed,
            "last_switch_round": self.last_switch_round,
            "cs_diff_vs_base": {s: cs.snapshot() for s, cs in self.cs_diff_vs_base.items()},
        }

    def restore(self, snap: Dict[str, object]) -> None:
        self.active_strategy = str(snap["active_strategy"])
        self.rounds_observed = int(snap["rounds_observed"])
        self.last_switch_round = int(snap["last_switch_round"])
        for s, cs_s in snap["cs_diff_vs_base"].items():
            if s in self.cs_diff_vs_base:
                self.cs_diff_vs_base[s].restore(cs_s)
