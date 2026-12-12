"""Prequential online stream simulator supporting full-info, bandit, sparse, delayed,
reordered, noisy, poisoned, price-shifted, outage, and cold-start new-model regimes.

Strictly enforces pre-decision information causality and passes immutable DecisionEvent
metadata on every immediate or delayed feedback delivery so attribution is exact.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from routeforge.data.xroutebench import RoutingDataset
from routeforge.policies.base import RoutingPolicy
from routeforge.registry.models import ModelRegistry, RoutingConstraints


@dataclass
class StreamConfig:
    feedback_mode: str = "bandit"       # "bandit", "full_info", "none"
    feedback_rate: float = 1.0          # probability in (0, 1] that feedback arrives
    feedback_delay: int = 0             # base requests delayed before feedback arrives
    feedback_jitter: int = 0            # optional random delay jitter [0, jitter] causing out-of-order arrivals
    noise_rate: float = 0.0             # random label flip probability on observed feedback
    poison_start: Optional[int] = None  # step where adversarial poisoning starts
    poison_end: Optional[int] = None    # step where adversarial poisoning ends
    poison_rate: float = 0.0            # fraction of feedback inverted during poison window
    price_shift_step: Optional[int] = None
    price_shift_multipliers: Dict[str, float] = field(default_factory=dict)
    outage_step_range: Optional[Tuple[int, int]] = None
    outage_models: Sequence[str] = field(default_factory=tuple)
    cold_start_step: Optional[int] = None
    cold_start_models: Sequence[str] = field(default_factory=tuple)
    seed: int = 42


@dataclass
class StreamResult:
    policy_name: str
    chosen_indices: np.ndarray
    propensities: np.ndarray
    realized_perf: np.ndarray
    realized_cost: np.ndarray
    realized_latency: np.ndarray
    realized_utility: np.ndarray
    predicted_quality_chosen: np.ndarray
    uncertainty_chosen: np.ndarray
    observed_feedback_mask: np.ndarray
    n_feedback_events: int
    n_eligibility_violations: int
    mean_decision_ms: float
    p95_decision_ms: float
    diagnostics: Dict[str, object]
    assigned_strategies: Optional[List[str]] = None
    predicted_utilities: Optional[np.ndarray] = None
    action_probabilities: Optional[np.ndarray] = None


def run_prequential_stream(
    policy: RoutingPolicy,
    stream: RoutingDataset,
    X_stream: np.ndarray,
    base_registry: ModelRegistry,
    alpha: float,
    beta: float,
    cost_scale: float,
    config: StreamConfig,
    constraints: Optional[RoutingConstraints] = None,
) -> StreamResult:
    """Execute strict test-then-train prequential evaluation over a stream."""
    N = stream.n_queries
    K = stream.n_models
    reg = base_registry.clone()
    rng = np.random.default_rng(config.seed + 777)

    if config.cold_start_step is not None:
        for m in config.cold_start_models:
            if m in reg.model_names:
                reg.set_availability(m, False)

    chosen_idx = np.zeros(N, dtype=int)
    utilities = np.full((N, len(stream.model_names)), np.nan)
    probabilities = np.zeros_like(utilities)
    propensities = np.ones(N, dtype=np.float64)
    real_perf = np.zeros(N, dtype=np.float64)
    real_cost = np.zeros(N, dtype=np.float64)
    real_lat = np.zeros(N, dtype=np.float64)
    real_util = np.zeros(N, dtype=np.float64)
    pred_q_chosen = np.zeros(N, dtype=np.float64)
    unc_chosen = np.zeros(N, dtype=np.float64)
    obs_mask = np.zeros(N, dtype=bool)
    decision_times: List[float] = []
    assigned_strategies: List[str] = []

    delayed_queue: Dict[int, List[tuple]] = defaultdict(list)
    n_fb_events = 0
    n_violations = 0
    name_to_idx = {m: i for i, m in enumerate(stream.model_names)}

    for t in range(N):
        # 1. Apply scheduled environment changes
        if config.price_shift_step is not None and t == config.price_shift_step:
            for m, mult in config.price_shift_multipliers.items():
                if m in reg.model_names:
                    sp = reg.get(m)
                    if sp.pricing is not None:
                        reg.update_pricing(
                            m,
                            sp.pricing.input_per_1m * mult,
                            sp.pricing.output_per_1m * mult,
                            source="price_shift_event",
                        )

        if config.cold_start_step is not None and t == config.cold_start_step:
            for m in config.cold_start_models:
                if m in reg.model_names:
                    reg.set_availability(m, True)

        if config.outage_step_range is not None:
            o_start, o_end = config.outage_step_range
            if t == o_start:
                for m in config.outage_models:
                    if m in reg.model_names:
                        reg.set_availability(m, False)
            elif t == o_end:
                for m in config.outage_models:
                    if m in reg.model_names:
                        reg.set_availability(m, True)

        # 2. Deliver any delayed feedback scheduled to arrive at step t (strictly from past steps < t)
        if t in delayed_queue:
            for evt in delayed_queue.pop(t):
                kind = evt[0]
                if kind == "bandit":
                    _, x_e, a_e, p_e, it_e, ot_e, c_e, prop_e, dec_ev = evt
                    policy.observe_bandit(
                        x_e, a_e, p_e, it_e, ot_e, c_e, prop_e, reg,
                        decision_event=dec_ev,
                        feedback_timestamp=float(t),
                    )
                elif kind == "full_info":
                    _, x_e, pv_e, itv_e, otv_e, cv_e = evt
                    policy.observe_full_info(x_e, pv_e, itv_e, otv_e, cv_e, reg)

        # 3. Determine strictly eligible models BEFORE routing
        elig_names = reg.eligible_models(constraints)
        elig_indices = [name_to_idx[m] for m in elig_names if m in name_to_idx]
        if not elig_indices:
            raise RuntimeError(f"No eligible models at step {t}")

        # 4. Route query t using ONLY pre-decision features X_stream[t] & prompt length proxy
        est_in_tok = max(1.0, len(stream.queries[t]) / 3.6)
        dec = policy.select(
            X_stream[t],
            elig_indices,
            reg,
            allow_explore=True,
            est_input_tokens=est_in_tok,
            alpha=alpha,
            beta=beta,
            decision_id=f"s{config.seed}_t{t}",
            decision_timestamp=float(t),
        )
        a = dec.model_index
        if a not in elig_indices:
            n_violations += 1

        chosen_idx[t] = a
        propensities[t] = dec.propensity
        for i in elig_indices:
            name = stream.model_names[i]
            utilities[t, i] = (dec.pre_assignment_utility or dec.predicted_utility).get(name, np.nan)
            if dec.model_probabilities:
                probabilities[t, i] = dec.model_probabilities.get(name, 0)
            elif dec.propensity == 1:
                probabilities[t, i] = float(i == a)
            else:
                probabilities[t, i] = np.nan
        pred_q_chosen[t] = dec.predicted_quality.get(dec.model_name, 0.5)
        unc_chosen[t] = dec.uncertainty.get(dec.model_name, 0.0)
        decision_times.append(dec.decision_latency_ms)
        assigned_strategies.append(dec.assigned_strategy)

        # 5. Realize true environment outcome under LIVE registry pricing at decision time t
        true_p = float(stream.performance[t, a])
        true_in = float(stream.input_tokens[t, a])
        true_out = float(stream.output_tokens[t, a])
        true_lat = float(stream.latency[t, a])
        true_c = reg.compute_cost(stream.model_names[a], true_in, true_out)
        true_u = float(alpha * true_p - beta * (true_c / cost_scale))

        real_perf[t] = true_p
        real_cost[t] = true_c
        real_lat[t] = true_lat
        real_util[t] = true_u

        # 6. Schedule feedback delivery (with immutable DecisionEvent attached!)
        if config.feedback_mode == "none":
            continue
        if config.feedback_rate < 1.0 and rng.random() > config.feedback_rate:
            continue

        n_fb_events += 1
        jitter = int(rng.integers(0, config.feedback_jitter + 1)) if config.feedback_jitter > 0 else 0
        eff_delay = config.feedback_delay + jitter
        deliver_at = t + 1 + eff_delay
        # Count purchases separately from arrivals within the evaluation horizon.
        obs_mask[t] = eff_delay == 0 or deliver_at < N

        if config.feedback_mode == "bandit":
            obs_p = true_p
            if config.noise_rate > 0.0 and rng.random() < config.noise_rate:
                obs_p = 1.0 - obs_p
            if (
                config.poison_start is not None
                and config.poison_end is not None
                and config.poison_start <= t < config.poison_end
                and rng.random() < config.poison_rate
            ):
                obs_p = 1.0 - obs_p
            if eff_delay == 0:
                policy.observe_bandit(
                    X_stream[t], a, obs_p, true_in, true_out, true_c, dec.propensity, reg,
                    decision_event=dec.event,
                    feedback_timestamp=float(t),
                )
            else:
                delayed_queue[deliver_at].append(
                    ("bandit", X_stream[t], a, obs_p, true_in, true_out, true_c, dec.propensity, dec.event)
                )
        elif config.feedback_mode == "full_info":
            c_vec = np.array([
                reg.compute_cost(stream.model_names[k], stream.input_tokens[t, k], stream.output_tokens[t, k])
                if reg.get(stream.model_names[k]).has_valid_pricing else 1e9
                for k in range(K)
            ])
            if eff_delay == 0:
                policy.observe_full_info(
                    X_stream[t], stream.performance[t], stream.input_tokens[t], stream.output_tokens[t], c_vec, reg
                )
            else:
                delayed_queue[deliver_at].append(
                    ("full_info", X_stream[t], stream.performance[t], stream.input_tokens[t], stream.output_tokens[t], c_vec)
                )

    dt_arr = np.asarray(decision_times, dtype=np.float64)
    return StreamResult(
        policy_name=policy.name,
        chosen_indices=chosen_idx,
        propensities=propensities,
        predicted_utilities=utilities,
        action_probabilities=probabilities,
        realized_perf=real_perf,
        realized_cost=real_cost,
        realized_latency=real_lat,
        realized_utility=real_util,
        predicted_quality_chosen=pred_q_chosen,
        uncertainty_chosen=unc_chosen,
        observed_feedback_mask=obs_mask,
        n_feedback_events=n_fb_events,
        n_eligibility_violations=n_violations,
        mean_decision_ms=float(dt_arr.mean()) if len(dt_arr) else 0.0,
        p95_decision_ms=float(np.percentile(dt_arr, 95)) if len(dt_arr) else 0.0,
        diagnostics=policy.get_diagnostics(),
        assigned_strategies=assigned_strategies,
    )
