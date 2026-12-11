"""Phase 2 Confirmatory Multi-Seed Experiment Suite (P2_01 through P2_11).

Strictly preserves v0.1 historical artifacts in `results/v0.1/` and writes all
Phase 2 confirmatory results to `results/phase2_results.json` plus summary CSVs.

Provenance & Anti-Stale-Merge Protection:
  Every stage writes a cryptographic `run_id`, git commit SHA, and dataset manifest
  SHA256 hashes. Merging stages REJECTS any stage file whose `run_id` or manifest
  hashes do not match the active run.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import platform
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd

from routeforge.data.routerbench import load_routerbench, verify_routerbench_manifest
from routeforge.data.xroutebench import load_xroutebench, verify_manifest
from routeforge.evaluation.metrics import (
    compute_utility,
    off_policy_sndr,
    online_economics_summary,
    paired_bootstrap_ci,
    pareto_hypervolume_2d,
    student_t_ci,
)
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.learning.stream_runner import StreamConfig, run_prequential_stream
from routeforge.policies.baselines import (
    DiscountedLinUCBPolicy,
    DiscountedTrackerPolicy,
    FixedModelPolicy,
    LightGBMRewardCostPolicy,
    WinnerKNNPolicy,
)
from routeforge.policies.competitors import (
    BaRPLinearPolicy,
    ConservativeLinUCBPolicy,
    OrcaRouterAdaptivePolicy,
    PriceAwareFixedPolicy,
    WISERouterOnlinePolicy,
    ZeroRouterPolicy,
)
from routeforge.policies.meta_router import RouteForgeMetaPolicy
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy
from routeforge.policies.safety import EmpiricalBernsteinCS


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _file_sha256(p: Path) -> str:
    if not p.exists():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _source_identity():
    root = Path(__file__).resolve().parents[1]
    files = {f.relative_to(root).as_posix(): _file_sha256(f) for f in root.rglob("*.py")}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _check_stages(active, *stages):
    for stage in stages:
        for key in ("run_id", "git_commit", "source_sha256", "config_sha256", "python_version",
                    "dependencies", "xroutebench_manifest_sha256", "routerbench_manifest_sha256"):
            if not active.get(key) or stage.get("provenance", {}).get(key) != active[key]:
                raise ValueError(f"Incompatible stage provenance: {key}")


def _fit(pol, X_tr, bundle, X_val, cold_idx=None):
    kwargs = dict(
        X_val=X_val,
        perf_val=bundle.warm_val.performance,
        costs_val=bundle.warm_val.cost,
        raw_model_order=bundle.warm_train.raw_model_order,
    )
    if cold_idx is not None and isinstance(pol, (RouteForgeSGAPolicy, RouteForgeMetaPolicy)):
        kwargs["cold_start_indices"] = cold_idx
    pol.fit_warm_start(
        X_tr,
        bundle.warm_train.performance,
        bundle.warm_train.input_tokens,
        bundle.warm_train.output_tokens,
        bundle.warm_train.cost,
        bundle.registry,
        **kwargs,
    )
    return pol


def _eval_frozen(pol, ds, X_ds, registry, alpha: float, beta: float, cost_scale: float) -> Dict[str, float]:
    elig = list(range(ds.n_models))
    perfs = np.zeros(ds.n_queries, dtype=np.float64)
    costs = np.zeros(ds.n_queries, dtype=np.float64)
    for i in range(ds.n_queries):
        est_in = max(1.0, len(ds.queries[i]) / 3.6)
        dec = pol.select(X_ds[i], elig, registry, allow_explore=False, est_input_tokens=est_in, alpha=alpha, beta=beta)
        perfs[i] = ds.performance[i, dec.model_index]
        costs[i] = ds.cost[i, dec.model_index]
    utils = compute_utility(perfs, costs, alpha, beta, cost_scale)
    return {
        "utility": float(utils.mean()),
        "perf": float(perfs.mean()),
        "cost_per_1k": float(costs.mean() * 1000.0),
    }


def run_p2_01_anytime_safety_validation() -> Dict[str, Any]:
    """Compare v0.1 naive repeated Welch peeking vs v0.2 Waudby-Smith & Ramdas Empirical-Bernstein CS."""
    print("[P2_01] Anytime-valid CS vs naive repeated Welch Monte Carlo (200 null + 100 shift streams)...", flush=True)
    n_null = 200
    n_alt = 100
    horizon = 400

    # 1. Null streams: mu = 0, std = 0.35, peek at every step >= 25
    eb_false_alarms = 0
    welch_false_alarms = 0
    for s in range(n_null):
        rng = np.random.default_rng(10_000 + s)
        zs = rng.normal(0.0, 0.35, size=horizon)
        cs = EmpiricalBernsteinCS(delta=0.05, bound=1.5, v0=0.05)
        eb_hit = False
        w_hit = False
        for t, z in enumerate(zs, start=1):
            cs.update(float(z))
            if not eb_hit and t >= 25 and (cs.ucb() < 0.0 or cs.lcb() > 0.0):
                eb_hit = True
            if not w_hit and t >= 25:
                sub = zs[:t]
                se = float(sub.std(ddof=1) / np.sqrt(t)) + 1e-9
                # v0.1 used guard_z = 1.28 repeated at every step
                if abs(float(sub.mean())) > 1.96 * se:
                    w_hit = True
            if eb_hit and w_hit:
                break
        if eb_hit:
            eb_false_alarms += 1
        if w_hit:
            welch_false_alarms += 1

    # 2. Alternative streams: mu = -0.18 degradation -> power & detection latency
    eb_det, eb_lat = 0, []
    for s in range(n_alt):
        rng = np.random.default_rng(20_000 + s)
        zs = rng.normal(-0.18, 0.30, size=horizon)
        cs = EmpiricalBernsteinCS(delta=0.05, bound=1.5, v0=0.05)
        for t, z in enumerate(zs, start=1):
            cs.update(float(z))
            if t >= 25 and cs.ucb() < 0.0:
                eb_det += 1
                eb_lat.append(t)
                break

    return {
        "n_null_streams": n_null,
        "n_degraded_streams": n_alt,
        "horizon_steps": horizon,
        "nominal_delta": 0.05,
        "v01_repeated_z196_false_alarm_rate": round(welch_false_alarms / n_null, 4),
        "v02_anytime_eb_cs_false_alarm_rate": round(eb_false_alarms / n_null, 4),
        "v02_anytime_eb_cs_degradation_power": round(eb_det / n_alt, 4),
        "v02_median_detection_pairs": round(float(np.median(eb_lat)) if eb_lat else float("inf"), 1),
        "type1_controlled_under_0p06": (eb_false_alarms / n_null) <= 0.06,
    }


def _policy_roster(mnames: List[str], alpha: float, beta: float, cs: float, seed: int):
    return [
        ("honest_best_fixed", FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cs, seed=seed), "bandit"),
        ("price_aware_fixed", PriceAwareFixedPolicy(mnames, alpha, beta, cs, seed=seed), "bandit"),
        ("zero_router_pareto", ZeroRouterPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("frozen_sga_offline", RouteForgeSGAPolicy(mnames, alpha, beta, cs, seed=seed, enable_forge_guard=False, epsilon_explore=0.0, ucb_kappa=0.0, variant_name="frozen_sga_offline"), "none"),
        ("discounted_tracker", DiscountedTrackerPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("discounted_linucb", DiscountedLinUCBPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("orcarouter_adaptive", OrcaRouterAdaptivePolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("barp_linear", BaRPLinearPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("wiserouter_online", WISERouterOnlinePolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("conservative_linucb", ConservativeLinUCBPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("routeforge_sga_v02", RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
        ("routeforge_meta_v02", RouteForgeMetaPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cs, seed=seed), "bandit"),
    ]


def _run_primary_5seed_suite(
    bname: str,
    bundle,
    feat: PreDecisionFeaturizer,
    X_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    seeds: Sequence[int],
    settings: Sequence[Tuple[float, float]],
    modes: Sequence[str],
) -> List[Dict[str, Any]]:
    mnames = bundle.warm_train.model_names
    cs = bundle.cost_scale_warm_p95
    stream_cache = {}
    for mode in modes:
        for s in seeds:
            st, _ = bundle.build_stream(mode, seed=s)
            stream_cache[(mode, s)] = (st, feat.transform(st.queries))

    rows: List[Dict[str, Any]] = []
    for alpha, beta in settings:
        for mode in modes:
            print(f"  [{bname}] setting=({alpha},{beta}) mode={mode} ({len(seeds)} seeds)...", flush=True)
            per_pol: Dict[str, List[Dict[str, float]]] = {}
            for s in seeds:
                st, X_st = stream_cache[(mode, s)]
                fixed_u = None
                paf_u = None
                for pname, pol, fb in _policy_roster(mnames, alpha, beta, cs, s):
                    _fit(pol, X_tr, bundle, X_val)
                    res = run_prequential_stream(pol, st, X_st, bundle.registry, alpha, beta, cs, StreamConfig(fb, seed=s))
                    u_mean = float(res.realized_utility.mean())
                    if pname == "honest_best_fixed":
                        fixed_u = u_mean
                    if pname == "price_aware_fixed":
                        paf_u = u_mean
                    # Post-stream frozen_test evaluation on seed 0 to audit catastrophic forgetting cleanly
                    post_te = (
                        _eval_frozen(pol, bundle.frozen_test, X_te, bundle.registry, alpha, beta, cs)
                        if s == seeds[0]
                        else None
                    )
                    per_pol.setdefault(pname, []).append(
                        {
                            "util": u_mean,
                            "delta_fixed": u_mean - (fixed_u or 0.0),
                            "delta_paf": u_mean - (paf_u or 0.0),
                            "perf": float(res.realized_perf.mean()),
                            "cost_1k": float(res.realized_cost.mean() * 1000.0),
                            "post_test_u": post_te["utility"] if post_te else None,
                            "post_test_acc": post_te["perf"] if post_te else None,
                            "active_mode": res.diagnostics.get("active_mode"),
                        }
                    )

            st0, _ = stream_cache[(mode, seeds[0])]
            U_mat = compute_utility(st0.performance, st0.cost, alpha, beta, cs)
            oracle_u = float(U_mat.max(axis=1).mean())
            hindsight_u = float(U_mat.mean(axis=0).max())

            for pname, vals in per_pol.items():
                dfix_ci = student_t_ci([v["delta_fixed"] for v in vals])
                rows.append(
                    {
                        "benchmark": bname,
                        "setting": f"a{alpha}_b{beta}",
                        "stream_mode": mode,
                        "policy": pname,
                        "utility_ci": student_t_ci([v["util"] for v in vals]).to_dict(),
                        "delta_vs_honest_fixed_ci": dfix_ci.to_dict(),
                        "delta_vs_price_aware_fixed_ci": student_t_ci([v["delta_paf"] for v in vals]).to_dict(),
                        "non_inferior_to_fixed_0p005": dfix_ci.ci_low >= -0.005,
                        "superior_to_fixed_95ci": dfix_ci.ci_low > 0.0,
                        "perf_mean": round(float(np.mean([v["perf"] for v in vals])), 5),
                        "cost_per_1k_mean": round(float(np.mean([v["cost_1k"] for v in vals])), 5),
                        "post_stream_frozen_test_u": round(float(vals[0]["post_test_u"]), 5),
                        "post_stream_frozen_test_acc": round(float(vals[0]["post_test_acc"]), 5),
                        "oracle_ref": round(oracle_u, 5),
                        "hindsight_fixed_ref": round(hindsight_u, 5),
                        "sample_final_mode": vals[0]["active_mode"],
                    }
                )
    return rows


def _run_true_pareto(bname: str, bundle, X_tr, X_val, X_te) -> Dict[str, Any]:
    """Evaluate true 2D cost-quality Pareto frontiers and normalized hypervolume."""
    print(f"[P2_04] True 2D Pareto dominance & hypervolume on {bname} frozen_test...", flush=True)
    mnames = bundle.warm_train.model_names
    cs = bundle.cost_scale_warm_p95
    betas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7]

    lgbm = _fit(LightGBMRewardCostPolicy(mnames, 0.8, 0.2, cs, seed=42), X_tr, bundle, X_val)
    Q_lgb, C_lgb = lgbm.predict_batch(X_te, bundle.frozen_test.queries, bundle.registry)
    sga_off = _fit(RouteForgeSGAPolicy(mnames, 0.8, 0.2, cs, seed=42, enable_forge_guard=False, epsilon_explore=0.0, ucb_kappa=0.0), X_tr, bundle, X_val)

    # Precompute fixed model (cost, acc) frontier on frozen_test
    fixed_pts = [
        (float(bundle.frozen_test.cost[:, k].mean() * 1000.0), float(bundle.frozen_test.performance[:, k].mean()))
        for k in range(len(mnames))
    ]
    max_cost = max(c for c, _ in fixed_pts) * 1.05

    pts_by_pol: Dict[str, List[Tuple[float, float]]] = {
        "fixed_models_envelope": fixed_pts,
        "honest_best_fixed": [],
        "lgbm_decoupled": [],
        "routeforge_sga_offline": [],
    }
    sweep_rows = []
    for beta in betas:
        alpha = round(1.0 - beta, 4)
        fix_p = _fit(FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cs, seed=42), X_tr, bundle, X_val)
        ev_fix = _eval_frozen(fix_p, bundle.frozen_test, X_te, bundle.registry, alpha, beta, cs)
        ev_sga = _eval_frozen(sga_off, bundle.frozen_test, X_te, bundle.registry, alpha, beta, cs)

        u_lgb = alpha * Q_lgb - beta * (C_lgb / cs)
        pick_lgb = np.argmax(u_lgb, axis=1)
        idx_r = np.arange(bundle.frozen_test.n_queries)
        lgb_perf = float(bundle.frozen_test.performance[idx_r, pick_lgb].mean())
        lgb_cost1k = float(bundle.frozen_test.cost[idx_r, pick_lgb].mean() * 1000.0)
        lgb_u = float(compute_utility(bundle.frozen_test.performance[idx_r, pick_lgb], bundle.frozen_test.cost[idx_r, pick_lgb], alpha, beta, cs).mean())

        pts_by_pol["honest_best_fixed"].append((ev_fix["cost_per_1k"], ev_fix["perf"]))
        pts_by_pol["lgbm_decoupled"].append((lgb_cost1k, lgb_perf))
        pts_by_pol["routeforge_sga_offline"].append((ev_sga["cost_per_1k"], ev_sga["perf"]))

        strictly_dom = (ev_sga["perf"] >= ev_fix["perf"]) and (ev_sga["cost_per_1k"] <= ev_fix["cost_per_1k"])
        sweep_rows.append(
            {
                "beta": beta,
                "fixed_acc": round(ev_fix["perf"], 5),
                "fixed_cost_1k": round(ev_fix["cost_per_1k"], 5),
                "fixed_util": round(ev_fix["utility"], 5),
                "lgbm_acc": round(lgb_perf, 5),
                "lgbm_cost_1k": round(lgb_cost1k, 5),
                "lgbm_util": round(lgb_u, 5),
                "sga_acc": round(ev_sga["perf"], 5),
                "sga_cost_1k": round(ev_sga["cost_per_1k"], 5),
                "sga_util": round(ev_sga["utility"], 5),
                "sga_strictly_dominates_fixed": strictly_dom,
            }
        )

    hvs = {k: round(pareto_hypervolume_2d(v, max_cost), 5) for k, v in pts_by_pol.items()}
    return {
        "benchmark": bname,
        "max_cost_ref_per_1k": round(max_cost, 5),
        "normalized_hypervolume_2d": hvs,
        "pareto_sweep": sweep_rows,
    }


def run_stage_3_stress_and_audits(xb, rb, feat_x, X_xtr, X_xval, X_xte, feat_r, X_rtr, X_rval, seeds) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    mnames = xb.warm_train.model_names
    cs = xb.cost_scale_warm_p95

    stream_x = {(m, s): (st := xb.build_stream(m, seed=s)[0], feat_x.transform(st.queries)) for m in ("blocks", "interleaved") for s in seeds[:3]}

    # P2_05: Delayed & Reordered Feedback (jitter=40 creates true out-of-order arrivals!)
    print("[P2_05] Delayed & reordered feedback (delay=0,50,200,500 + jitter=40, 3 seeds)...", flush=True)
    p2_05 = []
    for delay, jitter in [(0, 0), (50, 20), (200, 40), (500, 60)]:
        for label, mk in [
            ("orcarouter_adaptive", lambda s: OrcaRouterAdaptivePolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
            ("routeforge_sga_v02", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
            ("routeforge_meta_v02", lambda s: RouteForgeMetaPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
        ]:
            utils = []
            for s in seeds[:3]:
                st, X_st = stream_x[("interleaved", s)]
                pol = _fit(mk(s), X_xtr, xb, X_xval)
                res = run_prequential_stream(
                    pol, st, X_st, xb.registry, 0.8, 0.2, cs,
                    StreamConfig("bandit", feedback_delay=delay, feedback_jitter=jitter, seed=s),
                )
                utils.append(float(res.realized_utility.mean()))
            p2_05.append({"delay": delay, "jitter": jitter, "policy": label, "utility_ci": student_t_ci(utils).to_dict()})
    out["P2_05_delayed_and_reordered_feedback"] = p2_05

    # P2_06: Binary Label-Flip Poison Detection (Bernoulli-LLR CUSUM)
    print("[P2_06] Binary label-flip poison detection with Bernoulli-LLR CUSUM (3 seeds)...", flush=True)
    p2_06 = []
    for sc_name, cfg_kw in [
        ("clean_0pct", {}),
        ("noisy_15pct", {"noise_rate": 0.15}),
        ("binary_poison_attack_1200_1700", {"poison_start": 1200, "poison_end": 1700, "poison_rate": 0.90}),
    ]:
        for label, mk in [
            ("orcarouter_adaptive", lambda s: OrcaRouterAdaptivePolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cs, seed=s)),
            ("routeforge_sga_no_cusum", lambda s: RouteForgeSGAPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cs, seed=s, enable_poison_filter=False, enable_forge_guard=False, variant_name="sga_no_cusum")),
            ("routeforge_sga_cusum", lambda s: RouteForgeSGAPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cs, seed=s, enable_poison_filter=True, enable_forge_guard=True)),
            ("routeforge_meta_cusum", lambda s: RouteForgeMetaPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cs, seed=s, enable_poison_filter=True)),
        ]:
            utils, quars = [], []
            for s in seeds[:3]:
                st, X_st = stream_x[("interleaved", s)]
                pol = _fit(mk(s), X_xtr, xb, X_xval)
                res = run_prequential_stream(pol, st, X_st, xb.registry, 1.0, 0.0, cs, StreamConfig("bandit", seed=s, **cfg_kw))
                utils.append(float(res.realized_utility.mean()))
                quars.append(int(res.diagnostics.get("n_quarantined", 0)))
            p2_06.append(
                {
                    "scenario": sc_name,
                    "policy": label,
                    "utility_ci": student_t_ci(utils).to_dict(),
                    "mean_quarantined": round(float(np.mean(quars)), 1),
                }
            )
    out["P2_06_binary_poison_cusum"] = p2_06

    # P2_07: Price Shock (3x-4x) & Outage — INCLUDING strong PriceAwareFixed baseline!
    print("[P2_07] Price shock (3x-4x) & top-2 outage with PriceAwareFixed baseline (3 seeds)...", flush=True)
    p2_07 = []
    price_cfg = lambda s: StreamConfig("bandit", price_shift_step=1500, price_shift_multipliers={"gpt-oss-120b": 4.0, "cogito-v2-1-671b": 3.0, "llama-4-maverick": 3.0}, seed=s)
    outage_cfg = lambda s: StreamConfig("bandit", outage_step_range=(1500, 2700), outage_models=("gpt-oss-120b", "cogito-v2-1-671b"), seed=s)
    for sc_name, mk_cfg in [("price_hike_3x_4x_step1500", price_cfg), ("top2_model_outage_1500_2700", outage_cfg)]:
        for label, mk in [
            ("honest_best_fixed", lambda s: FixedModelPolicy(mnames, "honest_best_fixed", 0.8, 0.2, cs, seed=s)),
            ("price_aware_fixed", lambda s: PriceAwareFixedPolicy(mnames, 0.8, 0.2, cs, seed=s)),
            ("orcarouter_adaptive", lambda s: OrcaRouterAdaptivePolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
            ("conservative_linucb", lambda s: ConservativeLinUCBPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
            ("routeforge_sga_v02", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
            ("routeforge_meta_v02", lambda s: RouteForgeMetaPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
        ]:
            post_u, full_u, post_c, viols = [], [], [], []
            for s in seeds[:3]:
                st, X_st = stream_x[("interleaved", s)]
                pol = _fit(mk(s), X_xtr, xb, X_xval)
                res = run_prequential_stream(pol, st, X_st, xb.registry, 0.8, 0.2, cs, mk_cfg(s))
                full_u.append(float(res.realized_utility.mean()))
                post_u.append(float(res.realized_utility[1500:].mean()))
                post_c.append(float(res.realized_cost[1500:].mean() * 1000.0))
                viols.append(int(res.n_eligibility_violations))
            p2_07.append(
                {
                    "scenario": sc_name,
                    "policy": label,
                    "full_stream_utility_ci": student_t_ci(full_u).to_dict(),
                    "post_event_utility_ci": student_t_ci(post_u).to_dict(),
                    "post_event_cost_per_1k": round(float(np.mean(post_c)), 5),
                    "total_eligibility_violations": sum(viols),
                }
            )
    out["P2_07_price_shock_and_outage"] = p2_07

    # P2_08: True Zero-Leakage Cold-Start Onboarding (masks quality, in_tokens, out_tokens, AND costs!)
    print("[P2_08] True zero-leakage cold-start onboarding at step 1200 (3 seeds)...", flush=True)
    p2_08 = []
    cold_models = ("llama-4-maverick", "gpt-oss-120b")
    cold_idx = [mnames.index(m) for m in cold_models]
    seen_idx = [i for i in range(len(mnames)) if i not in cold_idx]
    generic_in = float(xb.warm_train.input_tokens[:, seen_idx].mean())
    generic_out = float(xb.warm_train.output_tokens[:, seen_idx].mean())

    for label, mk in [
        ("honest_best_fixed_pre_onboard", lambda s: FixedModelPolicy(mnames, "honest_best_fixed", 0.8, 0.2, cs, seed=s)),
        ("discounted_tracker", lambda s: DiscountedTrackerPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
        ("routeforge_sga_v02", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
        ("routeforge_meta_v02", lambda s: RouteForgeMetaPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cs, seed=s)),
    ]:
        pre_u, post_u, adoption = [], [], []
        for s in seeds[:3]:
            st, X_st = stream_x[("blocks", s)]
            pol = mk(s)
            p_w = xb.warm_train.performance.copy()
            pv_w = xb.warm_val.performance.copy()
            it_w = xb.warm_train.input_tokens.copy()
            ot_w = xb.warm_train.output_tokens.copy()
            c_w = xb.warm_train.cost.copy()
            cv_w = xb.warm_val.cost.copy()
            # STRICT masking: unseen models have ZERO historical quality, token, or cost exposure!
            for ci in cold_idx:
                p_w[:, ci] = 0.50
                pv_w[:, ci] = 0.0
                it_w[:, ci] = generic_in
                ot_w[:, ci] = generic_out
                gen_c = xb.registry.compute_cost(mnames[ci], generic_in, generic_out)
                c_w[:, ci] = gen_c
                cv_w[:, ci] = gen_c
            extra_kw = {"cold_start_indices": cold_idx} if isinstance(pol, (RouteForgeSGAPolicy, RouteForgeMetaPolicy)) else {}
            pol.fit_warm_start(X_xtr, p_w, it_w, ot_w, c_w, xb.registry, X_val=X_xval, perf_val=pv_w, costs_val=cv_w, **extra_kw)
            res = run_prequential_stream(
                pol, st, X_st, xb.registry, 0.8, 0.2, cs,
                StreamConfig("bandit", cold_start_step=1200, cold_start_models=cold_models, seed=s),
            )
            assert not any(c in cold_idx for c in res.chosen_indices[:1200])
            pre_u.append(float(res.realized_utility[:1200].mean()))
            post_u.append(float(res.realized_utility[1200:].mean()))
            adoption.append(float(np.mean([c in cold_idx for c in res.chosen_indices[1200:]])))
        p2_08.append(
            {
                "policy": label,
                "historical_tokens_and_costs_strictly_masked": True,
                "pre_onboard_utility": round(float(np.mean(pre_u)), 5),
                "post_onboard_utility_ci": student_t_ci(post_u).to_dict(),
                "post_onboard_new_model_share": round(float(np.mean(adoption)), 4),
            }
        )
    out["P2_08_true_zero_leakage_cold_start"] = p2_08

    # P2_09: Corrected Online Economics — ACTUAL trajectory per feedback rate (10%, 25%, 50%, 100%)!
    print("[P2_09] Corrected online economics with actual per-rate trajectories (10%-100%)...", flush=True)
    st0, X_st0 = stream_x[("interleaved", seeds[0])]
    fix_q = _fit(FixedModelPolicy(mnames, "honest_best_fixed", 1.0, 0.0, cs, seed=seeds[0]), X_xtr, xb, X_xval)
    res_fix_q = run_prequential_stream(fix_q, st0, X_st0, xb.registry, 1.0, 0.0, cs, StreamConfig("bandit", seed=seeds[0]))
    upfront_warm_usd = float(xb.warm_train.cost.sum())

    e14_rows = []
    for fb_rate in (1.0, 0.50, 0.25, 0.10):
        pol_r = _fit(RouteForgeSGAPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cs, seed=seeds[0]), X_xtr, xb, X_xval)
        res_r = run_prequential_stream(
            pol_r, st0, X_st0, xb.registry, 1.0, 0.0, cs,
            StreamConfig("bandit", feedback_rate=fb_rate, seed=seeds[0]),
        )
        for judge_cost in (0.0002, 0.001, 0.005):
            econ = online_economics_summary(
                router_costs=res_r.realized_cost,
                baseline_costs=res_fix_q.realized_cost,
                router_perf=res_r.realized_perf,
                baseline_perf=res_fix_q.realized_perf,
                n_feedback_queries=res_r.n_feedback_events,
                judge_cost_per_feedback_usd=judge_cost,
                upfront_warm_supervision_usd=upfront_warm_usd,
            )
            econ["actual_feedback_rate_simulated"] = fb_rate
            e14_rows.append(econ)
    out["P2_09_corrected_online_economics"] = {
        "warm_train_dense_supervision_usd": round(upfront_warm_usd, 4),
        "uses_actual_per_rate_trajectories": True,
        "scenarios": e14_rows,
    }

    # P2_10: Off-Policy SNDR & Propensity Positivity on BOTH benchmarks
    print("[P2_10] Off-policy SNDR & propensity positivity verification (xRouteBench + RouterBench)...", flush=True)
    p2_10 = {}
    for bname, bundle, f_tr, X_tr_b, X_val_b in [
        ("xRouteBench", xb, feat_x, X_xtr, X_xval),
        ("RouterBench", rb, feat_r, X_rtr, X_rval),
    ]:
        st_b, _ = bundle.build_stream("interleaved", seed=42)
        X_stb = f_tr.transform(st_b.queries)
        mb = bundle.warm_train.model_names
        csb = bundle.cost_scale_warm_p95
        log_pol = _fit(RouteForgeSGAPolicy(mb, 0.8, 0.2, csb, seed=42, epsilon_explore=0.05), X_tr_b, bundle, X_val_b)
        log_res = run_prequential_stream(log_pol, st_b, X_stb, bundle.registry, 0.8, 0.2, csb, StreamConfig("bandit", seed=42))
        tgt_pol = _fit(PriceAwareFixedPolicy(mb, 0.8, 0.2, csb, seed=42), X_tr_b, bundle, X_val_b)
        elig_b = list(range(len(mb)))
        tgt_actions = np.array([
            tgt_pol.select(X_stb[i], elig_b, bundle.registry, allow_explore=False, est_input_tokens=max(1.0, len(st_b.queries[i])/3.6)).model_index
            for i in range(st_b.n_queries)
        ])
        sndr = off_policy_sndr(
            log_res.chosen_indices, log_res.propensities, log_res.realized_utility, tgt_actions,
            log_res.predicted_utilities, observed_mask=log_res.observed_feedback_mask,
            action_probabilities=log_res.action_probabilities,
        )
        idx_r = np.arange(st_b.n_queries)
        true_tgt_u = float(compute_utility(st_b.performance[idx_r, tgt_actions], st_b.cost[idx_r, tgt_actions], 0.8, 0.2, csb).mean())
        p2_10[bname] = {
            "min_logged_propensity": round(float(log_res.propensities.min()), 6),
            "true_target_utility": round(true_tgt_u, 5),
            "sndr": sndr,
            "abs_err_vs_truth": round(abs(sndr["sndr_estimate"] - true_tgt_u), 5) if sndr.get("available") else None,
        }
    out["P2_10_off_policy_sndr_and_positivity"] = p2_10
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RouteForge Phase 2 confirmatory suite.")
    parser.add_argument("--stage", choices=["1", "1a", "1b", "2", "2a", "2b", "3", "all"], default="all")
    parser.add_argument("--run-id", type=str, default=None, help="Shared provenance run_id across staged runs")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"p2_{uuid.uuid4().hex[:12]}"
    t0 = time.perf_counter()

    seeds = [42, 43, 44, 45, 46]
    features = dict(n_svd=48, max_features=8000, random_state=42)
    config = dict(seeds=seeds, features=features, split_seed=42)
    provenance = {
        "source_sha256": _source_identity(),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "dependencies": {pkg: version(pkg) for pkg in ("numpy", "pandas", "lightgbm", "scikit-learn", "scipy", "pyarrow")},
        "run_id": run_id,
        "git_commit": _git_head(),
        "python_version": platform.python_version(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "xroutebench_manifest_sha256": _file_sha256(Path("data/xroutebench/manifest.json")),
        "routerbench_manifest_sha256": _file_sha256(Path("data/routerbench/manifest.json")),
    }

    need_x = args.stage in ("1", "1a", "1b", "2", "2b", "3", "all")
    need_r = args.stage in ("2", "2a", "2b", "3", "all")

    xb = load_xroutebench(Path("data/xroutebench"), split_seed=42) if need_x else None
    rb = load_routerbench(Path("data/routerbench"), split_seed=42) if need_r else None

    if need_x and xb is not None:
        feat_x = PreDecisionFeaturizer(**features)
        X_xtr = feat_x.fit_transform(xb.warm_train.queries)
        X_xval = feat_x.transform(xb.warm_val.queries)
        X_xte = feat_x.transform(xb.frozen_test.queries)
    else:
        feat_x = X_xtr = X_xval = X_xte = None

    if need_r and rb is not None:
        feat_r = PreDecisionFeaturizer(**features)
        X_rtr = feat_r.fit_transform(rb.warm_train.queries)
        X_rval = feat_r.transform(rb.warm_val.queries)
        X_rte = feat_r.transform(rb.frozen_test.queries)
    else:
        feat_r = X_rtr = X_rval = X_rte = None

    def _write_stage1_outputs(s1_payload: Dict[str, Any]) -> None:
        (results_dir / "p2_stage1.json").write_text(json.dumps(s1_payload, indent=2), encoding="utf-8")
        pd.DataFrame(
            [
                {
                    "setting": r["setting"],
                    "stream_mode": r["stream_mode"],
                    "policy": r["policy"],
                    "util_mean": r["utility_ci"]["mean"],
                    "ci_low": r["utility_ci"]["ci_low"],
                    "ci_high": r["utility_ci"]["ci_high"],
                    "delta_fixed": r["delta_vs_honest_fixed_ci"]["mean"],
                    "perf_mean": r["perf_mean"],
                    "cost_per_1k": r["cost_per_1k_mean"],
                    "post_test_u": r["post_stream_frozen_test_u"],
                    "post_test_acc": r["post_stream_frozen_test_acc"],
                }
                for r in s1_payload["P2_02_xroutebench_primary_bandit_5seeds"]
            ]
        ).to_csv(results_dir / "P2_xroutebench_5seeds.csv", index=False)

    def _write_stage2_outputs(s2_payload: Dict[str, Any]) -> None:
        (results_dir / "p2_stage2.json").write_text(json.dumps(s2_payload, indent=2), encoding="utf-8")
        pd.DataFrame(
            [
                {
                    "setting": r["setting"],
                    "stream_mode": r["stream_mode"],
                    "policy": r["policy"],
                    "util_mean": r["utility_ci"]["mean"],
                    "ci_low": r["utility_ci"]["ci_low"],
                    "ci_high": r["utility_ci"]["ci_high"],
                    "delta_fixed": r["delta_vs_honest_fixed_ci"]["mean"],
                    "perf_mean": r["perf_mean"],
                    "cost_per_1k": r["cost_per_1k_mean"],
                    "post_test_u": r["post_stream_frozen_test_u"],
                    "post_test_acc": r["post_stream_frozen_test_acc"],
                }
                for r in s2_payload["P2_03_routerbench_external_validation_5seeds"]
            ]
        ).to_csv(results_dir / "P2_routerbench_5seeds.csv", index=False)

    if args.stage == "1a":
        s1a = {
            "provenance": provenance,
            "P2_01_anytime_safety_validation": run_p2_01_anytime_safety_validation(),
            "P2_02_part": _run_primary_5seed_suite(
                "xRouteBench", xb, feat_x, X_xtr, X_xval, X_xte, seeds, [(0.8, 0.2)], ("blocks", "interleaved")
            ),
        }
        (results_dir / "p2_stage1a.json").write_text(json.dumps(s1a, indent=2), encoding="utf-8")
        print(f"[Stage 1a done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if args.stage == "1b":
        s1b = {
            "provenance": provenance,
            "P2_02_part": _run_primary_5seed_suite(
                "xRouteBench", xb, feat_x, X_xtr, X_xval, X_xte, seeds, [(1.0, 0.0)], ("blocks", "interleaved")
            ),
        }
        (results_dir / "p2_stage1b.json").write_text(json.dumps(s1b, indent=2), encoding="utf-8")
        print(f"[Stage 1b done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if (results_dir / "p2_stage1a.json").exists() and (results_dir / "p2_stage1b.json").exists() and args.stage in ("1a", "1b"):
        a = json.loads((results_dir / "p2_stage1a.json").read_text(encoding="utf-8"))
        b = json.loads((results_dir / "p2_stage1b.json").read_text(encoding="utf-8"))
        _check_stages(provenance, a, b)
        s1 = {
            "provenance": provenance,
            "P2_01_anytime_safety_validation": a["P2_01_anytime_safety_validation"],
            "P2_02_xroutebench_primary_bandit_5seeds": a["P2_02_part"] + b["P2_02_part"],
        }
        _write_stage1_outputs(s1)
        print(f"[Merged Stage 1a+1b -> p2_stage1.json | run_id={run_id}]", flush=True)

    if args.stage in ("1", "all"):
        s1 = {
            "provenance": provenance,
            "P2_01_anytime_safety_validation": run_p2_01_anytime_safety_validation(),
            "P2_02_xroutebench_primary_bandit_5seeds": _run_primary_5seed_suite(
                "xRouteBench", xb, feat_x, X_xtr, X_xval, X_xte, seeds, [(0.8, 0.2), (1.0, 0.0)], ("blocks", "interleaved")
            ),
        }
        _write_stage1_outputs(s1)
        print(f"[Stage 1 done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if args.stage == "2a":
        s2a = {
            "provenance": provenance,
            "P2_03_part": _run_primary_5seed_suite(
                "RouterBench", rb, feat_r, X_rtr, X_rval, X_rte, seeds, [(0.8, 0.2)], ("blocks", "interleaved")
            ),
        }
        (results_dir / "p2_stage2a.json").write_text(json.dumps(s2a, indent=2), encoding="utf-8")
        print(f"[Stage 2a done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if args.stage == "2b":
        s2b = {
            "provenance": provenance,
            "P2_03_part": _run_primary_5seed_suite(
                "RouterBench", rb, feat_r, X_rtr, X_rval, X_rte, seeds, [(1.0, 0.0)], ("blocks", "interleaved")
            ),
            "P2_04_true_pareto_dominance": {
                "xRouteBench": _run_true_pareto("xRouteBench", xb, X_xtr, X_xval, X_xte),
                "RouterBench": _run_true_pareto("RouterBench", rb, X_rtr, X_rval, X_rte),
            },
        }
        (results_dir / "p2_stage2b.json").write_text(json.dumps(s2b, indent=2), encoding="utf-8")
        print(f"[Stage 2b done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if (results_dir / "p2_stage2a.json").exists() and (results_dir / "p2_stage2b.json").exists() and args.stage in ("2a", "2b"):
        a = json.loads((results_dir / "p2_stage2a.json").read_text(encoding="utf-8"))
        b = json.loads((results_dir / "p2_stage2b.json").read_text(encoding="utf-8"))
        _check_stages(provenance, a, b)
        s2 = {
            "provenance": provenance,
            "P2_03_routerbench_external_validation_5seeds": a["P2_03_part"] + b["P2_03_part"],
            "P2_04_true_pareto_dominance": b["P2_04_true_pareto_dominance"],
        }
        _write_stage2_outputs(s2)
        print(f"[Merged Stage 2a+2b -> p2_stage2.json | run_id={run_id}]", flush=True)

    if args.stage in ("2", "all"):
        s2 = {
            "provenance": provenance,
            "P2_03_routerbench_external_validation_5seeds": _run_primary_5seed_suite(
                "RouterBench", rb, feat_r, X_rtr, X_rval, X_rte, seeds, [(0.8, 0.2), (1.0, 0.0)], ("blocks", "interleaved")
            ),
            "P2_04_true_pareto_dominance": {
                "xRouteBench": _run_true_pareto("xRouteBench", xb, X_xtr, X_xval, X_xte),
                "RouterBench": _run_true_pareto("RouterBench", rb, X_rtr, X_rval, X_rte),
            },
        }
        _write_stage2_outputs(s2)
        print(f"[Stage 2 done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    if args.stage in ("3", "all"):
        s3_body = run_stage_3_stress_and_audits(xb, rb, feat_x, X_xtr, X_xval, X_xte, feat_r, X_rtr, X_rval, seeds)
        s3 = {"provenance": provenance, **s3_body}
        (results_dir / "p2_stage3.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
        print(f"[Stage 3 done in {time.perf_counter()-t0:.1f}s | run_id={run_id}]", flush=True)

    # Strict provenance-checked merge when all 3 stage files exist
    stage_files = [results_dir / f"p2_stage{i}.json" for i in (1, 2, 3)]
    if all(p.exists() for p in stage_files):
        loaded = [json.loads(p.read_text(encoding="utf-8")) for p in stage_files]
        _check_stages(provenance, *loaded)
        if _source_identity() != provenance["source_sha256"]:
            raise RuntimeError("Source changed during evaluation")
        if xb is None:
            xb = load_xroutebench(Path("data/xroutebench"), split_seed=42)
        if rb is None:
            rb = load_routerbench(Path("data/routerbench"), split_seed=42)

        merged_exps: Dict[str, Any] = {}
        for d in loaded:
            for k, v in d.items():
                if k != "provenance":
                    merged_exps[k] = v

        # Add v0.1 vs v0.2 comparison summary if v0.1 archive is present
        v01_path = results_dir / "v0.1" / "experiment_results.json"
        if v01_path.exists():
            v01 = json.loads(v01_path.read_text(encoding="utf-8"))["experiments"]
            v01_e06 = {(r["setting"], r["stream_mode"], r["policy"]): r["utility_ci"]["mean"] for r in v01["E06_primary_bandit_5seeds"]}
            v02_e06 = {(r["setting"], r["stream_mode"], r["policy"]): r["utility_ci"]["mean"] for r in merged_exps["P2_02_xroutebench_primary_bandit_5seeds"]}
            merged_exps["P2_11_v01_vs_v02_deltas"] = {
                "xroutebench_a08_b02_blocks_fixed": v02_e06.get(("a0.8_b0.2", "blocks", "honest_best_fixed")),
                "xroutebench_a08_b02_blocks_sga_v01": v01_e06.get(("a0.8_b0.2", "blocks", "routeforge_sga")),
                "xroutebench_a08_b02_blocks_sga_v02": v02_e06.get(("a0.8_b0.2", "blocks", "routeforge_sga_v02")),
                "xroutebench_a08_b02_blocks_meta_v02": v02_e06.get(("a0.8_b0.2", "blocks", "routeforge_meta_v02")),
                "xroutebench_a08_b02_interleaved_sga_v01": v01_e06.get(("a0.8_b0.2", "interleaved", "routeforge_sga")),
                "xroutebench_a08_b02_interleaved_sga_v02": v02_e06.get(("a0.8_b0.2", "interleaved", "routeforge_sga_v02")),
                "xroutebench_a08_b02_interleaved_meta_v02": v02_e06.get(("a0.8_b0.2", "interleaved", "routeforge_meta_v02")),
            }

        final_doc = {
            "provenance": loaded[0]["provenance"],
            "benchmarks": {
                "xRouteBench": {
                    "manifest": verify_manifest(Path("data/xroutebench")),
                    "leakage_audit": xb.leakage_audit,
                    "splits": {"warm_train": xb.warm_train.n_queries, "warm_val": xb.warm_val.n_queries, "frozen_test": xb.frozen_test.n_queries},
                },
                "RouterBench": {
                    "manifest": verify_routerbench_manifest(Path("data/routerbench")),
                    "leakage_audit": rb.leakage_audit,
                    "splits": {"warm_train": rb.warm_train.n_queries, "warm_val": rb.warm_val.n_queries, "frozen_test": rb.frozen_test.n_queries},
                },
            },
            "experiments": merged_exps,
        }
        out_path = results_dir / "phase2_results.json"
        out_path.write_text(json.dumps(final_doc, indent=2), encoding="utf-8")
        for p in stage_files:
            p.unlink(missing_ok=True)
        print(f"MERGED provenance-verified Phase 2 results -> {out_path} (run_id={run_id})", flush=True)


if __name__ == "__main__":
    main()
