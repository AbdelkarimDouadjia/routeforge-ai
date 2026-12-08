"""Reproducible end-to-end RouteForge AI experiment runner (E01–E16).

Executes the frozen protocol defined in docs/EXPERIMENT_PROTOCOL.md on real
ulab-ai/xRouteBench data with strict anti-leakage controls, multi-seed Student-t
and paired bootstrap 95% CIs, and writes machine-readable JSON/CSV artifacts to results/.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd

from routeforge.benchmarks.vllm_sr_harness import (
    ArmPriorSpec,
    BenchmarkManifest,
    DecisionModelEvalHarness,
    EvalCase,
)
from routeforge.data.xroutebench import XRouteBenchBundle, load_xroutebench, verify_manifest
from routeforge.evaluation.metrics import (
    calibration_metrics,
    compute_utility,
    off_policy_sndr,
    online_economics_summary,
    paired_bootstrap_ci,
    risk_coverage_curve,
    student_t_ci,
)
from routeforge.features.extractor import PreDecisionFeaturizer
from routeforge.learning.stream_runner import StreamConfig, run_prequential_stream
from routeforge.policies.baselines import (
    DiscountedLinUCBPolicy,
    DiscountedTrackerPolicy,
    FixedModelPolicy,
    LightGBMRewardCostPolicy,
    RewardRegressionKNNPolicy,
    UniformRandomPolicy,
    WinnerKNNPolicy,
)
from routeforge.policies.routeforge_sga import RouteForgeSGAPolicy


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "uncommitted"


def _eval_static_policy(policy, ds, X, registry, alpha, beta, cost_scale):
    if isinstance(policy, LightGBMRewardCostPolicy):
        Q_hat, C_hat = policy.predict_batch(X, ds.queries, registry)
        U_hat = alpha * Q_hat - beta * (C_hat / cost_scale)
        chosen = np.argmax(U_hat, axis=1)
        idx = np.arange(ds.n_queries)
        perf = ds.performance[idx, chosen]
        cost = ds.cost[idx, chosen]
        util = compute_utility(perf, cost, alpha, beta, cost_scale)
        return {
            "chosen": chosen,
            "perf": perf,
            "cost": cost,
            "util": util,
            "pred_q": Q_hat[idx, chosen],
            "unc": np.zeros(ds.n_queries, dtype=np.float64),
        }
    elig = list(range(ds.n_models))
    chosen = np.zeros(ds.n_queries, dtype=int)
    pred_q = np.zeros(ds.n_queries, dtype=np.float64)
    unc = np.zeros(ds.n_queries, dtype=np.float64)
    for i in range(ds.n_queries):
        est_in = max(1.0, len(ds.queries[i]) / 3.6)
        dec = policy.select(X[i], elig, registry, allow_explore=False, est_input_tokens=est_in)
        chosen[i] = dec.model_index
        pred_q[i] = dec.predicted_quality.get(dec.model_name, 0.5)
        unc[i] = dec.uncertainty.get(dec.model_name, 0.0)
    idx = np.arange(ds.n_queries)
    perf = ds.performance[idx, chosen]
    cost = ds.cost[idx, chosen]
    util = compute_utility(perf, cost, alpha, beta, cost_scale)
    return {
        "chosen": chosen,
        "perf": perf,
        "cost": cost,
        "util": util,
        "pred_q": pred_q,
        "unc": unc,
    }


def _fit(pol, X_wtr, bundle: XRouteBenchBundle, X_wval):
    pol.fit_warm_start(
        X_wtr,
        bundle.warm_train.performance,
        bundle.warm_train.input_tokens,
        bundle.warm_train.output_tokens,
        bundle.warm_train.cost,
        bundle.registry,
        X_val=X_wval,
        perf_val=bundle.warm_val.performance,
        costs_val=bundle.warm_val.cost,
        raw_model_order=bundle.warm_train.raw_model_order,
    )
    return pol


def run_all_experiments(
    data_root: Path = Path("data/xroutebench"),
    results_dir: Path = Path("results"),
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    phase: str = "all",
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "experiment_results.json"
    if out_json.exists() and phase != "all":
        report = json.loads(out_json.read_text())
    else:
        report = {
            "meta": {
                "protocol_version": "v1.0-frozen",
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "git_rev": _git_rev(),
                "seeds": list(seeds),
                "dataset": "ulab-ai/xRouteBench",
            },
            "experiments": {},
        }

    bundle = load_xroutebench(data_root, split_seed=42)
    feat = PreDecisionFeaturizer(n_svd=48, max_features=8000, random_state=42)
    X_wtr = feat.fit_transform(bundle.warm_train.queries)
    X_wval = feat.transform(bundle.warm_val.queries)
    X_test = feat.transform(bundle.frozen_test.queries)
    mnames = bundle.warm_train.model_names
    cscale = bundle.cost_scale_warm_p95

    stream_cache = {}
    for mode in ("blocks", "interleaved"):
        for s in seeds:
            st, bnds = bundle.build_stream(mode=mode, seed=s)
            stream_cache[(mode, s)] = (st, bnds, feat.transform(st.queries))

    run_1a = phase in ("all", "1", "1a")
    run_1b = phase in ("all", "1", "1b")
    run_2a = phase in ("all", "2", "2a")
    run_2b = phase in ("all", "2", "2b")
    saved_sga_runs: Dict[str, Any] = {}
    stage_out: Dict[str, Any] = {}

    if run_1a:
        print("[E01] Dataset integrity & leakage audit...", flush=True)
        manifest_check = verify_manifest(data_root)
        stage_out["E01_integrity"] = {
            "manifest": manifest_check,
            "leakage_audit": bundle.leakage_audit,
            "splits": {
                "warm_train": bundle.warm_train.n_queries,
                "warm_val": bundle.warm_val.n_queries,
                "stream_total": sum(d.n_queries for d in bundle.stream_phases.values()),
                "stream_phases": {k: v.n_queries for k, v in bundle.stream_phases.items()},
                "frozen_test": bundle.frozen_test.n_queries,
            },
            "cost_scale_warm_p95_usd": round(bundle.cost_scale_warm_p95, 8),
        }

        print("[E02] Model specialization, tie rates (Issue #210), & oracle gap...", flush=True)
        spec_rows = []
        for label, ds in [
            ("warm_train", bundle.warm_train),
            ("warm_val", bundle.warm_val),
            ("P0_generic_stream", bundle.stream_phases["P0_generic"]),
            ("P1_memory_stream", bundle.stream_phases["P1_memory"]),
            ("P2_timeseries_stream", bundle.stream_phases["P2_timeseries"]),
            ("P3_multimodal_stream", bundle.stream_phases["P3_multimodal"]),
            ("frozen_test_all", bundle.frozen_test),
        ]:
            pmax = ds.performance.max(axis=1, keepdims=True)
            ties = (np.isclose(ds.performance, pmax, atol=1e-12)).sum(axis=1)
            m_means = ds.performance.mean(axis=0)
            best_i = int(np.argmax(m_means))
            spec_rows.append(
                {
                    "split": label,
                    "n_queries": ds.n_queries,
                    "tie_rate": round(float((ties > 1).mean()), 4),
                    "all_zero_rate": round(float((ds.performance.max(axis=1) == 0).mean()), 4),
                    "all_one_rate": round(float((ds.performance.min(axis=1) == 1).mean()), 4),
                    "best_model": ds.model_names[best_i],
                    "best_model_acc": round(float(m_means[best_i]), 4),
                    "oracle_acc": round(float(ds.performance.max(axis=1).mean()), 4),
                    "oracle_gap": round(float(ds.performance.max(axis=1).mean() - m_means[best_i]), 4),
                }
            )
        stage_out["E02_specialization_and_ties"] = spec_rows

        print("[Prep] Fitting decoupled LightGBM on warm_train ONLY...", flush=True)
        lgbm_shared = _fit(LightGBMRewardCostPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale), X_wtr, bundle, X_wval)

        print("[E03] Winner-label tie bias vs tie-free predictors on warm_val & frozen_test...", flush=True)
        e03_rows = []
        for alpha, beta in [(1.0, 0.0), (0.8, 0.2)]:
            pols = [
                FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale),
                WinnerKNNPolicy(mnames, n_neighbors=15, tie_rule="repo", incremental=False, alpha=alpha, beta=beta, cost_scale=cscale),
                WinnerKNNPolicy(mnames, n_neighbors=15, tie_rule="cheapest", incremental=False, alpha=alpha, beta=beta, cost_scale=cscale),
                RewardRegressionKNNPolicy(mnames, n_neighbors=15, incremental=False, alpha=alpha, beta=beta, cost_scale=cscale),
                lgbm_shared,
                RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, variant_name="routeforge_sga_offline"),
            ]
            test_base = None
            for p in pols:
                if p is not lgbm_shared:
                    _fit(p, X_wtr, bundle, X_wval)
                rv = _eval_static_policy(p, bundle.warm_val, X_wval, bundle.registry, alpha, beta, cscale)
                rt = _eval_static_policy(p, bundle.frozen_test, X_test, bundle.registry, alpha, beta, cscale)
                if p.name == "honest_best_fixed":
                    test_base = rt["util"]
                ci_t = paired_bootstrap_ci(rt["util"], test_base, n_boot=1000, seed=42)
                e03_rows.append(
                    {
                        "setting": f"a{alpha}_b{beta}",
                        "policy": p.name,
                        "val_util": round(float(rv["util"].mean()), 5),
                        "val_perf": round(float(rv["perf"].mean()), 5),
                        "val_cost_per_1k": round(float(rv["cost"].mean() * 1000), 5),
                        "test_util": round(float(rt["util"].mean()), 5),
                        "test_perf": round(float(rt["perf"].mean()), 5),
                        "test_cost_per_1k": round(float(rt["cost"].mean() * 1000), 5),
                        "test_delta_vs_fixed": ci_t.to_dict(),
                    }
                )
        stage_out["E03_tie_bias_and_offline"] = e03_rows

        print("[E04] Offline cost-quality Pareto sweep on frozen_test...", flush=True)
        e04_rows = []
        for beta in [0.0, 0.1, 0.2, 0.4, 0.6]:
            alpha = round(1.0 - beta, 2)
            for p in [
                FixedModelPolicy(mnames, "cheapest", alpha, beta, cscale),
                FixedModelPolicy(mnames, "most_expensive", alpha, beta, cscale),
                FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale),
                WinnerKNNPolicy(mnames, tie_rule="repo", incremental=False, alpha=alpha, beta=beta, cost_scale=cscale),
                lgbm_shared,
                RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, variant_name="routeforge_sga_offline"),
            ]:
                if p is not lgbm_shared:
                    _fit(p, X_wtr, bundle, X_wval)
                rt = _eval_static_policy(p, bundle.frozen_test, X_test, bundle.registry, alpha, beta, cscale)
                e04_rows.append(
                    {
                        "alpha": alpha,
                        "beta": beta,
                        "policy": p.name,
                        "test_perf": round(float(rt["perf"].mean()), 5),
                        "test_cost_per_1k": round(float(rt["cost"].mean() * 1000), 5),
                        "test_util": round(float(rt["util"].mean()), 5),
                    }
                )
        stage_out["E04_pareto_frontier"] = e04_rows

        print("[E05] Full-information drift reproduction (PR #209 comparison, 3 seeds)...", flush=True)
        e05_rows = []
        for alpha, beta in [(1.0, 0.0), (0.8, 0.2)]:
            for mode in ("blocks", "interleaved"):
                per_pol: Dict[str, List[Dict[str, float]]] = {}
                for s in seeds[:3]:
                    st, _, X_st = stream_cache[(mode, s)]
                    pols = [
                        FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale, seed=s),
                        WinnerKNNPolicy(mnames, tie_rule="repo", incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        WinnerKNNPolicy(mnames, tie_rule="cheapest", incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        RewardRegressionKNNPolicy(mnames, incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        DiscountedTrackerPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        DiscountedLinUCBPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                    ]
                    cfg = StreamConfig(feedback_mode="full_info", feedback_rate=1.0, seed=s)
                    for p in pols:
                        _fit(p, X_wtr, bundle, X_wval)
                        res = run_prequential_stream(p, st, X_st, bundle.registry, alpha, beta, cscale, cfg)
                        per_pol.setdefault(p.name, []).append(
                            {"util": float(res.realized_utility.mean()), "perf": float(res.realized_perf.mean()), "cost_1k": float(res.realized_cost.mean() * 1000)}
                        )
                for pname, vals in per_pol.items():
                    e05_rows.append(
                        {
                            "setting": f"a{alpha}_b{beta}",
                            "stream_mode": mode,
                            "policy": pname,
                            "utility_ci": student_t_ci([v["util"] for v in vals]).to_dict(),
                            "perf_mean": round(float(np.mean([v["perf"] for v in vals])), 5),
                            "cost_per_1k_mean": round(float(np.mean([v["cost_1k"] for v in vals])), 5),
                        }
                    )
        stage_out["E05_full_info_drift"] = e05_rows
        (results_dir / "stage_1a.json").write_text(json.dumps(stage_out, indent=2))
        print(f"[Stage 1a done in {time.perf_counter()-t_start:.1f}s]", flush=True)

    if run_1b:
        print("[E06] PRIMARY: Realistic selected-action bandit feedback (5 seeds)...", flush=True)
        e06_rows = []
        for alpha, beta in [(1.0, 0.0), (0.8, 0.2)]:
            for mode in ("blocks", "interleaved"):
                per_pol: Dict[str, List[Dict[str, Any]]] = {}
                for s in seeds:
                    st, _, X_st = stream_cache[(mode, s)]
                    pols = [
                        FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale, seed=s),
                        FixedModelPolicy(mnames, "cheapest", alpha, beta, cscale, seed=s),
                        UniformRandomPolicy(mnames, alpha, beta, cscale, seed=s),
                        WinnerKNNPolicy(mnames, tie_rule="repo", incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        WinnerKNNPolicy(mnames, tie_rule="cheapest", incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        RewardRegressionKNNPolicy(mnames, incremental=True, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        DiscountedTrackerPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        DiscountedLinUCBPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                        RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=s),
                    ]
                    cfg = StreamConfig(feedback_mode="bandit", feedback_rate=1.0, seed=s)
                    fixed_u_arr = None
                    for p in pols:
                        _fit(p, X_wtr, bundle, X_wval)
                        res = run_prequential_stream(p, st, X_st, bundle.registry, alpha, beta, cscale, cfg)
                        if p.name == "honest_best_fixed":
                            fixed_u_arr = res.realized_utility
                        per_pol.setdefault(p.name, []).append(
                            {
                                "util": float(res.realized_utility.mean()),
                                "perf": float(res.realized_perf.mean()),
                                "cost_1k": float(res.realized_cost.mean() * 1000),
                                "lat_s": float(res.realized_latency.mean()),
                                "delta_fixed": float((res.realized_utility - fixed_u_arr).mean()),
                                "mode_counts": res.diagnostics.get("mode_counts"),
                            }
                        )
                        if s == seeds[0] and p.name in ("routeforge_sga", "honest_best_fixed", "discounted_linucb"):
                            saved_sga_runs[f"a{alpha}_b{beta}_{mode}_{p.name}"] = (p, res, st, X_st)
                st0, _, _ = stream_cache[(mode, seeds[0])]
                U0 = compute_utility(st0.performance, st0.cost, alpha, beta, cscale)
                oracle_u = float(U0.max(axis=1).mean())
                hindsight_u = float(U0.mean(axis=0).max())
                dom_u = sum(
                    float(U0[np.array([sc == x for x in st0.scenarios])].mean(axis=0).max()) * sum(sc == x for x in st0.scenarios)
                    for sc in set(st0.scenarios)
                ) / st0.n_queries

                for pname, vals in per_pol.items():
                    e06_rows.append(
                        {
                            "setting": f"a{alpha}_b{beta}",
                            "stream_mode": mode,
                            "policy": pname,
                            "utility_ci": student_t_ci([v["util"] for v in vals]).to_dict(),
                            "delta_vs_honest_fixed_ci": student_t_ci([v["delta_fixed"] for v in vals]).to_dict(),
                            "perf_mean": round(float(np.mean([v["perf"] for v in vals])), 5),
                            "cost_per_1k_mean": round(float(np.mean([v["cost_1k"] for v in vals])), 5),
                            "latency_mean_s": round(float(np.mean([v["lat_s"] for v in vals])), 3),
                            "oracle_ref": round(oracle_u, 5),
                            "domain_oracle_ref": round(dom_u, 5),
                            "hindsight_fixed_ref": round(hindsight_u, 5),
                            "sample_mode_counts": vals[0]["mode_counts"],
                        }
                    )
        stage_out["E06_primary_bandit_5seeds"] = e06_rows
        pd.DataFrame(
            [
                {
                    "setting": r["setting"],
                    "stream_mode": r["stream_mode"],
                    "policy": r["policy"],
                    "util_mean": r["utility_ci"]["mean"],
                    "util_ci_low": r["utility_ci"]["ci_low"],
                    "util_ci_high": r["utility_ci"]["ci_high"],
                    "delta_vs_fixed": r["delta_vs_honest_fixed_ci"]["mean"],
                    "perf_mean": r["perf_mean"],
                    "cost_per_1k_usd": r["cost_per_1k_mean"],
                    "latency_s": r["latency_mean_s"],
                }
                for r in e06_rows
            ]
        ).to_csv(results_dir / "E06_primary_bandit_5seeds.csv", index=False)
        (results_dir / "stage_1b.json").write_text(json.dumps({"E06_primary_bandit_5seeds": e06_rows}, indent=2))
        print(f"[Stage 1b done in {time.perf_counter()-t_start:.1f}s]", flush=True)

    if run_2a:
        s2a: Dict[str, Any] = {}
        print("[E07] Sparse feedback regime (10%, 25%, 50%, 100%, 3 seeds)...", flush=True)
        e07_rows = []
        for fb_rate in (1.0, 0.50, 0.25, 0.10):
            for pol_cls, pname in [
                (DiscountedTrackerPolicy, "discounted_tracker"),
                (DiscountedLinUCBPolicy, "discounted_linucb"),
                (RouteForgeSGAPolicy, "routeforge_sga"),
            ]:
                utils, perfs, costs_1k = [], [], []
                for s in seeds[:3]:
                    st, _, X_st = stream_cache[("blocks", s)]
                    pol = pol_cls(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s)
                    _fit(pol, X_wtr, bundle, X_wval)
                    res = run_prequential_stream(
                        pol, st, X_st, bundle.registry, 0.8, 0.2, cscale, StreamConfig("bandit", feedback_rate=fb_rate, seed=s)
                    )
                    utils.append(float(res.realized_utility.mean()))
                    perfs.append(float(res.realized_perf.mean()))
                    costs_1k.append(float(res.realized_cost.mean() * 1000))
                e07_rows.append(
                    {
                        "feedback_rate": fb_rate,
                        "policy": pname,
                        "utility_ci": student_t_ci(utils).to_dict(),
                        "perf_mean": round(float(np.mean(perfs)), 5),
                        "cost_per_1k_mean": round(float(np.mean(costs_1k)), 5),
                    }
                )
        s2a["E07_sparse_feedback"] = e07_rows

        print("[E08] Delayed feedback (0, 50, 200, 500 requests, 3 seeds)...", flush=True)
        e08_rows = []
        for delay in (0, 50, 200, 500):
            for pol_cls, pname in [(DiscountedLinUCBPolicy, "discounted_linucb"), (RouteForgeSGAPolicy, "routeforge_sga")]:
                utils, perfs = [], []
                for s in seeds[:3]:
                    st, _, X_st = stream_cache[("interleaved", s)]
                    pol = pol_cls(mnames, alpha=1.0, beta=0.0, cost_scale=cscale, seed=s)
                    _fit(pol, X_wtr, bundle, X_wval)
                    res = run_prequential_stream(
                        pol, st, X_st, bundle.registry, 1.0, 0.0, cscale, StreamConfig("bandit", feedback_delay=delay, seed=s)
                    )
                    utils.append(float(res.realized_utility.mean()))
                    perfs.append(float(res.realized_perf.mean()))
                e08_rows.append(
                    {"delay_requests": delay, "policy": pname, "utility_ci": student_t_ci(utils).to_dict(), "perf_mean": round(float(np.mean(perfs)), 5)}
                )
        s2a["E08_delayed_feedback"] = e08_rows

        print("[E09] Noisy & adversarial poisoned feedback robustness (3 seeds)...", flush=True)
        e09_rows = []
        for scenario_name, cfg_kwargs in [
            ("noisy_15pct", {"noise_rate": 0.15}),
            ("poison_attack_steps_1200_1700", {"poison_start": 1200, "poison_end": 1700, "poison_rate": 0.90}),
        ]:
            for label, mk in [
                ("discounted_linucb", lambda s: DiscountedLinUCBPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cscale, seed=s)),
                ("routeforge_sga_no_poison_filter", lambda s: RouteForgeSGAPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cscale, seed=s, enable_poison_filter=False, enable_forge_guard=False, variant_name="sga_unprotected")),
                ("routeforge_sga_protected", lambda s: RouteForgeSGAPolicy(mnames, alpha=1.0, beta=0.0, cost_scale=cscale, seed=s, enable_poison_filter=True, enable_forge_guard=True)),
            ]:
                utils, quar = [], []
                for s in seeds[:3]:
                    st, _, X_st = stream_cache[("interleaved", s)]
                    pol = _fit(mk(s), X_wtr, bundle, X_wval)
                    res = run_prequential_stream(pol, st, X_st, bundle.registry, 1.0, 0.0, cscale, StreamConfig("bandit", seed=s, **cfg_kwargs))
                    utils.append(float(res.realized_utility.mean()))
                    quar.append(int(res.diagnostics.get("n_quarantined", 0)))
                e09_rows.append(
                    {
                        "scenario": scenario_name,
                        "policy": label,
                        "utility_ci": student_t_ci(utils).to_dict(),
                        "mean_quarantined": round(float(np.mean(quar)), 1),
                    }
                )
        s2a["E09_noise_and_poisoning"] = e09_rows

        print("[E10] Dynamic price shift (3x-4x hike) & provider outage (3 seeds)...", flush=True)
        e10_rows = []
        price_cfg = lambda s: StreamConfig(
            feedback_mode="bandit",
            price_shift_step=1500,
            price_shift_multipliers={"gpt-oss-120b": 4.0, "cogito-v2-1-671b": 3.0, "llama-4-maverick": 3.0},
            seed=s,
        )
        outage_cfg = lambda s: StreamConfig(
            feedback_mode="bandit",
            outage_step_range=(1500, 2700),
            outage_models=("gpt-oss-120b", "cogito-v2-1-671b"),
            seed=s,
        )
        for sc_name, mk_cfg in [("price_hike_3x_4x_step1500", price_cfg), ("top2_model_outage_1500_2700", outage_cfg)]:
            for label, mk in [
                ("honest_best_fixed", lambda s: FixedModelPolicy(mnames, "honest_best_fixed", 0.8, 0.2, cscale, seed=s)),
                ("linucb_coupled_scalar", lambda s: DiscountedLinUCBPolicy(mnames, coupled_reward=True, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s)),
                ("routeforge_sga_coupled", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s, enable_decoupled_cost=False, variant_name="sga_coupled")),
                ("routeforge_sga_decoupled", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s, enable_decoupled_cost=True)),
            ]:
                post_u, full_u, full_c, viols = [], [], [], []
                for s in seeds[:3]:
                    st, _, X_st = stream_cache[("interleaved", s)]
                    pol = _fit(mk(s), X_wtr, bundle, X_wval)
                    res = run_prequential_stream(pol, st, X_st, bundle.registry, 0.8, 0.2, cscale, mk_cfg(s))
                    full_u.append(float(res.realized_utility.mean()))
                    post_u.append(float(res.realized_utility[1500:].mean()))
                    full_c.append(float(res.realized_cost[1500:].mean() * 1000))
                    viols.append(int(res.n_eligibility_violations))
                e10_rows.append(
                    {
                        "scenario": sc_name,
                        "policy": label,
                        "full_stream_utility_ci": student_t_ci(full_u).to_dict(),
                        "post_event_utility_ci": student_t_ci(post_u).to_dict(),
                        "post_event_cost_per_1k": round(float(np.mean(full_c)), 5),
                        "total_eligibility_violations": sum(viols),
                    }
                )
        s2a["E10_price_shift_and_outage"] = e10_rows

        print("[E11] New-model cold-start onboarding at step 1200 (3 seeds)...", flush=True)
        e11_rows = []
        cold_models = ("llama-4-maverick", "gpt-oss-120b")
        cold_idx = {mnames.index(m) for m in cold_models}
        for label, mk in [
            ("honest_best_fixed_pre_onboard", lambda s: FixedModelPolicy(mnames, "honest_best_fixed", 0.8, 0.2, cscale, seed=s)),
            ("discounted_tracker", lambda s: DiscountedTrackerPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s)),
            ("routeforge_sga", lambda s: RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s)),
        ]:
            pre_u, post_u, adoption = [], [], []
            for s in seeds[:3]:
                st, _, X_st = stream_cache[("blocks", s)]
                pol = mk(s)
                p_w = bundle.warm_train.performance.copy()
                pv_w = bundle.warm_val.performance.copy()
                for ci in cold_idx:
                    p_w[:, ci] = 0.50
                    pv_w[:, ci] = 0.0
                pol.fit_warm_start(
                    X_wtr, p_w, bundle.warm_train.input_tokens, bundle.warm_train.output_tokens,
                    bundle.warm_train.cost, bundle.registry, X_val=X_wval, perf_val=pv_w, costs_val=bundle.warm_val.cost,
                )
                cfg = StreamConfig("bandit", cold_start_step=1200, cold_start_models=cold_models, seed=s)
                res = run_prequential_stream(pol, st, X_st, bundle.registry, 0.8, 0.2, cscale, cfg)
                assert not any(c in cold_idx for c in res.chosen_indices[:1200]), "Cold model picked before onboarding!"
                pre_u.append(float(res.realized_utility[:1200].mean()))
                post_u.append(float(res.realized_utility[1200:].mean()))
                adoption.append(float(np.mean([c in cold_idx for c in res.chosen_indices[1200:]])))
            e11_rows.append(
                {
                    "policy": label,
                    "pre_onboard_utility": round(float(np.mean(pre_u)), 5),
                    "post_onboard_utility_ci": student_t_ci(post_u).to_dict(),
                    "post_onboard_new_model_share": round(float(np.mean(adoption)), 4),
                }
            )
        s2a["E11_cold_start_onboarding"] = e11_rows

        print("[E12] Uncertainty calibration & selective abstention risk-coverage on frozen_test...", flush=True)
        sga_cal = _fit(RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=42), X_wtr, bundle, X_wval)
        ev_sga = _eval_static_policy(sga_cal, bundle.frozen_test, X_test, bundle.registry, 0.8, 0.2, cscale)
        q_fixed = _fit(FixedModelPolicy(mnames, "honest_best_fixed", 1.0, 0.0, cscale, seed=42), X_wtr, bundle, X_wval)
        ev_fb = _eval_static_policy(q_fixed, bundle.frozen_test, X_test, bundle.registry, 1.0, 0.0, cscale)
        s2a["E12_calibration_and_abstention"] = {
            "calibration": calibration_metrics(ev_sga["pred_q"], ev_sga["perf"], n_bins=10),
            "risk_coverage": risk_coverage_curve(ev_sga["unc"], ev_sga["perf"], ev_fb["perf"]),
        }
        (results_dir / "stage_2a.json").write_text(json.dumps(s2a, indent=2))
        print(f"[Stage 2a done in {time.perf_counter()-t_start:.1f}s]", flush=True)

    if run_2b:
        s2b: Dict[str, Any] = {}
        if not saved_sga_runs:
            print("[Stage 2b Prep] Rebuilding seed-0 interleaved reference runs for E14/E16...", flush=True)
            st0, _, X_st0 = stream_cache[("interleaved", seeds[0])]
            for alpha, beta in [(1.0, 0.0), (0.8, 0.2)]:
                for p in [
                    FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale, seed=seeds[0]),
                    DiscountedLinUCBPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=seeds[0]),
                    RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=seeds[0]),
                ]:
                    _fit(p, X_wtr, bundle, X_wval)
                    res = run_prequential_stream(p, st0, X_st0, bundle.registry, alpha, beta, cscale, StreamConfig("bandit", seed=seeds[0]))
                    saved_sga_runs[f"a{alpha}_b{beta}_interleaved_{p.name}"] = (p, res, st0, X_st0)

        print("[E13] Full ablation study (5 seeds, blocks & interleaved, bandit)...", flush=True)
        e13_rows = []
        ablation_specs = [
            ("RouteForge-SGA (Full)", dict(enable_hierarchical_shrinkage=True, enable_forge_guard=True, enable_decoupled_cost=True)),
            ("Ablation: No ForgeGuard", dict(enable_hierarchical_shrinkage=True, enable_forge_guard=False, enable_decoupled_cost=True)),
            ("Ablation: No Hierarchical Shrinkage", dict(enable_hierarchical_shrinkage=False, enable_forge_guard=True, enable_decoupled_cost=True)),
            ("Ablation: Coupled Scalar Cost", dict(enable_hierarchical_shrinkage=True, enable_forge_guard=True, enable_decoupled_cost=False)),
            ("Ablation: Static (No Online Updates)", dict(enable_hierarchical_shrinkage=True, enable_forge_guard=False, enable_decoupled_cost=True)),
        ]
        for mode in ("blocks", "interleaved"):
            for label, kwargs in ablation_specs:
                utils, costs_1k = [], []
                for s in seeds:
                    st, _, X_st = stream_cache[(mode, s)]
                    pol = _fit(RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=s, **kwargs), X_wtr, bundle, X_wval)
                    fb = "none" if "Static" in label else "bandit"
                    res = run_prequential_stream(pol, st, X_st, bundle.registry, 0.8, 0.2, cscale, StreamConfig(fb, seed=s))
                    utils.append(float(res.realized_utility.mean()))
                    costs_1k.append(float(res.realized_cost.mean() * 1000))
                e13_rows.append(
                    {
                        "stream_mode": mode,
                        "variant": label,
                        "utility_ci": student_t_ci(utils).to_dict(),
                        "cost_per_1k_mean": round(float(np.mean(costs_1k)), 5),
                    }
                )
        s2b["E13_ablations"] = e13_rows
        pd.DataFrame(
            [
                {
                    "stream_mode": r["stream_mode"],
                    "variant": r["variant"],
                    "util_mean": r["utility_ci"]["mean"],
                    "util_ci_low": r["utility_ci"]["ci_low"],
                    "util_ci_high": r["utility_ci"]["ci_high"],
                    "cost_per_1k_usd": r["cost_per_1k_mean"],
                }
                for r in e13_rows
            ]
        ).to_csv(results_dir / "E13_ablations_5seeds.csv", index=False)

        print("[E14] Online total economics & break-even analysis (SA-BEP / SA-CR)...", flush=True)
        _, res_sga_q, st_q, _ = saved_sga_runs["a1.0_b0.0_interleaved_routeforge_sga"]
        _, res_fix_q, _, _ = saved_sga_runs["a1.0_b0.0_interleaved_honest_best_fixed"]
        upfront_warm_usd = float(bundle.warm_train.cost.sum())
        e14_rows = []
        for judge_cost in (0.0002, 0.001, 0.005):
            for fb_frac in (1.0, 0.25, 0.10):
                n_fb = int(round(st_q.n_queries * fb_frac))
                econ = online_economics_summary(
                    router_costs=res_sga_q.realized_cost,
                    baseline_costs=res_fix_q.realized_cost,
                    router_perf=res_sga_q.realized_perf,
                    baseline_perf=res_fix_q.realized_perf,
                    n_feedback_queries=n_fb,
                    judge_cost_per_feedback_usd=judge_cost,
                    upfront_warm_supervision_usd=upfront_warm_usd,
                )
                econ["feedback_rate_assumed"] = fb_frac
                e14_rows.append(econ)
        s2b["E14_online_economics"] = {
            "warm_train_dense_supervision_usd": round(upfront_warm_usd, 4),
            "scenarios": e14_rows,
        }

        print("[E15] Router-only CPU latency & update throughput benchmark...", flush=True)
        sga_lat = _fit(RouteForgeSGAPolicy(mnames, alpha=0.8, beta=0.2, cost_scale=cscale, seed=42), X_wtr, bundle, X_wval)
        elig_all = list(range(len(mnames)))
        feat_ms, route_ms, upd_ms = [], [], []
        for i in range(500):
            q = bundle.frozen_test.queries[i]
            t0 = time.perf_counter()
            xi = feat.transform_one(q)
            t1 = time.perf_counter()
            dec = sga_lat.select(xi, elig_all, bundle.registry, allow_explore=True, est_input_tokens=max(1.0, len(q) / 3.6))
            t2 = time.perf_counter()
            sga_lat.observe_bandit(
                xi, dec.model_index, float(bundle.frozen_test.performance[i, dec.model_index]),
                float(bundle.frozen_test.input_tokens[i, dec.model_index]),
                float(bundle.frozen_test.output_tokens[i, dec.model_index]),
                float(bundle.frozen_test.cost[i, dec.model_index]), dec.propensity, bundle.registry,
            )
            t3 = time.perf_counter()
            feat_ms.append((t1 - t0) * 1000.0)
            route_ms.append((t2 - t1) * 1000.0)
            upd_ms.append((t3 - t2) * 1000.0)
        tot_ms = np.array(feat_ms) + np.array(route_ms)
        s2b["E15_cpu_latency"] = {
            "n_measured": 500,
            "featurize_ms": {"p50": round(float(np.percentile(feat_ms, 50)), 3), "p95": round(float(np.percentile(feat_ms, 95)), 3), "p99": round(float(np.percentile(feat_ms, 99)), 3)},
            "policy_select_ms": {"p50": round(float(np.percentile(route_ms, 50)), 3), "p95": round(float(np.percentile(route_ms, 95)), 3), "p99": round(float(np.percentile(route_ms, 99)), 3)},
            "end_to_end_router_ms": {"p50": round(float(np.percentile(tot_ms, 50)), 3), "p95": round(float(np.percentile(tot_ms, 95)), 3), "p99": round(float(np.percentile(tot_ms, 99)), 3)},
            "online_update_ms": {"p50": round(float(np.percentile(upd_ms, 50)), 3), "p95": round(float(np.percentile(upd_ms, 95)), 3), "p99": round(float(np.percentile(upd_ms, 99)), 3)},
            "throughput_qps": round(1000.0 / float(tot_ms.mean()), 1),
        }

        print("[E16] Frozen final test evaluation (N=3,432 untouched) + SNDR off-policy audit + vLLM-SR harness...", flush=True)
        e16_test_rows = []
        for alpha, beta in [(1.0, 0.0), (0.8, 0.2)]:
            p_fix = _fit(FixedModelPolicy(mnames, "honest_best_fixed", alpha, beta, cscale, seed=42), X_wtr, bundle, X_wval)
            p_sga_warm = _fit(RouteForgeSGAPolicy(mnames, alpha=alpha, beta=beta, cost_scale=cscale, seed=42, variant_name="sga_warm_only"), X_wtr, bundle, X_wval)
            p_sga_adapted, _, _, _ = saved_sga_runs[f"a{alpha}_b{beta}_interleaved_routeforge_sga"]
            p_lin_adapted, _, _, _ = saved_sga_runs[f"a{alpha}_b{beta}_interleaved_discounted_linucb"]

            ev_fix = _eval_static_policy(p_fix, bundle.frozen_test, X_test, bundle.registry, alpha, beta, cscale)
            for label, pol in [
                ("honest_best_fixed", p_fix),
                ("sga_warm_only", p_sga_warm),
                ("linucb_post_bandit_stream", p_lin_adapted),
                ("sga_post_bandit_stream", p_sga_adapted),
            ]:
                ev = _eval_static_policy(pol, bundle.frozen_test, X_test, bundle.registry, alpha, beta, cscale)
                ci = paired_bootstrap_ci(ev["util"], ev_fix["util"], n_boot=1000, seed=42)
                by_phase = {}
                for ph, ph_ds in bundle.frozen_test_by_phase.items():
                    X_ph = feat.transform(ph_ds.queries)
                    ev_ph = _eval_static_policy(pol, ph_ds, X_ph, bundle.registry, alpha, beta, cscale)
                    by_phase[ph] = {
                        "util": round(float(ev_ph["util"].mean()), 5),
                        "perf": round(float(ev_ph["perf"].mean()), 5),
                        "cost_1k": round(float(ev_ph["cost"].mean() * 1000), 5),
                    }
                e16_test_rows.append(
                    {
                        "setting": f"a{alpha}_b{beta}",
                        "policy": label,
                        "frozen_test_util": round(float(ev["util"].mean()), 5),
                        "frozen_test_perf": round(float(ev["perf"].mean()), 5),
                        "frozen_test_cost_per_1k": round(float(ev["cost"].mean() * 1000), 5),
                        "delta_vs_fixed": ci.to_dict(),
                        "by_phase": by_phase,
                    }
                )

        p_sga_b, res_b, st_b, X_st_b = saved_sga_runs["a0.8_b0.2_interleaved_routeforge_sga"]
        p_fix_b = _fit(FixedModelPolicy(mnames, "honest_best_fixed", 0.8, 0.2, cscale, seed=42), X_wtr, bundle, X_wval)
        target_fix = np.full(st_b.n_queries, p_fix_b.ranked_indices[0], dtype=int)
        q_mat = np.zeros((st_b.n_queries, len(mnames)), dtype=np.float64)
        elig_all = list(range(len(mnames)))
        for i in range(st_b.n_queries):
            _, _, u_h, _, _, _ = p_sga_b._predict_vectorized(X_st_b[i], elig_all, bundle.registry, est_input_tokens=max(1.0, len(st_b.queries[i]) / 3.6))
            q_mat[i] = u_h
        sndr_audit = off_policy_sndr(
            logged_actions=res_b.chosen_indices,
            logged_propensities=res_b.propensities,
            logged_rewards=res_b.realized_utility,
            target_actions=target_fix,
            predicted_rewards_matrix=q_mat,
            observed_mask=res_b.observed_feedback_mask,
        )
        true_fixed_stream = float(compute_utility(st_b.performance, st_b.cost, 0.8, 0.2, cscale)[:, p_fix_b.ranked_indices[0]].mean())
        sndr_audit["true_offline_fixed_utility_for_audit"] = round(true_fixed_stream, 6)

        sr_arms = [
            ArmPriorSpec(m, quality_seed=float(np.clip(bundle.warm_val.performance[:, i].mean(), 0.05, 0.95)), prior_strength=8.0, cost_per_call_usd=float(bundle.warm_val.cost[:, i].mean()))
            for i, m in enumerate(mnames[:6])
        ]
        sr_cases = [
            EvalCase(
                case_id=bundle.frozen_test.item_keys[i],
                domain=bundle.frozen_test.scenarios[i],
                signal_scores={"len_norm": min(1.0, len(bundle.frozen_test.queries[i]) / 2000.0)},
                arm_outcomes={mnames[k]: float(bundle.frozen_test.performance[i, k]) for k in range(6)},
                expected_decision=mnames[int(np.argmax(bundle.frozen_test.performance[i, :6]))],
            )
            for i in range(60)
        ]
        sr_manifest = BenchmarkManifest("vllm-sr-decision-xroutebench-v1", "1.0.0", sr_arms, sr_cases, seeds=list(seeds))
        sr_harness = DecisionModelEvalHarness(sr_manifest)
        sr_subs = [sr_harness.run_prior_seeded_thompson(s, cost_weight=100.0) for s in seeds]
        sr_sealed_report = sr_harness.validate_and_seal(sr_subs)

        s2b["E16_frozen_test_and_audits"] = {
            "frozen_test_results": e16_test_rows,
            "off_policy_sndr_audit": sndr_audit,
            "vllm_sr_decision_harness": sr_sealed_report,
        }
        (results_dir / "stage_2b.json").write_text(json.dumps(s2b, indent=2))
        print(f"[Stage 2b done in {time.perf_counter()-t_start:.1f}s]", flush=True)

    # Merge all completed stage JSON files cleanly into results/experiment_results.json
    merged_exps = {}
    for sf in ("stage_1a.json", "stage_1b.json", "stage_2a.json", "stage_2b.json"):
        p = results_dir / sf
        if p.exists():
            merged_exps.update(json.loads(p.read_text()))
    report["experiments"] = merged_exps
    report["meta"]["total_runtime_seconds"] = round(time.perf_counter() - t_start, 2)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"MERGED {len(report['experiments'])} experiment blocks -> {out_json}", flush=True)
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["1a", "1b", "2a", "2b", "1", "2", "all"], default="all")
    args = ap.parse_args()
    run_all_experiments(phase=args.phase)
