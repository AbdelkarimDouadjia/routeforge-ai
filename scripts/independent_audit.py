"""Stage 8 — Independent Adversarial Scientific & Engineering Audit.

Recomputes key invariants directly from raw Parquet files (without trusting
RouteForge's data loader or experiment summary) and audits results/experiment_results.json
for leakage, inconsistent cost accounting, weak baselines, mislabeled CIs, or
unsupported claims.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def run_audit(
    data_root: Path = Path("data/xroutebench"),
    results_path: Path = Path("results/experiment_results.json"),
) -> dict:
    findings = []
    checks = {}

    # 1. Independent raw Parquet audit (bypasses routeforge.data.xroutebench!)
    cands = pd.read_parquet(data_root / "llm_candidates/train.parquet")
    p_in = dict(zip(cands["model_name"], cands["input_price_per_1m"]))
    p_out = dict(zip(cands["model_name"], cands["output_price_per_1m"]))

    gen_tr = pd.read_parquet(data_root / "llmrouter_generic/train.parquet")
    gen_te = pd.read_parquet(data_root / "llmrouter_generic/test.parquet")

    # Independent tie-rate check (Issue #210)
    max_p = gen_tr.groupby("embedding_id")["performance"].transform("max")
    raw_tie_rate = float((gen_tr["performance"] == max_p).groupby(gen_tr["embedding_id"]).sum().gt(1).mean())
    checks["independent_train_tie_rate"] = round(raw_tie_rate, 4)
    assert abs(raw_tie_rate - 0.9354) < 0.001, f"Unexpected tie rate: {raw_tie_rate}"

    # Independent train/test overlap check across all 6 scenarios
    scenarios = [
        "llmrouter_generic", "memory_locomo", "memory_longmemeval",
        "timeseries", "multimodal_mathvista", "multimodal_geometry3k",
    ]
    raw_overlaps = {}
    all_tr_q, all_te_q = set(), set()
    for sc in scenarios:
        tr = pd.read_parquet(data_root / sc / "train.parquet")
        te = pd.read_parquet(data_root / sc / "test.parquet")
        sq_tr = {" ".join(str(q).strip().split()) for q in tr["query"].unique()}
        sq_te = {" ".join(str(q).strip().split()) for q in te["query"].unique()}
        raw_overlaps[sc] = len(sq_tr & sq_te)
        all_tr_q |= sq_tr
        all_te_q |= sq_te
    checks["independent_raw_train_test_overlaps"] = raw_overlaps
    checks["independent_global_train_test_overlap"] = len(all_tr_q & all_te_q)
    assert checks["independent_global_train_test_overlap"] == 0, "Global train/test text leakage detected!"

    # 2. Audit results/experiment_results.json
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")
    res = json.loads(results_path.read_text())
    exps = res["experiments"]

    # Check manifest & leakage in E01
    assert exps["E01_integrity"]["manifest"]["valid"] is True
    for k, v in exps["E01_integrity"]["leakage_audit"].items():
        if not k.startswith("warm_train_exact"):
            assert v == 0, f"E01 reported non-zero leakage {k}={v}"

    # Verify E06 estimator IDs are honest Student-t (df = n_seeds - 1 = 4), NEVER normal-95
    bad_estimators = []
    for row in exps["E06_primary_bandit_5seeds"]:
        eid = row["utility_ci"]["estimator_id"]
        if "normal" in eid.lower() or eid != "student-t-95-df4":
            bad_estimators.append((row["policy"], eid))
    checks["e06_estimator_id_audit_passed"] = len(bad_estimators) == 0
    if bad_estimators:
        findings.append(f"FAIL: Unexpected estimator IDs in E06: {bad_estimators}")

    # Verify E10 zero eligibility violations during provider outage
    viols = sum(r["total_eligibility_violations"] for r in exps["E10_price_shift_and_outage"])
    checks["e10_zero_eligibility_violations"] = viols == 0
    if viols > 0:
        findings.append(f"FAIL: {viols} eligibility violations in E10!")

    # Adversarial check on E06: Does RouteForge-SGA ACTUALLY beat honest_best_fixed or lose at (0.8, 0.2)?
    # Report honest negative/nuanced findings explicitly!
    e06_summary = {}
    for row in exps["E06_primary_bandit_5seeds"]:
        key = (row["setting"], row["stream_mode"], row["policy"])
        e06_summary[key] = row

    adversarial_notes = []
    for setting in ("a1.0_b0.0", "a0.8_b0.2"):
        for mode in ("blocks", "interleaved"):
            sga = e06_summary[(setting, mode, "routeforge_sga")]
            fix = e06_summary[(setting, mode, "honest_best_fixed")]
            lin = e06_summary[(setting, mode, "discounted_linucb")]
            trk = e06_summary[(setting, mode, "discounted_tracker")]
            wknn = e06_summary[(setting, mode, "winner_knn_repo_inc")]
            diff_fix = sga["utility_ci"]["mean"] - fix["utility_ci"]["mean"]
            diff_lin = sga["utility_ci"]["mean"] - lin["utility_ci"]["mean"]
            adversarial_notes.append(
                {
                    "setting": setting,
                    "stream_mode": mode,
                    "sga_util": sga["utility_ci"]["mean"],
                    "fixed_util": fix["utility_ci"]["mean"],
                    "linucb_util": lin["utility_ci"]["mean"],
                    "tracker_util": trk["utility_ci"]["mean"],
                    "winner_knn_util": wknn["utility_ci"]["mean"],
                    "sga_minus_fixed": round(diff_fix, 5),
                    "sga_minus_linucb": round(diff_lin, 5),
                    "sga_beats_linucb": diff_lin > 0,
                    "sga_beats_or_matches_fixed_within_1pct": diff_fix >= -0.01,
                    "sga_cost_1k": sga["cost_per_1k_mean"],
                    "fixed_cost_1k": fix["cost_per_1k_mean"],
                }
            )
    checks["e06_adversarial_comparison"] = adversarial_notes

    # Audit E16 SNDR off-policy error vs true offline fixed utility
    sndr = exps["E16_frozen_test_and_audits"]["off_policy_sndr_audit"]
    if sndr.get("available"):
        sndr_err = abs(sndr["sndr_estimate"] - sndr["true_offline_fixed_utility_for_audit"])
        checks["e16_sndr_abs_error_vs_truth"] = round(sndr_err, 5)
        checks["e16_sndr_ess"] = sndr["ess"]
    else:
        checks["e16_sndr_status"] = sndr.get("reason")

    # Audit E16 vLLM-SR harness sealing
    sr = exps["E16_frozen_test_and_audits"]["vllm_sr_decision_harness"]
    checks["vllm_sr_harness_sealed"] = bool(sr["sealed"] and sr["n_cases_verified"] == 60 and sr["n_seeds_verified"] == 5)

    # Audit E15 CPU latency target (P99 < 25ms)
    p99_ms = exps["E15_cpu_latency"]["end_to_end_router_ms"]["p99"]
    checks["e15_cpu_p99_under_25ms"] = p99_ms < 25.0
    checks["e15_cpu_p99_ms"] = p99_ms

    out = {
        "audit_passed": len(findings) == 0,
        "critical_failures": findings,
        "checks": checks,
    }
    Path("results/independent_audit_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if findings:
        sys.exit(1)
    return out


if __name__ == "__main__":
    run_audit()
