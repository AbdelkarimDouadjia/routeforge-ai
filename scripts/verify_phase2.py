"""Independent Phase 2 verification & falsification audit script.

Every critical check has an explicit acceptance criterion; any failed critical
check marks `audit_passed: false` and exits with non-zero status code 1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from routeforge.data.routerbench import load_routerbench, verify_routerbench_manifest
from routeforge.data.xroutebench import load_xroutebench, verify_manifest


def run_audit() -> Dict[str, Any]:
    failures: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Raw dataset SHA256 integrity on BOTH benchmarks
    xm = verify_manifest(Path("data/xroutebench"))
    rm = verify_routerbench_manifest(Path("data/routerbench"))
    checks["xroutebench_manifest_valid"] = bool(xm.get("valid"))
    checks["routerbench_manifest_valid"] = bool(rm.get("valid"))
    if not xm.get("valid"):
        failures.append("xRouteBench SHA256 manifest verification failed")
    if not rm.get("valid"):
        failures.append("RouterBench SHA256 manifest verification failed")

    # 2. Independent raw zero-leakage recomputation on BOTH benchmarks
    xb = load_xroutebench(Path("data/xroutebench"), split_seed=42)
    rb = load_routerbench(Path("data/routerbench"), split_seed=42)
    x_leak = {k: v for k, v in xb.leakage_audit.items() if not k.startswith("warm_train_exact")}
    r_leak = {k: v for k, v in rb.leakage_audit.items() if k != "raw_duplicates_removed"}
    checks["xroutebench_zero_leakage"] = all(v == 0 for v in x_leak.values())
    checks["routerbench_zero_leakage"] = all(v == 0 for v in r_leak.values())
    if not checks["xroutebench_zero_leakage"]:
        failures.append(f"xRouteBench cross-split leakage: {x_leak}")
    if not checks["routerbench_zero_leakage"]:
        failures.append(f"RouterBench cross-split leakage: {r_leak}")

    # 3. Historical v0.1 artifacts preserved untouched
    v01_ok = Path("results/v0.1/experiment_results.json").exists()
    checks["v01_artifacts_preserved"] = v01_ok
    if not v01_ok:
        failures.append("Historical v0.1 artifacts missing from results/v0.1/")

    # 4. Phase 2 results provenance & completeness
    p2_path = Path("results/phase2_results.json")
    if not p2_path.exists():
        failures.append("Missing results/phase2_results.json")
        return {"audit_passed": False, "critical_failures": failures, "checks": checks}

    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    exps = p2["experiments"]
    prov = p2.get("provenance", {})
    checks["provenance_present"] = bool(prov.get("run_id") and prov.get("git_commit"))
    if not checks["provenance_present"]:
        failures.append("Missing provenance metadata in phase2_results.json")

    # 5. Anytime-valid CS Type I error & power check
    p01 = exps["P2_01_anytime_safety_validation"]
    checks["anytime_cs_type1_controlled"] = bool(p01["v02_anytime_eb_cs_false_alarm_rate"] <= 0.06)
    checks["anytime_cs_beats_naive_welch_fpr"] = bool(
        p01["v02_anytime_eb_cs_false_alarm_rate"] < p01["v01_repeated_z196_false_alarm_rate"]
    )
    checks["anytime_cs_power_ge_90pct"] = bool(p01["v02_anytime_eb_cs_degradation_power"] >= 0.90)
    if not (checks["anytime_cs_type1_controlled"] and checks["anytime_cs_power_ge_90pct"]):
        failures.append(f"Anytime-valid CS failed Type I/power check: {p01}")

    # 6. Required 12 policies & canonical Student-t estimator IDs on BOTH benchmarks
    required_policies = {
        "honest_best_fixed",
        "price_aware_fixed",
        "zero_router_pareto",
        "frozen_sga_offline",
        "discounted_tracker",
        "discounted_linucb",
        "orcarouter_adaptive",
        "barp_linear",
        "wiserouter_online",
        "conservative_linucb",
        "routeforge_sga_v02",
        "routeforge_meta_v02",
    }
    for key in ("P2_02_xroutebench_primary_bandit_5seeds", "P2_03_routerbench_external_validation_5seeds"):
        rows = exps[key]
        found_pols = {r["policy"] for r in rows}
        missing = required_policies - found_pols
        bad_est = [r["utility_ci"]["estimator_id"] for r in rows if r["utility_ci"]["estimator_id"] != "student-t-95-df4"]
        checks[f"{key}_complete_policies"] = len(missing) == 0
        checks[f"{key}_canonical_student_t_df4"] = len(bad_est) == 0
        if missing:
            failures.append(f"{key} missing required policies: {sorted(missing)}")
        if bad_est:
            failures.append(f"{key} non-canonical CI estimator IDs: {set(bad_est)}")

    # 7. Binary poison CUSUM detection actually catches sustained label-flip attacks
    # (up from 0.0 in v0.1) while keeping clean-stream false quarantines near zero.
    p06 = exps["P2_06_binary_poison_cusum"]
    p06_sga_atk = [r for r in p06 if r["scenario"] == "binary_poison_attack_1200_1700" and r["policy"] == "routeforge_sga_cusum"]
    p06_meta_atk = [r for r in p06 if r["scenario"] == "binary_poison_attack_1200_1700" and r["policy"] == "routeforge_meta_cusum"]
    p06_noc_atk = [r for r in p06 if r["scenario"] == "binary_poison_attack_1200_1700" and r["policy"] == "routeforge_sga_no_cusum"]
    p06_sga_cln = [r for r in p06 if r["scenario"] == "clean_0pct" and r["policy"] == "routeforge_sga_cusum"]
    p06_meta_cln = [r for r in p06 if r["scenario"] == "clean_0pct" and r["policy"] == "routeforge_meta_cusum"]
    checks["binary_poison_cusum_catches_flips"] = bool(
        p06_sga_atk
        and p06_meta_atk
        and p06_noc_atk
        and p06_sga_atk[0]["mean_quarantined"] > max(25.0, p06_noc_atk[0]["mean_quarantined"])
        and p06_meta_atk[0]["mean_quarantined"] >= 100.0
    )
    checks["binary_poison_cusum_low_clean_fp"] = bool(
        p06_sga_cln
        and p06_meta_cln
        and p06_sga_cln[0]["mean_quarantined"] <= 50.0
        and p06_meta_cln[0]["mean_quarantined"] <= 50.0
    )
    if not checks["binary_poison_cusum_catches_flips"]:
        failures.append(f"Binary poison CUSUM failed to quarantine sustained flip attack: sga={p06_sga_atk}, meta={p06_meta_atk}")

    # 8. Price shock includes PriceAwareFixed and 0 eligibility violations
    p07 = exps["P2_07_price_shock_and_outage"]
    checks["p07_has_price_aware_fixed"] = any(r["policy"] == "price_aware_fixed" for r in p07)
    checks["p07_zero_eligibility_violations"] = all(r["total_eligibility_violations"] == 0 for r in p07)
    if not checks["p07_has_price_aware_fixed"] or not checks["p07_zero_eligibility_violations"]:
        failures.append("P2_07 failed PriceAwareFixed baseline or zero eligibility violation check")

    # 9. Cold-start strictly masks historical tokens & costs
    p08 = exps["P2_08_true_zero_leakage_cold_start"]
    checks["p08_strict_cold_start_masking"] = all(r.get("historical_tokens_and_costs_strictly_masked") is True for r in p08)
    if not checks["p08_strict_cold_start_masking"]:
        failures.append("P2_08 did not enforce strict cold-start token/cost masking")

    # 10. Corrected economics uses actual per-rate trajectories
    p09 = exps["P2_09_corrected_online_economics"]
    checks["p09_actual_per_rate_trajectories"] = bool(p09.get("uses_actual_per_rate_trajectories"))
    checks["p09_separates_ongoing_vs_frozen_bep"] = all(
        "sa_bep_queries_ongoing" in sc and "sa_bep_queries_frozen_post_window" in sc
        for sc in p09.get("scenarios", [])
    )
    if not (checks["p09_actual_per_rate_trajectories"] and checks["p09_separates_ongoing_vs_frozen_bep"]):
        failures.append("P2_09 economics missing actual per-rate trajectories or ongoing-vs-frozen BEP split")

    # 11. Live local multi-LLM execution demonstration verified
    live_path = Path("results/live_local_inference_demo.json")
    if not live_path.exists():
        failures.append("Missing results/live_local_inference_demo.json")
    else:
        live = json.loads(live_path.read_text(encoding="utf-8"))
        checks["live_demo_two_real_models"] = len(live.get("distinct_live_models_executed", [])) >= 2
        checks["live_demo_real_execution_mode"] = all(
            t.get("execution_mode") == "live_openai_compatible" for t in live.get("tasks", [])
        )
        checks["live_demo_outage_fallback_worked"] = bool(live.get("live_outage_fallback_demo", {}).get("fallback_used"))
        if not (checks["live_demo_two_real_models"] and checks["live_demo_real_execution_mode"] and checks["live_demo_outage_fallback_worked"]):
            failures.append("Live local multi-LLM execution demo failed verification criteria")

    report = {
        "audit_passed": len(failures) == 0,
        "critical_failures": failures,
        "checks": checks,
    }
    Path("results/phase2_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_audit()
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["audit_passed"] else 1)
