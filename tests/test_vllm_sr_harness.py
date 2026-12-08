"""Tests verifying the vLLM Semantic Router v0.5 decision-model harness fixes all PR #3503 blockers."""

import pytest

from routeforge.benchmarks.vllm_sr_harness import (
    ArmPriorSpec,
    BenchmarkManifest,
    DecisionModelEvalHarness,
    EvalCase,
    TrialSubmission,
)


def _make_manifest(seed_a: float = 0.85, seed_b: float = 0.25) -> BenchmarkManifest:
    arms = [
        ArmPriorSpec("arm_fast", quality_seed=seed_a, prior_strength=10.0, cost_per_call_usd=0.0005),
        ArmPriorSpec("arm_heavy", quality_seed=seed_b, prior_strength=10.0, cost_per_call_usd=0.0040),
    ]
    cases = [
        EvalCase(f"case_{i}", "coding" if i % 2 == 0 else "qa", {"difficulty": 0.2 * (i % 5)}, {"arm_fast": 0.8, "arm_heavy": 0.9}, "arm_fast")
        for i in range(12)
    ]
    return BenchmarkManifest("vllm-sr-decision-v1", "1.0.0", arms, cases, seeds=[1, 2, 3, 4])


def test_manifest_completeness_blocks_partial_submission():
    """Fixes Xunzhuo PR #3503 blocker #1: omitting hard cases cannot seal."""
    harness = DecisionModelEvalHarness(_make_manifest())
    subs = [harness.run_prior_seeded_thompson(s) for s in [1, 2, 3, 4]]
    # Valid full submission seals cleanly with canonical Student-t estimator ID
    report = harness.validate_and_seal(subs)
    assert report["sealed"] is True
    assert report["n_cases_verified"] == 12
    assert report["policies"]["prior_seeded_thompson"]["quality"]["estimator_id"] == "student-t-95-df3"

    # Drop 1 case -> MUST fail sealing loudly
    tampered = TrialSubmission(
        policy_id=subs[0].policy_id,
        seed=subs[0].seed,
        case_ids=subs[0].case_ids[:-1],
        chosen_arms=subs[0].chosen_arms[:-1],
        realized_qualities=subs[0].realized_qualities[:-1],
        realized_costs=subs[0].realized_costs[:-1],
        decision_matches=subs[0].decision_matches[:-1],
    )
    with pytest.raises(ValueError, match="Manifest completeness violation"):
        harness.validate_and_seal([tampered] + subs[1:])


def test_quality_seed_priors_provably_influence_decisions():
    """Fixes Xunzhuo PR #3503 blocker #2: frozen quality_seed priors must be wired in."""
    h1 = DecisionModelEvalHarness(_make_manifest(seed_a=0.95, seed_b=0.05))
    h2 = DecisionModelEvalHarness(_make_manifest(seed_a=0.05, seed_b=0.95))
    s1 = h1.run_prior_seeded_thompson(seed=42)
    s2 = h2.run_prior_seeded_thompson(seed=42)
    # Initial decisions MUST reflect the registered quality_seed priors!
    assert s1.chosen_arms[0] == "arm_fast"
    assert s2.chosen_arms[0] == "arm_heavy"
