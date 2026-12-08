"""Model registry, hard eligibility constraints, pricing invariants, and property tests."""

import pytest
from hypothesis import given, strategies as st

from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot, RoutingConstraints


def _sample_registry() -> ModelRegistry:
    return ModelRegistry(
        [
            ModelSpec("small-local", "LocalVLLM", "local/small-7b", "7B", PricingSnapshot(0.05, 0.15), is_local=True, data_residency="local", context_window=32_000),
            ModelSpec("mid-cloud", "Together", "together/mid-70b", "70B", PricingSnapshot(0.40, 0.80), is_local=False, data_residency="us", context_window=128_000),
            ModelSpec("big-cloud", "NVIDIA", "nvidia/big-671b", "671B", PricingSnapshot(1.25, 1.25), is_local=False, data_residency="eu", context_window=1_000_000),
            ModelSpec("unknown-price", "Mystery", "mystery/x", "10B", pricing=None, is_local=False),
            ModelSpec("offline-model", "Together", "together/down", "20B", PricingSnapshot(0.10, 0.10), available=False),
        ]
    )


def test_unknown_pricing_never_treated_as_zero():
    reg = _sample_registry()
    with pytest.raises(ValueError):
        reg.compute_cost("unknown-price", 1000, 500)
    elig = reg.eligible_models()
    assert "unknown-price" not in elig
    assert "offline-model" not in elig


def test_hard_constraints_enforced():
    reg = _sample_registry()
    assert reg.eligible_models(RoutingConstraints(local_only=True)) == ["small-local"]
    assert reg.eligible_models(RoutingConstraints(allowed_providers={"NVIDIA"})) == ["big-cloud"]
    assert reg.eligible_models(RoutingConstraints(min_context_window=200_000)) == ["big-cloud"]
    assert reg.eligible_models(RoutingConstraints(required_residency="eu")) == ["big-cloud"]

    est_costs = {"small-local": 0.0001, "mid-cloud": 0.002, "big-cloud": 0.01}
    assert reg.eligible_models(RoutingConstraints(max_estimated_cost_usd=0.0005), estimated_costs=est_costs) == ["small-local"]


def test_dynamic_pricing_and_outage():
    reg = _sample_registry()
    c_before = reg.compute_cost("mid-cloud", 1_000_000, 1_000_000)
    assert pytest.approx(c_before) == 1.20
    reg.update_pricing("mid-cloud", 0.80, 1.60, source="provider_change")
    c_after = reg.compute_cost("mid-cloud", 1_000_000, 1_000_000)
    assert pytest.approx(c_after) == 2.40

    reg.set_provider_availability("Together", False)
    assert "mid-cloud" not in reg.eligible_models()


@given(
    in_tok=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    out_tok=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    p_in=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    p_out=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_pricing_non_negative_and_monotone(in_tok, out_tok, p_in, p_out):
    snap = PricingSnapshot(input_per_1m=p_in, output_per_1m=p_out)
    c = snap.compute_cost(in_tok, out_tok)
    assert c >= 0.0
    assert snap.compute_cost(in_tok + 10.0, out_tok) >= c
