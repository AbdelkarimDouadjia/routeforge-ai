"""Time-dependent Model Registry with strict pre-routing eligibility enforcement.

Hard constraints (availability, pricing validity, provider allowlist, privacy/local-only,
context window, tool-calling, structured output, max estimated cost) are enforced BEFORE
any learned routing score is evaluated. Unknown pricing is NEVER treated as zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Set
import pandas as pd


@dataclass(frozen=True)
class PricingSnapshot:
    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: Optional[float] = None
    effective_date: str = "2026-08-07"
    source: str = "ulab-ai/xRouteBench"

    def __post_init__(self) -> None:
        if self.input_per_1m is None or self.output_per_1m is None:
            raise ValueError("Pricing cannot be None; unknown pricing must not be treated as zero.")
        if self.input_per_1m < 0 or self.output_per_1m < 0:
            raise ValueError("Pricing must be non-negative.")

    def compute_cost(self, input_tokens: float, output_tokens: float, cached_tokens: float = 0.0) -> float:
        non_cached = max(0.0, float(input_tokens) - float(cached_tokens))
        cached_rate = self.cached_input_per_1m if self.cached_input_per_1m is not None else self.input_per_1m
        return (
            non_cached * self.input_per_1m
            + float(cached_tokens) * cached_rate
            + float(output_tokens) * self.output_per_1m
        ) / 1e6


@dataclass
class ModelSpec:
    model_name: str
    provider: str
    api_model_id: str
    size_label: str
    pricing: Optional[PricingSnapshot]
    context_window: int = 128_000
    modalities: Set[str] = field(default_factory=lambda: {"text"})
    supports_tools: bool = True
    supports_structured_output: bool = True
    is_local: bool = False
    data_residency: str = "us"
    available: bool = True
    rate_limit_rpm: int = 1000
    description: str = ""
    version: str = "2026-08"

    @property
    def has_valid_pricing(self) -> bool:
        return self.pricing is not None


@dataclass(frozen=True)
class RoutingConstraints:
    allowed_providers: Optional[Set[str]] = None
    allowed_models: Optional[Set[str]] = None
    excluded_models: Set[str] = field(default_factory=set)
    local_only: bool = False
    required_modalities: Set[str] = field(default_factory=lambda: {"text"})
    require_tools: bool = False
    require_structured_output: bool = False
    min_context_window: int = 0
    required_residency: Optional[str] = None
    max_estimated_cost_usd: Optional[float] = None
    require_known_pricing: bool = True


class ModelRegistry:
    """Mutable time-dependent registry of candidate models and operational status."""

    def __init__(self, models: Optional[Iterable[ModelSpec]] = None) -> None:
        self._models: Dict[str, ModelSpec] = {}
        self._price_history: List[Dict[str, object]] = []
        if models:
            for m in models:
                self.register(m)

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.model_name] = spec

    def get(self, model_name: str) -> ModelSpec:
        if model_name not in self._models:
            raise KeyError(f"Unknown model: {model_name}")
        return self._models[model_name]

    @property
    def model_names(self) -> List[str]:
        return list(self._models.keys())

    def __len__(self) -> int:
        return len(self._models)

    def set_availability(self, model_name: str, available: bool) -> None:
        self.get(model_name).available = available

    def set_provider_availability(self, provider: str, available: bool) -> None:
        for m in self._models.values():
            if m.provider.lower() == provider.lower():
                m.available = available

    def update_pricing(
        self,
        model_name: str,
        input_per_1m: float,
        output_per_1m: float,
        source: str = "runtime_override",
        effective_date: Optional[str] = None,
    ) -> None:
        spec = self.get(model_name)
        eff = effective_date or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        old = spec.pricing
        spec.pricing = PricingSnapshot(
            input_per_1m=input_per_1m,
            output_per_1m=output_per_1m,
            effective_date=eff,
            source=source,
        )
        self._price_history.append(
            {
                "model_name": model_name,
                "old_in": old.input_per_1m if old else None,
                "old_out": old.output_per_1m if old else None,
                "new_in": input_per_1m,
                "new_out": output_per_1m,
                "effective_date": eff,
                "source": source,
            }
        )

    def compute_cost(self, model_name: str, input_tokens: float, output_tokens: float) -> float:
        spec = self.get(model_name)
        if spec.pricing is None:
            raise ValueError(f"Model {model_name} has unknown pricing; cannot compute cost.")
        return spec.pricing.compute_cost(input_tokens, output_tokens)

    def eligible_models(
        self,
        constraints: Optional[RoutingConstraints] = None,
        estimated_costs: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        """Return strictly eligible models; hard constraints are never overridden."""
        c = constraints or RoutingConstraints()
        eligible: List[str] = []
        for name, spec in self._models.items():
            if not spec.available:
                continue
            if c.require_known_pricing and not spec.has_valid_pricing:
                continue
            if c.allowed_models is not None and name not in c.allowed_models:
                continue
            if name in c.excluded_models:
                continue
            if c.allowed_providers is not None and spec.provider not in c.allowed_providers:
                continue
            if c.local_only and not spec.is_local:
                continue
            if not c.required_modalities.issubset(spec.modalities):
                continue
            if c.require_tools and not spec.supports_tools:
                continue
            if c.require_structured_output and not spec.supports_structured_output:
                continue
            if spec.context_window < c.min_context_window:
                continue
            if c.required_residency is not None and spec.data_residency != c.required_residency:
                continue
            if c.max_estimated_cost_usd is not None and estimated_costs is not None:
                est = estimated_costs.get(name)
                if est is None or est > c.max_estimated_cost_usd:
                    continue
            eligible.append(name)
        return eligible

    def eligibility_report(
        self,
        constraints: Optional[RoutingConstraints] = None,
        estimated_costs: Optional[Dict[str, float]] = None,
    ) -> Dict[str, List[str]]:
        """Explain exact rejection reasons per model for decision traceability."""
        c = constraints or RoutingConstraints()
        reasons: Dict[str, List[str]] = {}
        for name, spec in self._models.items():
            r: List[str] = []
            if not spec.available:
                r.append("unavailable")
            if c.require_known_pricing and not spec.has_valid_pricing:
                r.append("unknown_pricing")
            if c.allowed_models is not None and name not in c.allowed_models:
                r.append("not_in_allowed_models")
            if name in c.excluded_models:
                r.append("excluded_model")
            if c.allowed_providers is not None and spec.provider not in c.allowed_providers:
                r.append("provider_not_allowed")
            if c.local_only and not spec.is_local:
                r.append("non_local_model")
            if not c.required_modalities.issubset(spec.modalities):
                r.append("missing_modality")
            if c.require_tools and not spec.supports_tools:
                r.append("no_tool_support")
            if c.require_structured_output and not spec.supports_structured_output:
                r.append("no_structured_output")
            if spec.context_window < c.min_context_window:
                r.append("context_window_too_small")
            if c.required_residency is not None and spec.data_residency != c.required_residency:
                r.append("residency_mismatch")
            if c.max_estimated_cost_usd is not None and estimated_costs is not None:
                est = estimated_costs.get(name)
                if est is None or est > c.max_estimated_cost_usd:
                    r.append("exceeds_max_cost")
            reasons[name] = r
        return reasons

    def clone(self) -> "ModelRegistry":
        cloned = ModelRegistry()
        for spec in self._models.values():
            cloned.register(
                ModelSpec(
                    model_name=spec.model_name,
                    provider=spec.provider,
                    api_model_id=spec.api_model_id,
                    size_label=spec.size_label,
                    pricing=spec.pricing,
                    context_window=spec.context_window,
                    modalities=set(spec.modalities),
                    supports_tools=spec.supports_tools,
                    supports_structured_output=spec.supports_structured_output,
                    is_local=spec.is_local,
                    data_residency=spec.data_residency,
                    available=spec.available,
                    rate_limit_rpm=spec.rate_limit_rpm,
                    description=spec.description,
                    version=spec.version,
                )
            )
        return cloned

    @classmethod
    def from_xroutebench_candidates(cls, df: pd.DataFrame) -> "ModelRegistry":
        registry = cls()
        for _, row in df.iterrows():
            name = str(row["model_name"])
            size = str(row["size"])
            provider = str(row["service"])
            # Approximate local-deployable open-weight small models (<=24B) for local-only demo constraints
            size_b = float(size.rstrip("B")) if size.endswith("B") else 100.0
            is_local = size_b <= 24.0
            ctx = 1_000_000 if "maverick" in name else 131_072
            registry.register(
                ModelSpec(
                    model_name=name,
                    provider=provider,
                    api_model_id=str(row["api_model_id"]),
                    size_label=size,
                    pricing=PricingSnapshot(
                        input_per_1m=float(row["input_price_per_1m"]),
                        output_per_1m=float(row["output_price_per_1m"]),
                        effective_date="2026-08-07",
                        source="ulab-ai/xRouteBench",
                    ),
                    context_window=ctx,
                    modalities={"text"},
                    supports_tools=True,
                    supports_structured_output=True,
                    is_local=is_local,
                    data_residency="local" if is_local else "us",
                    available=True,
                    description=str(row.get("description", "")),
                )
            )
        return registry
