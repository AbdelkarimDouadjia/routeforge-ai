"""xRouteBench dataset loader, integrity verifier, and leak-free split/stream builder.

Strictly enforces:
- SHA256 verification against data/xroutebench/manifest.json
- Exact per-(scenario, split, embedding_id) item keying (matching LLMRouter PR #209)
- Normalized-query deduplication before warm_train / warm_val splitting
- Zero query-text overlap assertions across warm_train, warm_val, stream, and frozen_test
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from routeforge.registry.models import ModelRegistry

SCENARIOS = [
    "llmrouter_generic",
    "memory_locomo",
    "memory_longmemeval",
    "timeseries",
    "multimodal_mathvista",
    "multimodal_geometry3k",
]


@dataclass
class RoutingDataset:
    """Compact matrix representation of a routing split (N queries x K models).

    All arrays are aligned on item axis 0 (length N) and model axis 1 (length K).
    """

    name: str
    item_keys: List[str]
    queries: List[str]
    scenarios: List[str]
    task_names: List[str]
    model_names: List[str]
    performance: np.ndarray      # (N, K) float64 in [0, 1]
    input_tokens: np.ndarray     # (N, K) float64
    output_tokens: np.ndarray    # (N, K) float64
    latency: np.ndarray          # (N, K) float64 seconds
    cost: np.ndarray             # (N, K) float64 USD under baseline registry pricing
    raw_model_order: List[str]   # exact order of models in source Parquet rows

    @property
    def n_queries(self) -> int:
        return len(self.queries)

    @property
    def n_models(self) -> int:
        return len(self.model_names)

    def recompute_costs(self, registry: ModelRegistry) -> np.ndarray:
        """Recompute (N, K) monetary costs from a live/modified ModelRegistry."""
        costs = np.zeros_like(self.cost)
        for k, m in enumerate(self.model_names):
            spec = registry.get(m)
            if spec.pricing is None:
                costs[:, k] = np.nan
            else:
                costs[:, k] = (
                    self.input_tokens[:, k] * spec.pricing.input_per_1m
                    + self.output_tokens[:, k] * spec.pricing.output_per_1m
                ) / 1e6
        return costs

    def subset(self, indices: Sequence[int], name: Optional[str] = None) -> "RoutingDataset":
        idx = np.asarray(indices, dtype=int)
        return RoutingDataset(
            name=name or f"{self.name}_sub",
            item_keys=[self.item_keys[i] for i in idx],
            queries=[self.queries[i] for i in idx],
            scenarios=[self.scenarios[i] for i in idx],
            task_names=[self.task_names[i] for i in idx],
            model_names=list(self.model_names),
            performance=self.performance[idx].copy(),
            input_tokens=self.input_tokens[idx].copy(),
            output_tokens=self.output_tokens[idx].copy(),
            latency=self.latency[idx].copy(),
            cost=self.cost[idx].copy(),
            raw_model_order=list(self.raw_model_order),
        )

    @staticmethod
    def concat(datasets: Sequence["RoutingDataset"], name: str) -> "RoutingDataset":
        assert len(datasets) > 0
        mnames = datasets[0].model_names
        raw_ord = datasets[0].raw_model_order
        for d in datasets[1:]:
            assert d.model_names == mnames, "Model name mismatch during concat"
        return RoutingDataset(
            name=name,
            item_keys=[k for d in datasets for k in d.item_keys],
            queries=[q for d in datasets for q in d.queries],
            scenarios=[s for d in datasets for s in d.scenarios],
            task_names=[t for d in datasets for t in d.task_names],
            model_names=list(mnames),
            performance=np.vstack([d.performance for d in datasets]),
            input_tokens=np.vstack([d.input_tokens for d in datasets]),
            output_tokens=np.vstack([d.output_tokens for d in datasets]),
            latency=np.vstack([d.latency for d in datasets]),
            cost=np.vstack([d.cost for d in datasets]),
            raw_model_order=list(raw_ord),
        )


def verify_manifest(data_root: Path) -> Dict[str, object]:
    """Verify SHA256 checksums of all downloaded xRouteBench files."""
    manifest_path = data_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    verified = 0
    mismatches = []
    for rel, meta in manifest["files"].items():
        p = data_root / rel
        if not p.exists():
            mismatches.append({"file": rel, "error": "missing"})
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != meta["sha256"]:
            mismatches.append({"file": rel, "expected": meta["sha256"], "actual": actual})
        else:
            verified += 1
    return {
        "dataset": manifest["dataset"],
        "total_files": len(manifest["files"]),
        "verified_files": verified,
        "mismatches": mismatches,
        "valid": len(mismatches) == 0,
    }


def _pivot_scenario(
    df: pd.DataFrame,
    scenario: str,
    split: str,
    model_names: List[str],
    registry: ModelRegistry,
) -> RoutingDataset:
    """Convert long (query, model) Parquet rows into an exact (N, K) RoutingDataset."""
    n_models = len(model_names)
    # Preserve raw source model order from first embedding_id
    first_id = df["embedding_id"].iloc[0]
    raw_order = df.loc[df["embedding_id"] == first_id, "model_name"].tolist()

    # Validate completeness: every embedding_id has exactly K models
    counts = df.groupby("embedding_id")["model_name"].nunique()
    if not (counts == n_models).all():
        bad = counts[counts != n_models]
        raise ValueError(f"{scenario}/{split} has incomplete items: {len(bad)}")

    df = df.copy()
    df["cost"] = [
        registry.compute_cost(m, it, ot)
        for m, it, ot in zip(df["model_name"], df["input_tokens"], df["output_tokens"])
    ]

    emb_ids = sorted(df["embedding_id"].unique().tolist())
    id_to_idx = {eid: i for i, eid in enumerate(emb_ids)}
    m_to_idx = {m: j for j, m in enumerate(model_names)}

    N = len(emb_ids)
    perf = np.empty((N, n_models), dtype=np.float64)
    in_tok = np.empty((N, n_models), dtype=np.float64)
    out_tok = np.empty((N, n_models), dtype=np.float64)
    lat = np.empty((N, n_models), dtype=np.float64)
    cost = np.empty((N, n_models), dtype=np.float64)

    r_idx = df["embedding_id"].map(id_to_idx).to_numpy()
    c_idx = df["model_name"].map(m_to_idx).to_numpy()

    perf[r_idx, c_idx] = df["performance"].to_numpy(dtype=np.float64)
    in_tok[r_idx, c_idx] = df["input_tokens"].to_numpy(dtype=np.float64)
    out_tok[r_idx, c_idx] = df["output_tokens"].to_numpy(dtype=np.float64)
    lat[r_idx, c_idx] = df["response_time"].to_numpy(dtype=np.float64)
    cost[r_idx, c_idx] = df["cost"].to_numpy(dtype=np.float64)

    meta = df.drop_duplicates("embedding_id").set_index("embedding_id").loc[emb_ids]
    queries = meta["query"].astype(str).tolist()
    task_names = meta["task_name"].astype(str).tolist()
    item_keys = [f"{scenario}:{split}:{eid}" for eid in emb_ids]
    scenarios = [scenario] * N

    return RoutingDataset(
        name=f"{scenario}/{split}",
        item_keys=item_keys,
        queries=queries,
        scenarios=scenarios,
        task_names=task_names,
        model_names=list(model_names),
        performance=perf,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency=lat,
        cost=cost,
        raw_model_order=raw_order,
    )


@dataclass
class XRouteBenchBundle:
    registry: ModelRegistry
    warm_train: RoutingDataset
    warm_val: RoutingDataset
    stream_phases: Dict[str, RoutingDataset]  # P0_generic, P1_memory, P2_timeseries, P3_multimodal
    frozen_test_by_phase: Dict[str, RoutingDataset]
    frozen_test: RoutingDataset
    cost_scale_warm_p95: float
    leakage_audit: Dict[str, int]

    def build_stream(self, mode: str = "blocks", seed: int = 42) -> Tuple[RoutingDataset, List[Tuple[str, int, int]]]:
        """Build a deterministic stream in 'blocks' or 'interleaved' mode.

        Returns (stream_dataset, phase_boundaries[(phase_name, start_idx, end_idx)]).
        """
        rng = np.random.default_rng(seed)
        if mode == "blocks":
            parts = []
            bounds = []
            cursor = 0
            for pname in ["P0_generic", "P1_memory", "P2_timeseries", "P3_multimodal"]:
                ds = self.stream_phases[pname]
                perm = rng.permutation(ds.n_queries)
                sub = ds.subset(perm, name=pname)
                parts.append(sub)
                bounds.append((pname, cursor, cursor + sub.n_queries))
                cursor += sub.n_queries
            return RoutingDataset.concat(parts, name=f"stream_blocks_s{seed}"), bounds
        elif mode == "interleaved":
            combined = RoutingDataset.concat(
                [self.stream_phases[p] for p in ["P0_generic", "P1_memory", "P2_timeseries", "P3_multimodal"]],
                name="stream_all",
            )
            perm = rng.permutation(combined.n_queries)
            shuffled = combined.subset(perm, name=f"stream_interleaved_s{seed}")
            return shuffled, [("MIX", 0, shuffled.n_queries)]
        else:
            raise ValueError(f"Unknown stream mode: {mode}")


def load_xroutebench(
    data_root: Path = Path("data/xroutebench"),
    split_seed: int = 42,
    warm_val_fraction: float = 0.20,
    p0_stream_size: int = 1000,
) -> XRouteBenchBundle:
    """Load xRouteBench with strict duplicate-safe warm_train/warm_val split and leakage checks."""
    cands_df = pd.read_parquet(data_root / "llm_candidates/train.parquet")
    registry = ModelRegistry.from_xroutebench_candidates(cands_df)
    model_names = registry.model_names

    loaded: Dict[Tuple[str, str], RoutingDataset] = {}
    for sc in SCENARIOS:
        for sp in ("train", "test"):
            df = pd.read_parquet(data_root / sc / f"{sp}.parquet")
            loaded[(sc, sp)] = _pivot_scenario(df, sc, sp, model_names, registry)

    # Deduplicate llmrouter_generic/train by normalized query text before splitting warm_train/warm_val
    gen_tr = loaded[("llmrouter_generic", "train")]
    text_groups: Dict[str, List[int]] = {}
    for idx, q in enumerate(gen_tr.queries):
        norm_q = " ".join(q.strip().split())
        text_groups.setdefault(norm_q, []).append(idx)

    group_keys = sorted(text_groups.keys())
    rng = np.random.default_rng(split_seed)
    perm_g = rng.permutation(len(group_keys))
    n_val_groups = int(round(len(group_keys) * warm_val_fraction))
    val_group_set = set(perm_g[:n_val_groups].tolist())

    warm_train_idx: List[int] = []
    warm_val_idx: List[int] = []
    for gi, gk in enumerate(group_keys):
        if gi in val_group_set:
            warm_val_idx.extend(text_groups[gk])
        else:
            warm_train_idx.extend(text_groups[gk])

    warm_train = gen_tr.subset(sorted(warm_train_idx), name="warm_train")
    warm_val = gen_tr.subset(sorted(warm_val_idx), name="warm_val")

    # P0 control stream (1000 sampled from llmrouter_generic/test) vs untouched generic test (2729)
    gen_te = loaded[("llmrouter_generic", "test")]
    perm_p0 = rng.permutation(gen_te.n_queries)
    p0_idx = sorted(perm_p0[:p0_stream_size].tolist())
    gen_heldout_idx = sorted(perm_p0[p0_stream_size:].tolist())

    p0_stream = gen_te.subset(p0_idx, name="P0_generic")
    gen_heldout = gen_te.subset(gen_heldout_idx, name="test_P0_generic")

    p1_stream = RoutingDataset.concat(
        [loaded[("memory_locomo", "train")], loaded[("memory_longmemeval", "train")]],
        name="P1_memory",
    )
    p1_test = RoutingDataset.concat(
        [loaded[("memory_locomo", "test")], loaded[("memory_longmemeval", "test")]],
        name="test_P1_memory",
    )

    p2_stream = loaded[("timeseries", "train")]
    p2_test = loaded[("timeseries", "test")]

    p3_stream = RoutingDataset.concat(
        [loaded[("multimodal_mathvista", "train")], loaded[("multimodal_geometry3k", "train")]],
        name="P3_multimodal",
    )
    p3_test = RoutingDataset.concat(
        [loaded[("multimodal_mathvista", "test")], loaded[("multimodal_geometry3k", "test")]],
        name="test_P3_multimodal",
    )

    stream_phases = {
        "P0_generic": p0_stream,
        "P1_memory": p1_stream,
        "P2_timeseries": p2_stream,
        "P3_multimodal": p3_stream,
    }
    frozen_test_by_phase = {
        "P0_generic": gen_heldout,
        "P1_memory": p1_test,
        "P2_timeseries": p2_test,
        "P3_multimodal": p3_test,
    }
    frozen_test = RoutingDataset.concat(
        [gen_heldout, p1_test, p2_test, p3_test],
        name="frozen_test",
    )

    # Strict anti-leakage checks across ALL splits
    def _norm_set(ds: RoutingDataset) -> set:
        return {" ".join(q.strip().split()) for q in ds.queries}

    s_wtr = _norm_set(warm_train)
    s_wval = _norm_set(warm_val)
    s_stream = set().union(*(_norm_set(d) for d in stream_phases.values()))
    s_test = _norm_set(frozen_test)

    leakage_audit = {
        "warm_train_x_warm_val": len(s_wtr & s_wval),
        "warm_train_x_stream": len(s_wtr & s_stream),
        "warm_val_x_stream": len(s_wval & s_stream),
        "warm_train_x_frozen_test": len(s_wtr & s_test),
        "warm_val_x_frozen_test": len(s_wval & s_test),
        "stream_x_frozen_test": len(s_stream & s_test),
        "warm_train_exact_dups_collapsed_in_split": len(gen_tr.queries) - len(group_keys),
    }
    for k, v in leakage_audit.items():
        if k.startswith("warm_train_exact"):
            continue
        if v != 0:
            raise AssertionError(f"Data leakage detected: {k} = {v}")

    # Fixed cost scale computed ONLY from warm_train 95th percentile
    cost_scale = float(np.percentile(warm_train.cost, 95))
    if cost_scale <= 0:
        raise ValueError("Invalid warm_train cost scale")

    return XRouteBenchBundle(
        registry=registry,
        warm_train=warm_train,
        warm_val=warm_val,
        stream_phases=stream_phases,
        frozen_test_by_phase=frozen_test_by_phase,
        frozen_test=frozen_test,
        cost_scale_warm_p95=cost_scale,
        leakage_audit=leakage_audit,
    )
