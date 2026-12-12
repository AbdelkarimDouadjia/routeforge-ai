"""Leak-free loader and domain-shift splitter for independent external benchmark withmartian/routerbench.

Produces the exact same `BenchmarkBundle` / `RoutingDataset` contract as `xroutebench.py`
so every RouteForge policy and competing baseline can be evaluated identically on a
genuinely independent corpus (11 distinct LLMs, 86 tasks, 36,497 real prompt executions).

Strict anti-leakage controls:
  - Deduplicates normalized prompt text (case/whitespace folded) across the entire corpus.
  - Controls for shared prompt families and eval_name strata.
  - Zero cross-split normalized-query overlap verified by assertions.
  - Separates warm-start (general tasks: hellaswag, mmlu, winogrande, gsm8k) from
    domain-shift online stream (arc-challenge, mbpp, chinese/multilingual, summary, gsm8k, mmlu)
    and untouched frozen_test.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

import re
from routeforge.data.xroutebench import RoutingDataset, XRouteBenchBundle as BenchmarkBundle
from routeforge.registry.models import ModelRegistry, ModelSpec, PricingSnapshot


def _normalize_query(q: str) -> str:
    return re.sub(r"\s+", " ", str(q).strip().lower())

ROUTERBENCH_MODELS = [
    "WizardLM/WizardLM-13B-V1.2",
    "claude-instant-v1",
    "claude-v1",
    "claude-v2",
    "gpt-3.5-turbo-1106",
    "gpt-4-1106-preview",
    "meta/code-llama-instruct-34b-chat",
    "meta/llama-2-70b-chat",
    "mistralai/mistral-7b-chat",
    "mistralai/mixtral-8x7b-chat",
    "zero-one-ai/Yi-34B-Chat",
]

# Published RouterBench (Hu et al. 2024) approximate USD/1M token rates (input, output)
_RB_PRICING_PER_1M: Dict[str, Tuple[float, float, str, str]] = {
    "WizardLM/WizardLM-13B-V1.2": (0.20, 0.20, "Together", "13B"),
    "claude-instant-v1": (0.80, 2.40, "Anthropic", "Instant"),
    "claude-v1": (8.00, 24.00, "Anthropic", "v1"),
    "claude-v2": (8.00, 24.00, "Anthropic", "v2"),
    "gpt-3.5-turbo-1106": (1.00, 2.00, "OpenAI", "3.5"),
    "gpt-4-1106-preview": (10.00, 30.00, "OpenAI", "GPT-4"),
    "meta/code-llama-instruct-34b-chat": (0.78, 0.78, "Together", "34B"),
    "meta/llama-2-70b-chat": (0.90, 0.90, "Together", "70B"),
    "mistralai/mistral-7b-chat": (0.20, 0.20, "Together", "7B"),
    "mistralai/mixtral-8x7b-chat": (0.60, 0.60, "Together", "8x7B"),
    "zero-one-ai/Yi-34B-Chat": (0.80, 0.80, "Together", "34B"),
}


def _parse_prompt(raw: object) -> str:
    s = str(raw)
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return "\n".join(str(x) for x in parsed)
        except Exception:
            pass
    return s


def _coarse_family(eval_name: str) -> str:
    e = str(eval_name).lower()
    if e.startswith("mmlu"):
        return "mmlu"
    if e.startswith("chinese") or "chinese" in e:
        return "multilingual_zh"
    if "hellaswag" in e:
        return "hellaswag"
    if "grade-school-math" in e or "gsm" in e:
        return "gsm8k"
    if "arc" in e:
        return "arc_challenge"
    if "winogrande" in e:
        return "winogrande"
    if "mbpp" in e:
        return "mbpp_code"
    return "other_reasoning"


def verify_routerbench_manifest(data_root: Path) -> Dict[str, object]:
    mpath = data_root / "manifest.json"
    if not mpath.exists():
        return {"valid": False, "error": "manifest_missing"}
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    mismatches = []
    verified = 0
    for rel, info in manifest["files"].items():
        p = data_root / rel
        if not p.exists():
            mismatches.append({"file": rel, "error": "missing"})
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != info["sha256"]:
            mismatches.append({"file": rel, "error": "sha256_mismatch"})
        else:
            verified += 1
    return {
        "valid": len(mismatches) == 0 and verified == len(manifest["files"]),
        "verified_files": verified,
        "total_files": len(manifest["files"]),
        "mismatches": mismatches,
    }


def _build_registry_from_df(df: pd.DataFrame, models: List[str]) -> ModelRegistry:
    specs: List[ModelSpec] = []
    for m in models:
        in_r, out_r, prov, sz = _RB_PRICING_PER_1M[m]
        specs.append(
            ModelSpec(
                model_name=m,
                provider=prov,
                api_model_id=m,
                size_label=sz,
                pricing=PricingSnapshot(
                    input_per_1m=in_r,
                    output_per_1m=out_r,
                    effective_date="2024-03-01",
                    source="withmartian/routerbench",
                ),
                available=True,
                is_local=("7b" in m.lower() or "13b" in m.lower()),
                data_residency="local" if ("7b" in m.lower() or "13b" in m.lower()) else "us-cloud",
                context_window=32_768,
            )
        )
    return ModelRegistry(specs)


def _df_to_dataset(sub: pd.DataFrame, models: List[str], name: str, registry: ModelRegistry) -> RoutingDataset:
    queries = [_parse_prompt(p) for p in sub["prompt"].tolist()]
    N = len(sub)
    K = len(models)
    perf = np.zeros((N, K), dtype=np.float64)
    cost = np.zeros((N, K), dtype=np.float64)
    in_tok = np.zeros((N, K), dtype=np.float64)
    out_tok = np.zeros((N, K), dtype=np.float64)
    lat = np.full((N, K), 1.5, dtype=np.float64)

    est_in = np.array([max(1.0, len(q) / 3.6) for q in queries], dtype=np.float64)
    for k, m in enumerate(models):
        perf[:, k] = np.clip(sub[m].to_numpy(dtype=np.float64), 0.0, 1.0)
        c_col = np.maximum(sub[f"{m}|total_cost"].to_numpy(dtype=np.float64), 1e-7)
        cost[:, k] = c_col
        in_tok[:, k] = est_in
        # Infer consistent output tokens so registry.compute_cost matches RouterBench ground-truth total_cost
        sp = registry.get(m)
        in_cost = est_in * sp.pricing.input_per_1m / 1e6
        rem_cost = np.maximum(c_col - in_cost, 0.0)
        out_tok[:, k] = np.clip(rem_cost * 1e6 / max(sp.pricing.output_per_1m, 1e-6), 1.0, 4096.0)
        # Re-scale input tokens slightly only if actual cost was below naive est_in cost
        under = c_col < in_cost
        if np.any(under):
            in_tok[under, k] = np.maximum(1.0, c_col[under] * 1e6 / max(sp.pricing.input_per_1m, 1e-6))
            out_tok[under, k] = 1.0

    return RoutingDataset(
        name=name,
        item_keys=sub["sample_id"].astype(str).tolist(),
        queries=queries,
        scenarios=sub["family"].tolist(),
        task_names=sub["eval_name"].astype(str).tolist(),
        model_names=list(models),
        performance=perf,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency=lat,
        cost=cost,
        raw_model_order=list(models),
    )


@dataclass
class RouterBenchBundle:
    registry: ModelRegistry
    warm_train: RoutingDataset
    warm_val: RoutingDataset
    stream_phases: Dict[str, RoutingDataset]
    frozen_test: RoutingDataset
    cost_scale_warm_p95: float
    leakage_audit: Dict[str, int]
    manifest_status: Dict[str, object]

    def build_stream(self, mode: str = "blocks", seed: int = 42) -> Tuple[RoutingDataset, List[Tuple[str, int, int]]]:
        rng = np.random.default_rng(seed)
        phase_order = ["R0_general", "R1_arc_reasoning", "R2_code_and_other", "R3_multilingual_zh"]
        if mode == "blocks":
            parts, bounds, cursor = [], [], 0
            for pname in phase_order:
                ds = self.stream_phases[pname]
                perm = rng.permutation(ds.n_queries)
                parts.append(ds.subset(perm))
                bounds.append((pname, cursor, cursor + ds.n_queries))
                cursor += ds.n_queries
            return RoutingDataset.concat(parts, name=f"rb_stream_blocks_s{seed}"), bounds
        all_ds = RoutingDataset.concat([self.stream_phases[p] for p in phase_order], name="rb_stream_all")
        perm = rng.permutation(all_ds.n_queries)
        return all_ds.subset(perm), [("interleaved_all", 0, all_ds.n_queries)]


def load_routerbench(
    data_root: Path = Path("data/routerbench"),
    split_seed: int = 42,
    n_warm: int = 4500,
    n_test: int = 3500,
) -> RouterBenchBundle:
    """Load and partition RouterBench 0-shot with strict zero-leakage deduplication.

    Splits:
      - warm_train (80% of n_warm) & warm_val (20%): sampled from general families
        (hellaswag, mmlu, winogrande, gsm8k).
      - stream_phases (~4,500 queries): 4 domain-shift phases (R0_general, R1_arc_reasoning,
        R2_code_and_other, R3_multilingual_zh) supporting both blocks and interleaved drift.
      - frozen_test (n_test): untouched held-out prompts spanning all families with
        STRICTLY 0 normalized-query overlap against warm_train, warm_val, and stream.
    """
    pkl_path = data_root / "routerbench_0shot.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing RouterBench file: {pkl_path}")
    # Pin independently of the adjacent, potentially replaced manifest.
    with pkl_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d":
            raise ValueError("Untrusted RouterBench pickle digest")
        source.seek(0)
        df = pd.read_pickle(source)
    models = list(ROUTERBENCH_MODELS)
    df = df.dropna(subset=models + [f"{m}|total_cost" for m in models]).copy()
    df["parsed_prompt"] = [_parse_prompt(p) for p in df["prompt"].tolist()]
    df["norm_query"] = [_normalize_query(p) for p in df["parsed_prompt"].tolist()]
    df["family"] = [_coarse_family(e) for e in df["eval_name"].tolist()]

    n_before = len(df)
    df = df.drop_duplicates(subset=["norm_query"], keep="first").reset_index(drop=True)
    n_dups_removed = n_before - len(df)

    rng = np.random.default_rng(split_seed)
    registry = _build_registry_from_df(df, models)

    warm_families = {"hellaswag", "mmlu", "winogrande", "gsm8k"}
    df_warm_cand = df[df["family"].isin(warm_families)].copy().reset_index(drop=True)
    df_arc = df[df["family"] == "arc_challenge"].copy().reset_index(drop=True)
    df_code_oth = df[df["family"].isin({"mbpp_code", "other_reasoning"})].copy().reset_index(drop=True)
    df_zh = df[df["family"] == "multilingual_zh"].copy().reset_index(drop=True)

    # Shuffle deterministically and carve untouched frozen_test first
    p_warm = rng.permutation(len(df_warm_cand))
    p_arc = rng.permutation(len(df_arc))
    p_co = rng.permutation(len(df_code_oth))
    p_zh = rng.permutation(len(df_zh))

    n_te_arc = min(350, len(df_arc) // 4)
    n_te_co = min(350, len(df_code_oth) // 4)
    n_te_zh = min(350, len(df_zh) // 4)
    n_te_warm = n_test - (n_te_arc + n_te_co + n_te_zh)

    df_test = pd.concat(
        [
            df_warm_cand.iloc[p_warm[:n_te_warm]],
            df_arc.iloc[p_arc[:n_te_arc]],
            df_code_oth.iloc[p_co[:n_te_co]],
            df_zh.iloc[p_zh[:n_te_zh]],
        ],
        ignore_index=True,
    )

    rem_warm = p_warm[n_te_warm:]
    df_warm_all = df_warm_cand.iloc[rem_warm[:n_warm]].reset_index(drop=True)
    n_val = int(round(0.20 * len(df_warm_all)))
    df_val = df_warm_all.iloc[:n_val].reset_index(drop=True)
    df_tr = df_warm_all.iloc[n_val:].reset_index(drop=True)

    # 4 balanced domain-shift stream phases
    df_r0 = df_warm_cand.iloc[rem_warm[n_warm : n_warm + 1200]].reset_index(drop=True)
    df_r1 = df_arc.iloc[p_arc[n_te_arc : n_te_arc + 1100]].reset_index(drop=True)
    df_r2 = df_code_oth.iloc[p_co[n_te_co : n_te_co + 1100]].reset_index(drop=True)
    df_r3 = df_zh.iloc[p_zh[n_te_zh : n_te_zh + 1100]].reset_index(drop=True)

    df_stream_all = pd.concat([df_r0, df_r1, df_r2, df_r3], ignore_index=True)
    s_tr = set(df_tr["norm_query"])
    s_val = set(df_val["norm_query"])
    s_st = set(df_stream_all["norm_query"])
    s_te = set(df_test["norm_query"])
    leakage_audit = {
        "raw_duplicates_removed": int(n_dups_removed),
        "warm_train_vs_warm_val": len(s_tr & s_val),
        "warm_train_vs_stream": len(s_tr & s_st),
        "warm_train_vs_frozen_test": len(s_tr & s_te),
        "warm_val_vs_stream": len(s_val & s_st),
        "warm_val_vs_frozen_test": len(s_val & s_te),
        "stream_vs_frozen_test": len(s_st & s_te),
    }
    for k, v in leakage_audit.items():
        if k != "raw_duplicates_removed":
            assert v == 0, f"RouterBench leakage detected in {k}: {v}"

    warm_train = _df_to_dataset(df_tr, models, "rb_warm_train", registry)
    warm_val = _df_to_dataset(df_val, models, "rb_warm_val", registry)
    stream_phases = {
        "R0_general": _df_to_dataset(df_r0, models, "R0_general", registry),
        "R1_arc_reasoning": _df_to_dataset(df_r1, models, "R1_arc_reasoning", registry),
        "R2_code_and_other": _df_to_dataset(df_r2, models, "R2_code_and_other", registry),
        "R3_multilingual_zh": _df_to_dataset(df_r3, models, "R3_multilingual_zh", registry),
    }
    frozen_test = _df_to_dataset(df_test, models, "rb_frozen_test", registry)
    cost_scale_warm_p95 = float(np.percentile(warm_train.cost, 95))

    return RouterBenchBundle(
        registry=registry,
        warm_train=warm_train,
        warm_val=warm_val,
        stream_phases=stream_phases,
        frozen_test=frozen_test,
        cost_scale_warm_p95=cost_scale_warm_p95,
        leakage_audit=leakage_audit,
        manifest_status=verify_routerbench_manifest(data_root),
    )
