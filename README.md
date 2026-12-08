# RouteForge AI

**Self-learning, cost-aware, and uncertainty-gated LLM routing & evaluation infrastructure.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 18 Passing](https://img.shields.io/badge/Tests-18%20Passing-brightgreen.svg)](tests/)
[![Independent Audit: Passed](https://img.shields.io/badge/Independent%20Audit-Passed-0f766e.svg)](results/independent_audit_report.json)

RouteForge AI is an evidence-driven adaptive decision and evaluation layer designed to sit above LLM gateways (vLLM, LiteLLM, TensorZero, or direct provider SDKs). Rather than building another static prompt classifier or commodity API proxy, RouteForge directly tackles four documented failure modes observed across late-2026 open-source routers (`ulab-uiuc/LLMRouter` PR #209 / Issue #210, `vllm-project/semantic-router` PR #3503 / Epic #2333, `LLMRouterBench`, and `SaveRouter`):

1. **Eliminates 93.5% Winner-Label Tie Collapse**: Decouples per-model quality prediction $\hat{q}_k(x)$ from Duan-smeared output-token & live-registry cost estimation $\hat{c}_k(x; t)$ — removing row-order `idxmax()` bias and adapting instantly to provider price shifts with zero retraining.
2. **Uncertainty-Gated Hierarchical Bandit (`RouteForge-SGA`)**: Learns online from realistic **selected-action (bandit), sparse, and delayed feedback** in vectorized BLAS (**0.56 ms P50** policy selection, **3.38 ms P50 / 5.85 ms P99** end-to-end on 2 CPU cores, zero GPU).
3. **Knows When *Not* to Route (`ForgeGuard`)**: Uses model-free 4% canary Welch sequential arbitration against the validation-selected fixed champion to detect when contextual routing hurts under shift or narrow headroom — slashing online bandit regret by **82.1%** vs. un-gated `DiscountedLinUCB`.
4. **Honest Total Economics & Production Governance**: Extends SaveRouter's SA-BEP/SA-CR to online judge + exploration + CPU costs, with role-separated auth, HMAC decision-bound idempotent feedback, prompt redaction, counterfactual SNDR replay, and checkpoint rollback.

---

## Verified Empirical Highlights (`ulab-ai/xRouteBench`, 212,058 Executions, 18 LLMs, 6 Domains)

All metrics are computed on strict zero-leakage splits (`0` cross-split query overlap), verified against raw Parquet files by `scripts/independent_audit.py` (`audit_passed: true`), with exact paired bootstrap (`B=1000`) and Student-t (`student-t-95-df4`) 95% confidence intervals.

### 1. Offline Cost-Quality Pareto Dominance (`E03`/`E04`, Untouched `frozen_test`, `N = 3,432`)

| Cost Weight $\beta$ | `honest_best_fixed` | `winner_knn_repo` (Issue #210) | `lgbm_decoupled` | **`RouteForge-SGA (offline)`** |
|---:|---|---|---|---|
| `0.0` (Quality) | `0.7057` (`$0.600/1k`) | `0.5496` (`-0.1562`) | `0.6865` (`$0.398/1k`) | **`0.7179`** (`+0.0121 [+0.0023,+0.0218]`, **-16.6% cost**) |
| `0.2` (Balanced) | `0.5035` (`$0.070/1k`) | `0.4934` (`-0.0101`) | `0.5081` (`$0.098/1k`) | **`0.5115`** (`66.5%` acc, `$0.061/1k`, **-13.2% cost**) |
| `0.4` (Cost-Focused) | `0.3482` (`$0.070/1k`) | — | `0.3614` (`$0.055/1k`) | **`0.3701`** (`66.2%` acc, `$0.040/1k`, **-42.4% cost**) |

### 2. Primary Online Bandit Feedback (`E06`, 5 Seeds, `N = 4,418` Drift Stream)

| Setting & Stream | `honest_best_fixed` | `winner_knn_repo` | `reward_knn` | `discounted_tracker` | `discounted_linucb` | **`RouteForge-SGA`** |
|---|---:|---:|---:|---:|---:|---:|
| `(0.8, 0.2)` `blocks` | `0.3407` (`$0.119`) | `0.3260` | `0.2692` | `0.3108` | `0.3007` (`$0.201`) | **`0.3335`** (`+0.0328` vs LinUCB, **82% regret cut**) |
| `(0.8, 0.2)` `interleaved` | `0.3407` (`$0.119`) | `0.3233` | `0.2588` | `0.2838` | `0.2991` (`$0.193`) | **`0.3202`** (`+0.0212` vs LinUCB, **-30% cost**) |
| `(1.0, 0.0)` `blocks` | `0.4831` (`$1.028`) | `0.4172` | `0.4647` | `0.4702` | **`0.4791`** (`$0.470`) | `0.4770` (`-20.4%` cost vs fixed) |
| `(1.0, 0.0)` `interleaved` | `0.4831` (`$1.028`) | `0.4168` | `0.4641` | `0.4430` | **`0.4805`** (`$0.480`) | `0.4775` (`-38.3%` cost vs fixed) |

### 3. Additional Verified Findings (`E07–E16`)
- **Sparse Feedback (`E07`)**: `RouteForge-SGA` ranks **#1 across all feedback rates** (`10%`, `25%`, `50%`, `100%`), achieving `0.3264` at 10% feedback vs. `0.3172` (`LinUCB`) and `0.3024` (`Tracker`).
- **Dynamic 3×–4× Price Hike & Provider Outage (`E10`)**: Decoupled `RouteForge-SGA` outperforms `honest_best_fixed` by **`+0.0697` post-hike utility** (`0.2904` vs `0.2206`) with **65.8% lower spend** (`$0.163/1k` vs `$0.476/1k`) and **0** outage eligibility violations.
- **CPU Latency (`E15`)**: Policy selection **0.559 ms P50 / 0.955 ms P99**; end-to-end **3.38 ms P50 / 5.85 ms P99** (**279.5 QPS** on 2 vCPUs).
- **Online Economics (`E14`)**: `47.6%` serving spend cut breaks even on `$10.89` warm supervision + `$0.0002`/eval feedback in **22.4K–24.0K queries** — while proving continuous `$0.005`/eval LLM-as-a-judge pipelines are net-negative.
- **Honest Limitations (`docs/LIMITATIONS.md`)**: We explicitly document narrow-headroom `(0.8, 0.2)` fixed-model dominance, binary label-flip poisoning threshold limits (`E09`), and OOD-stream forgetting on generic-heavy test splits (`E16`).

---

## Quick Start

```bash
# 1. Install
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Download & SHA256-verify ulab-ai/xRouteBench (~35 MB)
make download-data

# 3. Run behavioral, leakage, property, security, API, and vLLM-SR harness tests (18 tests)
make test

# 4. Reproduce the frozen E01-E16 suite and independent adversarial audit
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m routeforge.experiments.run_all --phase all
make audit

# 5. Launch OpenAI-compatible FastAPI routing server
make serve
```

### Example API Call (`/v1/route`)

```bash
curl -X POST http://localhost:8000/v1/route \
  -H "X-API-Key: rf-demo-user-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Implement merge sort in Python with type hints.", "quality_weight": 0.8, "cost_weight": 0.2, "local_only": false}'
```

---

## Repository Map & Research Documentation

- `src/routeforge/` — Core Python package (`registry/`, `features/`, `data/`, `policies/`, `learning/`, `evaluation/`, `replay/`, `security/`, `benchmarks/`, `api/`, `experiments/`).
- `dashboard/index.html` — Interactive **RouteForge Studio** backed by real E01–E16 experiment data.
- `docs/TECHNICAL_REPORT.md` — Full research report, methodology, results, and rubric self-assessment.
- `docs/RESEARCH_LANDSCAPE.md`, `docs/COMPETITIVE_ANALYSIS.md`, `docs/ISSUE_AND_PR_AUDIT.md`, `docs/OPPORTUNITY_RANKING.md`, `docs/NOVELTY_ASSESSMENT.md` — Stage 1 research & GitHub archaeology.
- `docs/EXPERIMENT_PROTOCOL.md`, `docs/BASELINE_RESULTS.md`, `docs/EXPERIMENT_REGISTRY.md`, `docs/claims_registry.json`, `docs/LIMITATIONS.md` — Frozen protocol, verified results, claims registry & negative findings.
- `docs/contribution/` — Ready-to-review local upstream PR drafts & patches for `ulab-uiuc/LLMRouter` and `vllm-project/semantic-router` v0.5.
- `docs/ARCHITECTURE.md`, `docs/THREAT_MODEL.md`, `docs/REPRODUCIBILITY.md`, `docs/PORTFOLIO_MATERIALS.md`, `docs/PROGRESS.md`.
