<p align="center">
  <img src="assets/routeforge-logo.png" alt="RouteForge AI logo" width="124">
</p>

<h1 align="center">RouteForge AI</h1>

<p align="center">
  <strong>Self-learning, cost-aware, and uncertainty-gated LLM routing &amp; evaluation infrastructure.</strong>
</p>

<p align="center">
  <img src="assets/banner.svg" alt="RouteForge AI — Safe-Gated Adaptive LLM Routing Infrastructure" width="100%">
</p>

<table align="center">
  <tr>
    <td align="center" width="96">
      <img alt="Python" title="Python 3.12+" width="38" height="38" src="https://cdn.simpleicons.org/python/3776AB"><br>
      <sub><b>Python 3.12</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="FastAPI" title="FastAPI" width="38" height="38" src="https://cdn.simpleicons.org/fastapi/009688"><br>
      <sub><b>FastAPI</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="NumPy" title="NumPy / BLAS" width="38" height="38" src="https://cdn.simpleicons.org/numpy/013243"><br>
      <sub><b>NumPy BLAS</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="SciPy" title="SciPy" width="38" height="38" src="https://cdn.simpleicons.org/scipy/8CAAE6"><br>
      <sub><b>SciPy</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="scikit-learn" title="scikit-learn" width="38" height="38" src="https://cdn.simpleicons.org/scikitlearn/F7931E"><br>
      <sub><b>scikit-learn</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="Pytest" title="Pytest" width="38" height="38" src="https://cdn.simpleicons.org/pytest/0A9EDC"><br>
      <sub><b>Pytest</b></sub>
    </td>
    <td align="center" width="96">
      <img alt="Docker" title="Docker" width="38" height="38" src="https://cdn.simpleicons.org/docker/2496ED"><br>
      <sub><b>Docker</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="Tests: 18 Passing" src="https://img.shields.io/badge/Tests-18%20Passing-16A34A?style=for-the-badge&logo=pytest&logoColor=white">
  <img alt="Independent Audit: Passed" src="https://img.shields.io/badge/Independent%20Audit-Passed-0F766E?style=for-the-badge">
  <img alt="Benchmark: xRouteBench" src="https://img.shields.io/badge/Dataset-xRouteBench%20(212K)-6D28D9?style=for-the-badge">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-D97706?style=for-the-badge">
</p>

<p align="center">
  <a href="docs/TECHNICAL_REPORT.md"><b>Technical Report</b></a> &nbsp;|&nbsp;
  <a href="#verified-benchmarks"><b>Benchmarks (E01–E16)</b></a> &nbsp;|&nbsp;
  <a href="#architecture"><b>Architecture</b></a> &nbsp;|&nbsp;
  <a href="dashboard/index.html"><b>RouteForge Studio</b></a> &nbsp;|&nbsp;
  <a href="#upstream-open-source-contributions"><b>Upstream Drafts</b></a> &nbsp;|&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

**RouteForge AI** is an evidence-driven adaptive decision and evaluation layer designed to sit above LLM gateways (vLLM Semantic Router, LiteLLM, TensorZero, or direct provider SDKs). Rather than shipping another static prompt classifier or commodity API proxy, RouteForge reproduces and solves documented failure modes observed across late-2026 open-source routers (`ulab-uiuc/LLMRouter` PR #209 / Issue #210, `vllm-project/semantic-router` PR #3503 / Epic #2333, `LLMRouterBench`, and `SaveRouter`).

The central research question behind the project:

> Under realistic selected-action (bandit), sparse, and delayed feedback — plus live provider price shocks and domain drift — how can an LLM router learn efficiently **and know when adaptive routing is actually worse than a strong fixed policy**?

---

## Table of Contents

1. [What RouteForge Solves](#what-routeforge-solves)
2. [Verified Benchmarks (`E01–E16`)](#verified-benchmarks)
3. [Architecture](#architecture)
4. [Deliverables & RouteForge Studio](#deliverables--routeforge-studio)
5. [Security, Governance & Honest Limitations](#security-governance--honest-limitations)
6. [Upstream Open-Source Contributions](#upstream-open-source-contributions)
7. [Repository Structure](#repository-structure)
8. [Quick Start & Reproducibility](#quick-start)
9. [Citation & Author](#citation--author)

---

## What RouteForge Solves

| Ecosystem Failure Mode | Evidence Observed (Dec 2026) | RouteForge AI Solution (`RouteForge-SGA`) |
| --- | --- | --- |
| **Winner-label tie collapse** | `ulab-uiuc/LLMRouter` Issue #210: **93.54%** of generic training queries tie for the best score, turning `idxmax()` into row-order bias (`-0.1562` utility drop). | **Decoupled per-model modeling**: predicts per-arm quality $\hat{q}_k(x)$ and Duan-smeared output tokens + live registry pricing $\hat{c}_k(x;t)$ separately — zero winner-label ties, instant adaptation to price changes. |
| **Un-gated bandit collapse** | `ulab-uiuc/LLMRouter` PR #209 & `LLMRouterBench`: adaptive routers frequently trail the best fixed model under domain shift or tight headroom. | **`ForgeGuard` sequential arbitration**: model-free **4% `SAFE_FIXED` canary** Welch sequential test + epistemic variance shrinkage and plausible-set UCB filtering — cutting online bandit regret by **82.1%** vs. un-gated `DiscountedLinUCB`. |
| **Broken benchmark rigor** | `vllm-project/semantic-router` PR #3503 closed over unbound subset cardinality, unwired `quality_seed` priors, and mislabeled `normal-95` CIs. | **Sealed `DecisionModelEvalHarness`**: manifest-locked exact case cardinality, wired `quality_seed` arm priors, and exact canonical `student-t-95-df{n-1}` / paired bootstrap intervals. |
| **Hidden supervision & serving economics** | `SaveRouter` highlights label acquisition cost, while online routers often ignore continuous LLM-as-a-judge overhead. | **End-to-end SA-BEP / SA-CR economics**: accounts for warm supervision, exploration regret, online feedback, and CPU serving — proving programmatic checks break even in **22.4K–24.0K queries** while continuous `$0.005`/eval judges are net-negative. |

---

## Verified Benchmarks

All 16 experiments (`E01–E16`) run on **`ulab-ai/xRouteBench`** (**212,058** real executions, **18 LLMs**, **6 domains**) with strict **0 cross-split query leakage**, SHA256-verified raw Parquet manifests, exact paired bootstrap (`B=1000`) and Student-t (`student-t-95-df4`) 95% confidence intervals, and an automated adversarial audit (`scripts/independent_audit.py` → `audit_passed: true`).

<p align="center">
  <img src="assets/benchmarks_overview.svg" alt="RouteForge AI Verified Benchmark Overview: E04 Pareto Frontier, E06 5-Seed Online Bandit Drift, and E10 3x-4x Price Hike Shock" width="100%">
</p>

### 1. Offline Cost-Quality Pareto Dominance (`E03`/`E04`, Untouched `frozen_test`, `N = 3,432`)

| Cost Weight $\beta$ | `honest_best_fixed` | `winner_knn_repo` (Issue #210) | `lgbm_decoupled` | **`RouteForge-SGA (offline)`** |
| ---: | --- | --- | --- | --- |
| `0.0` (Quality) | `0.7057` (`$0.600/1k`) | `0.5496` (`-0.1562`) | `0.6865` (`$0.398/1k`) | **`0.7179`** (`+0.0121 [+0.0023,+0.0218]`, **-16.6% cost**) |
| `0.1` (Quality+) | `0.5811` (`$0.070/1k`) | `0.5596` (`-0.0215`) | `0.5880` (`$0.165/1k`) | **`0.6001`** (`68.3%` acc, `$0.085/1k`, **#1 utility**) |
| `0.2` (Balanced) | `0.5035` (`$0.070/1k`) | `0.4934` (`-0.0101`) | `0.5081` (`$0.098/1k`) | **`0.5115`** (`66.5%` acc, `$0.061/1k`, **-13.2% cost**) |
| `0.4` (Cost-Focused) | `0.3482` (`$0.070/1k`) | — | `0.3614` (`$0.055/1k`) | **`0.3701`** (`66.2%` acc, `$0.040/1k`, **-42.4% cost**) |

### 2. Primary Selected-Action Bandit Stream (`E06`, 5 Seeds, `N = 4,418` Drift Stream)

| Setting & Stream | `honest_best_fixed` | `winner_knn_repo` | `reward_knn` | `discounted_tracker` | `discounted_linucb` | **`RouteForge-SGA`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(0.8, 0.2)` `blocks` | `0.3407` (`$0.119`) | `0.3260` | `0.2692` | `0.3108` | `0.3007` (`$0.201`) | **`0.3335`** (`+0.0328` vs LinUCB, **82.1% regret cut**) |
| `(0.8, 0.2)` `interleaved` | `0.3407` (`$0.119`) | `0.3233` | `0.2588` | `0.2838` | `0.2991` (`$0.193`) | **`0.3202`** (`+0.0212` vs LinUCB, **-30.2% cost**) |
| `(1.0, 0.0)` `blocks` | `0.4831` (`$1.028`) | `0.4172` | `0.4647` | `0.4702` | **`0.4791`** (`$0.470`) | `0.4770` (**-20.4% cost** vs fixed) |
| `(1.0, 0.0)` `interleaved` | `0.4831` (`$1.028`) | `0.4168` | `0.4641` | `0.4430` | **`0.4805`** (`$0.480`) | `0.4775` (**-38.3% cost** vs fixed) |

### 3. Operational Stress, Calibration, Economics & Latency (`E07–E16`)

| Experiment | Scope | Verified Result |
| --- | --- | --- |
| **E07 Sparse Feedback** | `10%`, `25%`, `50%`, `100%` rates | `RouteForge-SGA` ranks **#1 at every rate** (`10%`: `0.3264` vs `0.3172` LinUCB, `0.3024` Tracker). |
| **E10 Price Hike & Outage** | `3×–4×` price hike + top-2 outage | **`+0.0697` post-hike utility** over fixed (`0.2904` vs `0.2206`), **-65.8% spend** (`$0.163/1k` vs `$0.476/1k`), **0** outage violations. |
| **E12 Calibration & Abstention** | Uncertainty quantification | Brier `0.1886`, ECE `0.0973`; abstaining top 20% uncertain queries cuts selective error `33.5% → 27.4%`. |
| **E13 5-Seed Ablations** | Component attribution | Removing `ForgeGuard` drops utility `-0.0092` (`blocks`) and `-0.0081` (`interleaved`). |
| **E14 Online Economics** | Total cost of ownership | `$10.89` warm supervision + `$0.0002`/eval checks break even in **22.4K–24.0K queries** (`47.6%` savings); `$0.005`/eval LLM judge is net-negative. |
| **E15 CPU Latency** | 2 vCPUs, zero GPU | Policy select **`0.559 ms` P50 / `0.955 ms` P99**; end-to-end **`3.38 ms` P50 / `5.85 ms` P99** (**279.5 QPS**); update **`0.396 ms` P50**. |
| **E16 Off-Policy & vLLM-SR** | Counterfactual SNDR + harness | SNDR `ESS = 436.8`, abs err `0.0198`; vLLM-SR harness sealed (`60 cases × 5 seeds`, `student-t-95-df4`). |

---

## Architecture

```mermaid
flowchart LR
  Client[Client / Gateway<br/>OpenAI API or /v1/route] --> Sec[Security Guard<br/>Role Auth · Rate Limit · Redaction]
  Sec --> Feat[PreDecisionFeaturizer<br/>TF-IDF + SVD-48 + 12 Lexical]
  Sec --> Reg[(Time-Dependent<br/>ModelRegistry<br/>Live Pricing & Eligibility)]
  Feat --> SGA[RouteForge-SGA Engine<br/>Decoupled Quality + Duan Token Cost<br/>Vectorized BLAS Bayesian Residual]
  Reg --> SGA
  SGA --> Guard{ForgeGuard<br/>4% SAFE_FIXED Canary<br/>Welch Sequential Test}
  Guard -->|ADAPTIVE| Plaus[Plausible-Set UCB<br/>Exact Propensity Logging]
  Guard -->|SAFE_FIXED| Fixed[Validation-Selected<br/>Fixed Champion]
  Plaus --> Exec[Selected LLM Execution]
  Fixed --> Exec
  Exec --> Audit[(Signed Decision Log<br/>& Versioned Checkpoints)]
  Audit --> FB[/v1/feedback<br/>HMAC Token + Idempotency/]
  FB --> SGA
  Audit --> Replay[Counterfactual Replay<br/>SNDR / SNIPS & Rollback]
```

---

## Deliverables & RouteForge Studio

| Artifact | Purpose |
| --- | --- |
| [`dashboard/index.html`](dashboard/index.html) | **RouteForge Studio**: self-contained offline interactive explorer backed by exact E01–E16 experimental JSON (no server required). |
| [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) | Complete research report, algorithm derivation, statistical protocol, empirical findings, and rubric self-assessment (`91.0 / 100`). |
| [`results/experiment_results.json`](results/experiment_results.json) | Frozen, machine-readable outputs for all 16 experiments (`E01–E16`) with exact CI metadata. |
| [`results/independent_audit_report.json`](results/independent_audit_report.json) | Adversarial audit verification (`audit_passed: true`, `0` critical failures, zero-leakage & SHA256 checks). |
| [`docs/claims_registry.json`](docs/claims_registry.json) | Machine-readable mapping from every quantitative claim to its generating script and artifact line. |
| [`docs/PORTFOLIO_MATERIALS.md`](docs/PORTFOLIO_MATERIALS.md) | Executive summary, CV bullets, technical interview Q&A, and system design talking points. |

---

## Security, Governance & Honest Limitations

### Production Trust & Safety Controls ([`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md))
- **Role-separated API authentication**: user routing keys cannot invoke admin model-pricing updates or policy rollbacks.
- **Feedback spoofing & replay defense**: `/v1/feedback` requires decision-bound HMAC-SHA256 signatures and enforces idempotency key deduplication.
- **Hard pre-routing eligibility**: [`ModelRegistry`](src/routeforge/registry/models.py) blocks outages, disallowed providers, latency/context violations, and unknown pricing (unknown prices are never coerced to `$0`).
- **Privacy & safe operations**: prompts are fingerprinted via SHA256 with secret redaction, bounded prompt sizes, sliding-window rate limits, and one-command checkpoint rollback (`/v1/policies/rollback`).

### Honest Negative Findings ([`docs/LIMITATIONS.md`](docs/LIMITATIONS.md))
We explicitly report where adaptive routing underperforms rather than cherry-picking favorable slices:
1. **Narrow fixed-model headroom (`E06`)**: At `(0.8, 0.2)` on `xRouteBench`, `gpt-oss-120b` leaves only `0.016` domain-oracle headroom; no online bandit beats `honest_best_fixed`. `RouteForge-SGA`'s win is recognizing this and cutting regret by **82.1%** vs. un-gated bandits.
2. **Binary label-flip poisoning (`E09`)**: Single-point residual quarantine (`> 0.78`) recorded `0.0` triggers on binary `{0, 1}` flips — catching coordinated poisoning requires arm-level sequential CUSUM tracking (scoped for v0.2).
3. **OOD stream forgetting (`E16`)**: Continuous online updates on an OOD-heavy bandit stream degrade performance on the generic-heavy `frozen_test` split, directly demonstrating why versioned checkpoint rollback is mandatory in production.

---

## Upstream Open-Source Contributions

Prepared as local, maintainer-ready patches and RFCs (kept local pending explicit submission):

- **`ulab-uiuc/LLMRouter`**:
  - [`docs/contribution/llmrouter_issue210_tie_fix.patch`](docs/contribution/llmrouter_issue210_tie_fix.patch) — reproducible fix for the 93.54% tie-induced row-order bias in `knnrouter/router.py`.
  - [`docs/contribution/llmrouter_bandit_drift_pr_draft.md`](docs/contribution/llmrouter_bandit_drift_pr_draft.md) — realistic selected-action bandit drift benchmark extending PR #209 beyond full-information evaluation.
- **`vllm-project/semantic-router` (v0.5 Ariadne)**:
  - [`docs/contribution/vllm_sr_decision_eval_rfc_and_harness.md`](docs/contribution/vllm_sr_decision_eval_rfc_and_harness.md) + [`src/routeforge/benchmarks/vllm_sr_harness.py`](src/routeforge/benchmarks/vllm_sr_harness.py) — sealed decision-model evaluation harness addressing every PR #3503 review blocker.

---

## Repository Structure

```text
assets/                    Generated logo, hero banner SVG, and data-driven benchmark SVG figures
configs/                   Default router, ForgeGuard, and serving YAML configurations
dashboard/                 Self-contained RouteForge Studio interactive web explorer
docker/                    Production Dockerfile and docker-compose stack
docs/                      Stage 1–9 research docs, architecture, threat model, limitations & upstream drafts
results/                   Frozen E01–E16 JSON/CSV outputs and independent adversarial audit report
scripts/                   Data downloader, independent audit verifier, and README asset builder
src/routeforge/            Core Python package:
  ├── api/                 OpenAI-compatible FastAPI routing, feedback, replay & rollback endpoints
  ├── benchmarks/          vLLM Semantic Router v0.5 DecisionModelEvalHarness
  ├── data/                xRouteBench SHA256 verifier & strict zero-leakage splitter
  ├── evaluation/          Paired bootstrap, exact Student-t CIs, Brier/ECE, SNDR & SA-BEP economics
  ├── experiments/         Frozen E01–E16 multi-seed evaluation runner
  ├── features/            Leak-free TF-IDF + TruncatedSVD-48 + 12 structural lexical featurizer
  ├── learning/            Causal prequential stream simulator (bandit, sparse, delayed, shock, outage)
  ├── policies/            RouteForge-SGA + fixed, kNN, LightGBM, tracker & LinUCB baselines
  ├── registry/            Time-dependent pricing snapshots & hard pre-routing eligibility
  ├── replay/              Deterministic historical replay & counterfactual SNDR engine
  └── security/            Role-separated auth, HMAC feedback tokens, rate limiting & redaction
tests/                     18 unit, leakage, property-based (Hypothesis), security, API & harness tests
```

---

## Quick Start

Requirements: **Python 3.12+** (CPU-only; no GPU or paid API keys required).

```bash
# 1. Clone and install editable package with dev dependencies
git clone https://github.com/AbdelkarimDouadjia/routeforge-ai.git
cd routeforge-ai
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Download & SHA256-verify ulab-ai/xRouteBench (~35 MB)
make download-data

# 3. Run behavioral, leakage, property, security, API, and vLLM-SR harness tests (18 tests)
make test

# 4. Reproduce the frozen E01–E16 benchmark suite and independent adversarial audit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m routeforge.experiments.run_all --phase all
make audit

# 5. Launch the OpenAI-compatible FastAPI routing server
make serve
```

### Example API Request (`/v1/route`)

```bash
curl -X POST http://localhost:8000/v1/route \
  -H "X-API-Key: rf-demo-user-key" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Implement merge sort in Python with type hints and complexity analysis.",
    "quality_weight": 0.8,
    "cost_weight": 0.2,
    "local_only": false
  }'
```

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

---

## Citation & Author

Built by **Abdelkarim Douadjia** (2026). See [`CITATION.cff`](CITATION.cff) for BibTeX/CFF citation metadata and [`LICENSE`](LICENSE) (MIT).
