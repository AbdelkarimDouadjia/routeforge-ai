<p align="center">
  <img src="assets/routeforge-logo.png" alt="RouteForge AI logo" width="124">
</p>

<h1 align="center">RouteForge AI</h1>

<p align="center">
  <strong>Cost-aware LLM routing and evaluation under partial feedback.</strong>
</p>

<p align="center">
  <img src="assets/banner.svg" alt="RouteForge AI — Safe-Gated Adaptive LLM Routing Infrastructure" width="100%">
</p>

## Phase 3 local research

**Milestone 2.** A harmful challenger looked better in all 200 selective-feedback simulations. Read the [mechanism](docs/research/SELECTIVE_FEEDBACK.md), [registered synthetic follow-up and failure cases](docs/research/NEGATIVE_FINDINGS.md), and [matched label economics](docs/research/ADAPTATION_VALUE.md). Automatic switching remains disabled. [Operating modes and settlement limits](docs/SETTLEMENT.md)

**When is it worth buying feedback?** On the historical cost-aware streams, PriceAwareFixed led the frozen controls on xRouteBench and frozen SGA led on RouterBench. An early disagreement pilot never beat the best frozen mean. [Reproduced controls and pilot](docs/PHASE3_EXPERIMENT.md) � [Local setup](docs/LOCAL_SETUP.md) � [Current handover](docs/PROJECT_HANDOVER.md)

The API now separates routing from execution, recovers committed learner state and keeps automatic strategy switching off. [Failure tests](docs/PHASE3_SAFETY.md) show why selective feedback breaks the former safety interpretation. [Matched local inference](docs/LOCAL_BENCHMARK.md) found no accuracy gain from online updates. These are exploratory findings.

## Historical Phase 2 portfolio

The following graphics, counts and measurements describe the December 8 snapshot. The current [claims registry](docs/claims_registry.json) qualifies them. Competitor names refer to local analogues unless otherwise verified. Prior use of both datasets precludes fresh confirmation.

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
      <img alt="SQLite" title="SQLite WAL" width="38" height="38" src="https://cdn.simpleicons.org/sqlite/003B57"><br>
      <sub><b>SQLite WAL</b></sub>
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
  <a href="https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/workflows/ci.yml">
    <img alt="RouteForge CI" src="https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/workflows/ci.yml/badge.svg?branch=v0.2-phase2">
  </a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Phase 2 Audit: 23/23 Passed" src="https://img.shields.io/badge/Phase%202%20Audit-23%2F23%20Passed-0F766E?style=flat-square">
  <img alt="Benchmarks: xRouteBench + RouterBench" src="https://img.shields.io/badge/Benchmarks-xRouteBench%20%2B%20RouterBench-6D28D9?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-D97706?style=flat-square">
</p>

<p align="center">
  <a href="docs/TECHNICAL_REPORT.md"><b>Technical Report</b></a> &nbsp;|&nbsp;
  <a href="#verified-benchmarks-v02-phase-2"><b>Benchmarks (v0.2)</b></a> &nbsp;|&nbsp;
  <a href="#real-local-multi-llm-live-execution"><b>Live Local LLM Demo</b></a> &nbsp;|&nbsp;
  <a href="#architecture"><b>Architecture</b></a> &nbsp;|&nbsp;
  <a href="dashboard/index.html"><b>RouteForge Studio</b></a> &nbsp;|&nbsp;
  <a href="#upstream-open-source-contributions"><b>Upstream Patches</b></a> &nbsp;|&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

**RouteForge AI** (`v0.2` on `v0.2-phase2`; v0.1 preserved on `main @ b6e34ff`) is an evidence-driven adaptive decision and evaluation layer designed to sit above LLM gateways (vLLM Semantic Router, LiteLLM, TensorZero, Ollama, or OpenAI-compatible inference servers). Rather than shipping another static prompt classifier, RouteForge reproduces and solves documented failure modes across late-2026 open-source routers (`ulab-uiuc/LLMRouter` PR #209 / Issue #210, `vllm-project/semantic-router` PR #3503 / Epic #2333, `OrcaRouter`, `BaRP`, `WISERouter`, `ZeroRouter`, `ConservativeLinUCB`, and `SaveRouter`).

The central research question behind the project:

> Under realistic selected-action (bandit), sparse, delayed/out-of-order, and adversarial feedback — plus live provider price shocks and domain drift — how can an LLM router learn safely **and guarantee minimax non-inferiority when a fixed policy sits near the Pareto ceiling while still capturing large contextual gains when model specialization is strong**?

---

## Table of Contents

1. [What RouteForge AI v0.2 Solves](#what-routeforge-ai-v02-solves)
2. [Verified Benchmarks (v0.2 Phase 2)](#verified-benchmarks-v02-phase-2)
3. [Real Local Multi-LLM Live Execution](#real-local-multi-llm-live-execution)
4. [Architecture](#architecture)
5. [Deliverables & RouteForge Studio](#deliverables--routeforge-studio)
6. [Security, Persistence & Honest Limitations](#security-persistence--honest-limitations)
7. [Upstream Open-Source Contributions](#upstream-open-source-contributions)
8. [Repository Structure](#repository-structure)
9. [Quick Start & Reproducibility](#quick-start)
10. [Citation & Author](#citation--author)

---

## What RouteForge AI v0.2 Solves

| Failure Mode | Empirical Evidence | RouteForge AI v0.2 Solution |
| --- | --- | --- |
| **Un-gated adaptive collapse across regimes** | Aggressive bandits (`OrcaRouter`, `BaRP`, `WISERouter`, `DiscountedLinUCB`) lose `-0.010` to `-0.102` when a strong cheap fixed model dominates (`xRouteBench (0.8,0.2)` / `RouterBench (1.0,0.0)`), while static policies forfeit `+0.064–0.079` when specialization is strong (`RouterBench (0.8,0.2)`). | **Experimental `RouteForge-Meta v0.2`**: arbitrates `{PRICE_AWARE_FIXED, FROZEN_OFFLINE_SGA, NONCONTEXTUAL_TRACKER, ONLINE_SGA_BANDIT}` via `warm_val` lift gating + time-paired monitoring — achieving **`-0.0007` worst observed delta vs honest fixed** across all 8 benchmark regimes (`14×` better than `OrcaRouter`, `140×` better than `DiscountedLinUCB`). |
| **Sequential peeking & delayed attribution bugs** | Fixed-horizon Welch `z=1.96` peeking suffers **`37.5%`** null false alarms (`P2_01`), and global mutable strategy state misattributes delayed/jittered feedback. | **Immutable `DecisionEvent` joins + Waudby-Smith & Ramdas (2024) `EmpiricalBernsteinCS`** over Time-Paired Randomized Blocks: **`0.0%` false alarms**, **`100.0%` shift power** (median `130` pairs), `-0.0004` drift at `delay=500, jitter=60`. |
| **OOD catastrophic forgetting & binary poison blindness** | Exponential discounting (`0.998`) erased warm-start weights on OOD streams (`65.4%` post-stream test acc), and single-point thresholds caught `0.0` binary `{0,1}` label flips. | **Cumulative decoupled Bayesian ridge (`gamma_ctx=1.0`) + exact Bernoulli-LLR Page-CUSUM**: lifts post-stream test accuracy to **`70.3%`** (`xRouteBench`) / **`75.0%`** (`RouterBench`) and quarantines **`132.7`** (`Meta`) / **`49.7`** (`SGA`) binary flips at **`0.0` clean FP**. |
| **Winner-label tie collapse & hidden supervision cost** | `LLMRouter` Issue #210 (`93.54%` ties → `-0.1562` utility drop) and hidden continuous LLM-judge costs. | **Decoupled per-model quality + live token-pricing** (`#1` 2D Pareto HV on both corpora) + **corrected per-rate SA-BEP economics** proving `25%` sampling at `$0.0002`/eval breaks even in **`34.2K` queries**, while `$0.005`/eval judges stay net-negative at every rate. |

---

## Verified Benchmarks (v0.2 Phase 2)

> **Experimental Scope Distinction**: All `P2_01`–`P2_11` multi-seed tables replay real cached LLM outputs/costs from **`ulab-ai/xRouteBench`** (212,058 executions, 18 LLMs) and independent external **`withmartian/routerbench`** (36,497 complete prompts, 11 proprietary & open LLMs, 86 tasks) — both SHA256-verified in CI with **0 cross-split text overlap** — combined with simulated operational shocks. Real live local LLM execution is reported separately in [Real Local Multi-LLM Live Execution](#real-local-multi-llm-live-execution). All historical v0.1 outputs (`E01–E16`) are preserved untouched in [`results/v0.1/`](results/v0.1/).

<p align="center">
  <img src="assets/benchmarks_overview.svg" alt="RouteForge AI Verified Benchmark Overview" width="100%">
</p>

### 1. Cross-Benchmark 12-Policy Online Bandit Suite (`P2_02` & `P2_03`, 5 Seeds, `student-t-95-df4`)

Selected-action bandit utility ($\Delta$ vs. `honest_best_fixed` in parentheses) across all 8 `(benchmark × objective × stream_mode)` cells:

| Policy | xRB `(0.8,0.2)` blk | xRB `(0.8,0.2)` int | xRB `(1.0,0.0)` blk | xRB `(1.0,0.0)` int | RB `(0.8,0.2)` blk | RB `(0.8,0.2)` int | RB `(1.0,0.0)` blk | RB `(1.0,0.0)` int | **Worst-Case $\Delta$** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `honest_best_fixed` | `0.3407` | `0.3407` | `0.4831` | `0.4831` | `0.4643` | `0.4643` | `0.7591` | `0.7591` | `0.0000` |
| `price_aware_fixed` | `0.3460` (`+0.0054`) | `0.3460` (`+0.0054`) | `0.4831` (`0.0000`) | `0.4831` (`0.0000`) | `0.4556` (`-0.0087`) | `0.4556` (`-0.0087`) | `0.7591` (`0.0000`) | `0.7591` (`0.0000`) | `-0.0087` |
| `zero_router_pareto` | `0.3414` (`+0.0007`) | `0.3410` (`+0.0004`) | `0.4848` (`+0.0017`) | `0.4820` (`-0.0011`) | `0.4620` (`-0.0023`) | `0.4619` (`-0.0024`) | `0.7324` (`-0.0267`) | `0.7335` (`-0.0256`) | `-0.0267` |
| `frozen_sga_offline` | `0.3120` (`-0.0287`) | `0.3120` (`-0.0287`) | `0.5007` (`+0.0176`) | `0.5007` (`+0.0176`) | `0.5016` (`+0.0373`) | `0.5016` (`+0.0373`) | `0.7591` (`0.0000`) | `0.7591` (`0.0000`) | `-0.0287` |
| `discounted_tracker` | `0.3108` (`-0.0299`) | `0.2838` (`-0.0568`) | `0.4702` (`-0.0129`) | `0.4430` (`-0.0400`) | `0.5141` (`+0.0498`) | `0.4839` (`+0.0196`) | `0.7462` (`-0.0129`) | `0.7529` (`-0.0062`) | `-0.0568` |
| `discounted_linucb` | `0.3007` (`-0.0399`) | `0.2991` (`-0.0416`) | `0.4791` (`-0.0040`) | `0.4805` (`-0.0026`) | `0.4936` (`+0.0293`) | `0.4806` (`+0.0163`) | `0.6796` (`-0.0795`) | `0.6571` (`-0.1020`) | `-0.1020` |
| `wiserouter_online` | `0.3068` (`-0.0339`) | `0.3241` (`-0.0166`) | `0.4534` (`-0.0297`) | `0.4678` (`-0.0153`) | `0.4894` (`+0.0251`) | `0.4984` (`+0.0340`) | `0.7436` (`-0.0156`) | `0.7425` (`-0.0166`) | `-0.0339` |
| `barp_linear` | `0.3211` (`-0.0195`) | `0.3274` (`-0.0133`) | `0.5013` (`+0.0182`) | `0.4976` (`+0.0145`) | `0.5341` (`+0.0698`) | `0.5412` (`+0.0769`) | `0.7462` (`-0.0129`) | `0.7462` (`-0.0130`) | `-0.0195` |
| `conservative_linucb` | `0.3308` (`-0.0098`) | `0.3293` (`-0.0114`) | `0.5025` (`+0.0194`) | `0.5004` (`+0.0173`) | **`0.5391`** (`+0.0748`) | `0.5389` (`+0.0746`) | `0.7551` (`-0.0040`) | `0.7532` (`-0.0060`) | `-0.0114` |
| `orcarouter_adaptive` | `0.3305` (`-0.0101`) | `0.3324` (`-0.0082`) | **`0.5083`** (`+0.0252`) | **`0.5059`** (`+0.0228`) | `0.5380` (`+0.0737`) | **`0.5432`** (`+0.0789`) | `0.7521` (`-0.0070`) | `0.7517` (`-0.0074`) | `-0.0101` |
| **`routeforge_sga_v02`** | `0.3333` (`-0.0073`) | `0.3324` (`-0.0082`) | `0.4995` (`+0.0165`) | `0.4988` (`+0.0157`) | `0.5310` (`+0.0667`) | `0.5319` (`+0.0676`) | `0.7527` (`-0.0064`) | `0.7525` (`-0.0066`) | **`-0.0082`** |
| **`routeforge_meta_v02`** | **`0.3448`** (`+0.0042`) | **`0.3427`** (`+0.0020`) | `0.4830` (`-0.0001`) | `0.4828` (`-0.0003`) | `0.5323` (`+0.0680`) | `0.5282` (`+0.0639`) | **`0.7584`** (`-0.0007`) | **`0.7586`** (`-0.0005`) | **`-0.0007`** |

### 2. True 2D Pareto Hypervolume (`P2_04`) & Phase 2 Stress Audits (`P2_01`, `P2_05–P2_10`)

| Experiment | Scope | Verified Phase 2 Result |
| --- | --- | --- |
| **P2_01 paired monitoring** | 200 null + 100 shift streams | v0.1 Welch `z=1.96`: **`37.5%`** FPR; v0.2 `EmpiricalBernsteinCS`: **`0.0%`** FPR, **`100.0%`** power (median `130` pairs). |
| **P2_04 2D Pareto HV** | 7 $\beta$ × 2 historical tests | `xRouteBench`: **`0.6693`** (`SGA`) > `0.6516` (`LGBM`) > `0.6366` (fixed); `RouterBench`: **`0.7021`** (`SGA`) > `0.6519` (`LGBM`) > `0.6291` (fixed). |
| **P2_05 Delayed & Jittered** | `delay=0..500, jitter=0..60` | `RouteForge-Meta v0.2` degrades `-0.0004` (`0.3427 → 0.3423`) vs `-0.0178` for `OrcaRouter`. |
| **P2_06 Binary Poison CUSUM** | 500-step `{0,1}` label-flip attack | `RouteForge-Meta` quarantines **`132.7`**, `RouteForge-SGA v0.2` quarantines **`49.7`** (up from **`0.0`** in v0.1), both **`0.0` clean FP**. |
| **P2_07 Price Shock & Outage** | 3×–4× hike + top-2 outage | `RouteForge-Meta v0.2`: `0.3237` (`$0.0605/1k`, **-87.3% spend** vs stale fixed `0.2206`), beating `OrcaRouter` (`0.3193`) & matching `PriceAwareFixed` (`0.3252`); `0` violations. |
| **P2_08 Zero-Leakage Cold-Start** | Strict token/cost masking | `RouteForge-SGA v0.2` (`0.2519`, `11.5%` adoption) beats `DiscountedTracker` (`0.2236`, `+0.0283`). |
| **P2_09 Corrected Economics** | Actual per-rate trajectories | `25%` sampling + `$0.0002`/eval checks: **`34.2K` ongoing BEP** (`35.98%` cost cut); `$0.005`/eval LLM judge remains net-negative at every rate (`10%` `SA-CR = 1.279`). |
| **E15 CPU Latency** | 2 vCPUs, zero GPU | Policy select **`0.559 ms` P50 / `0.955 ms` P99**; end-to-end **`3.38 ms` P50 / `5.85 ms` P99** (**279.5 QPS**). |

---

## Real Local Multi-LLM Live Execution

Strictly separated from offline benchmark replays, [`scripts/run_live_local_demo.py`](scripts/run_live_local_demo.py) routes real live prompts across **two local open-weights GGUF models** (`SmolLM2-135M-Instruct-Q4_K_M` on `:18081` + `Qwen2.5-0.5B-Instruct-Q4_K_M` on `:18082` via `llama.cpp` `llama-server`, zero paid API spend) through RouteForge's SQLite-backed FastAPI `/v1/chat/completions` endpoint (logged in [`results/live_local_inference_demo.json`](results/live_local_inference_demo.json)):

- **Execution Mode**: `live_openai_compatible` across both real local backends (`SmolLM2-135M` handles fast factual QA in `719–1012 ms`; `Qwen2.5-0.5B` solves arithmetic, strict JSON, and Python code generation).
- **Verified Live Outcome**: **9 / 10 (90%)** exact programmatic verification, **`3.30 ms`** mean routing overhead (`3.66 s` mean real CPU generation), **11/11** feedback records durably persisted in WAL SQLite.
- **Verified Live Outage Fallback**: Terminating the `SmolLM2-135M` server on `:18081` mid-session triggered automatic fallback (`fallback_used: true`, `URLError: Connection refused`) to `Qwen2.5-0.5B` (`:18082`), returning the exact verified answer `"19"` in `962.6 ms`.

---

## Architecture

```mermaid
flowchart LR
  Client[Client / Gateway<br/>/v1/route or /v1/chat/completions] --> Sec[Security & Budget Guard<br/>Role Auth · Rate Limit · Tenant USD Cap 402 · Redaction]
  Sec --> Feat[PreDecisionFeaturizer<br/>TF-IDF + SVD-48 + 12 Lexical]
  Sec --> Reg[(Time-Dependent<br/>ModelRegistry<br/>Live Pricing & Eligibility)]
  Feat --> Meta[RouteForge-Meta v0.2<br/>Warm-Val Lift Gate + Time-Paired<br/>Empirical-Bernstein Anytime CS]
  Reg --> Meta
  Meta --> SGA[RouteForge-SGA v0.2<br/>Decoupled Quality + Duan Token Cost<br/>Cumulative Bayesian Ridge + CLUCB]
  Meta --> Fixed[PriceAwareFixed<br/>Live-Price Re-Ranked Champion]
  SGA --> Exec[RoutedInferenceExecutor<br/>Ollama / OpenAI-Compatible<br/>Automatic Timeout & Outage Fallback]
  Fixed --> Exec
  Exec --> DB[(WAL SQLiteStateStore<br/>Immutable DecisionEvent · Pricing Snapshot<br/>Idempotency · Checkpoints · Budgets)]
  DB --> FB[/v1/feedback<br/>HMAC Token + UNIQUE decision_id<br/>Bernoulli-LLR CUSUM Poison Guard/]
  FB --> Meta
  DB --> Replay[Counterfactual Replay<br/>SNDR / SNIPS & Rollback]
```

---

## Deliverables & RouteForge Studio

| Artifact | Purpose |
| --- | --- |
| [`dashboard/index.html`](dashboard/index.html) | **RouteForge Studio**: self-contained offline interactive explorer backed by verified v0.1 + v0.2 experimental JSON and live local LLM traces. |
| [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) | Complete Phase 1 + Phase 2 research report, derivations, cross-benchmark SOTA comparisons, and honest revised rubric assessment (`89.0 / 100` vs. v0.1 external `76.0 / 100`). |
| [`results/phase2_results.json`](results/phase2_results.json) | Provenance-locked Phase 2 historical suite (`P2_01–P2_11`, `run_id=p2_confirmatory_v020`) plus CSVs (`P2_xroutebench_5seeds.csv`, `P2_routerbench_5seeds.csv`). |
| [`results/phase2_audit_report.json`](results/phase2_audit_report.json) | Automated Phase 2 verification output (`23/23` checks passed, `audit_passed: true`, zero leakage on both corpora). |
| [`results/live_local_inference_demo.json`](results/live_local_inference_demo.json) | Real 2-LLM local CPU execution trace (`SmolLM2-135M` + `Qwen2.5-0.5B`) + live outage fallback proof. |
| [`results/v0.1/`](results/v0.1/) | Preserved historical v0.1 experimental artifacts (`E01–E16`) for transparent v0.1 → v0.2 comparison. |
| [`docs/claims_registry.json`](docs/claims_registry.json) | Machine-readable mapping from every quantitative claim (`C01–C10`) to its exact artifact and limitations. |

---

## Security, Persistence & Honest Limitations

### Production Trust & Safety Controls ([`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md))
- **Role-separated API auth & HMAC-bound feedback**: user keys cannot invoke admin pricing/rollback routes; `/v1/feedback` enforces HMAC-SHA256 decision tokens and atomic SQLite `UNIQUE(decision_id)` + `UNIQUE(idempotency_key)` deduplication.
- **Durable WAL SQLite state & concurrency safety**: [`SQLiteStateStore`](src/routeforge/storage/sqlite_store.py) persists decisions, decision-time pricing snapshots, feedback, checkpoints, and atomic per-tenant USD budgets (HTTP 402) across restarts; `threading.RLock` + per-request `(alpha, beta)` eliminate shared-weight races.
- **Binary poison defense & hard eligibility**: [`BernoulliCUSUMPoisonDetector`](src/routeforge/policies/safety.py) catches sustained `{0,1}` label flips; [`ModelRegistry`](src/routeforge/registry/models.py) blocks outages, unknown prices (`None` never treated as `$0`), and constraint violations before scoring.

### Honest Limitations ([`docs/LIMITATIONS.md`](docs/LIMITATIONS.md))
1. **Safety vs. upside tradeoff**: `RouteForge-Meta v0.2` prioritizes minimax safety (`-0.0007` worst-case across 8 regimes), trading away `+0.0165` upside on `xRouteBench (1.0, 0.0)` (captured by `RouteForge-SGA v0.2` at `0.4995`) and `0.006–0.015` vs. un-canaried `OrcaRouter`/`ConservativeLinUCB` on `RouterBench (0.8, 0.2)`.
2. **Bernoulli-LLR KL boundary**: Binary label-flip detection power naturally scales with $|\hat{p} - 0.5|$ because $\text{KL}(\text{Bern}(1-p)\|\text{Bern}(p)) \to 0$ at $p = 0.5$.
3. **Evaluation & deployment scope**: Multi-seed `P2_01–P2_10` streams replay cached benchmark executions; live execution is demonstrated on local CPU GGUF servers; multi-replica production scale requires PostgreSQL/Redis + KMS beyond single-node SQLite.

---

## Upstream Open-Source Contributions

Minimal patches tested directly against live upstream HEAD commits and exported locally (kept local pending explicit owner authorization to open public PRs):

- **`vllm-project/semantic-router` (`main @ 00e263c54d`, v0.5 Ariadne)**:
  - [`docs/contribution/vllm_sr_decision_model_eval_harness.patch`](docs/contribution/vllm_sr_decision_model_eval_harness.patch) — Go `DecisionModelEvalHarness` in `pkg/selection` exercising real `DecisionModelSelector` with sealed manifest verification (`go test -v ./pkg/selection -run "TestDecisionModel"` → **5/5 PASS in `0.030s`**).
  - [`docs/contribution/vllm_sr_decision_eval_rfc_and_harness.md`](docs/contribution/vllm_sr_decision_eval_rfc_and_harness.md) — Epic #2333 / PR #3503 blocker resolution RFC.
- **`ulab-uiuc/LLMRouter` (`main @ f026119a18`)**:
  - [`docs/contribution/llmrouter_issue210_tie_fix.patch`](docs/contribution/llmrouter_issue210_tie_fix.patch) — vectorized, row-order-invariant cost-aware tie-breaker (`select_best_routing_rows`) fixing Issue #210 across `KNNRouter`, `MLPRouter`, and `SVMRouter` (`pytest -v tests/test_tie_breaking_issue210.py` → **3/3 PASS in `4.42s`** including 50,544-row `default_routing_train_data.jsonl`).
  - [`docs/contribution/llmrouter_bandit_drift_pr_draft.md`](docs/contribution/llmrouter_bandit_drift_pr_draft.md) — PR #209 selected-action bandit drift proposal.

---

## Repository Structure

```text
assets/                    Generated logo, hero banner SVG, and data-driven benchmark SVG figures
configs/                   Default router, safety, and serving YAML configurations
dashboard/                 Self-contained RouteForge Studio interactive web explorer
docker/                    Production Dockerfile and docker-compose stack
docs/                      Technical report, threat model, limitations, claims registry & upstream patches
results/                   Phase 2 historical JSON/CSV/audit + live local demo + preserved results/v0.1/
scripts/                   SHA256 data downloaders, Phase 2 verifier, live local LLM demo & asset builder
src/routeforge/            Core Python package:
  ├── api/                 Thread-safe OpenAI-compatible FastAPI routing, feedback, replay & rollback endpoints
  ├── benchmarks/          vLLM Semantic Router v0.5 DecisionModelEvalHarness
  ├── data/                xRouteBench + RouterBench SHA256 verifiers & strict zero-leakage splitters
  ├── evaluation/          Paired bootstrap, Student-t CIs, 2D Pareto HV, Brier/ECE, SNDR & SA-BEP economics
  ├── experiments/         Phase 1 (run_all.py) + Phase 2 historical suite (run_phase2.py)
  ├── features/            Leak-free TF-IDF + TruncatedSVD-48 + 12 structural lexical featurizer
  ├── inference/           OllamaBackend, OpenAICompatibleBackend, OfflineDryRunBackend & live fallback executor
  ├── learning/            Causal prequential stream simulator (bandit, sparse, delayed/jittered, poison, shock)
  ├── policies/            RouteForge-Meta, RouteForge-SGA v0.2, paired monitoring, CUSUM & 6 research baselines
  ├── registry/            Time-dependent pricing snapshots & hard pre-routing eligibility
  ├── replay/              Deterministic historical replay & counterfactual SNDR engine
  ├── security/            Role-separated auth, HMAC feedback tokens, rate limiting & redaction
  └── storage/             WAL SQLiteStateStore (decisions, idempotency, checkpoints, atomic tenant budgets)
tests/                     30 unit, leakage, anytime-CS, CUSUM, concurrency, SQLite, security, API & live-fallback tests
```

---

## Quick Start

Requirements: **Python 3.12+** (CPU-only; zero paid API keys required).

```bash
# 1. Clone and install editable package with dev dependencies
git clone https://github.com/AbdelkarimDouadjia/routeforge-ai.git
cd routeforge-ai
git checkout v0.2-phase2
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Download & SHA256-verify both benchmark corpora (xRouteBench ~35 MB + RouterBench ~95 MB)
make download-data
make download-routerbench

# 3. Run full 30-test suite (integrity, zero-leakage, anytime CS, CUSUM, concurrency, SQLite, API, live fallback)
make test

# 4. Reproduce Phase 2 historical suite (P2_01–P2_11) and historical 23-check verifier
# Only in a disposable checkout of 9ad4bbb (writes archived filenames)
make phase2
make verify-phase2

# 5. Launch the SQLite-backed OpenAI-compatible FastAPI routing server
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
