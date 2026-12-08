# RouteForge AI — Deep GitHub Issue & PR Archaeology Audit

**Audit Date**: 2026-12-08 UTC  
**Methodology**: Direct inspection via GitHub CLI (`gh`) against live repository heads, commit SHAs, PR review threads, and raw source files.

---

## 1. `ulab-uiuc/LLMRouter` (head `main @ f026119a18`, 2026-12-02)

| Ref | Status (2026-12-08) | Classification | Verified Evidence & Technical Analysis |
|---|---|---|---|
| **PR #208** (`feat: add incremental update to kNN, MLP, MF and Elo trainers`) | OPEN (created 2026-11-29 by `shaikn6`, head `74c0894d2e`, 0 comments, 0 reviews) | **Open implementation attempt** | Adds `BaseTrainer.update()` for kNN, MLP, MF, Elo. Retains existing winner-label paradigm (`idxmax`). |
| **PR #209** (`feat: add drift-stream evaluation with tracker and reward-regression baselines`) | OPEN (created 2026-11-29 by `shaikn6`, stacked on #208, commit `56efc99`, 0 comments, 0 reviews) | **Open implementation attempt with confirmed unresolved limitations** | Inspected `benchmark_pipeline/DRIFT.md` directly. **Confirmed limitations**: (1) **Full-information feedback only** — all 18 models' outcomes are revealed per window; partial bandit feedback, delayed feedback, and missing feedback are *explicitly listed as unsimulated*. (2) **Every adaptive learned router (kNN, MLP, Elo, kNN-reg) failed to beat `ref:best_fixed`** (0.4783 at `(1,0)`, 0.3613 at `(0.8,0.2)`) on both `blocks` and `interleaved` streams. (3) Non-contextual decayed trackers beat all contextual routers on `blocks`. (4) Reward-regression kNN (`knnreg`) was only a runner-side hack, not a library router, and still trailed `best_fixed` by 0.0098–0.0113 on interleaved. |
| **Issue #210** (`Winner labels use idxmax, so ties are decided by row order`) | OPEN (created 2026-11-29 by `shaikn6`, 0 comments) | **Confirmed unresolved & independently reproduced** | Verified in `llmrouter/models/knnrouter/router.py:59-61` (`groupby("query")["performance"].idxmax()`). Independently reproduced on downloaded `ulab-ai/xRouteBench`: **93.54%** of 4,489 `llmrouter_generic/train` queries and **96.03%** of 3,729 `test` queries have multi-model top-score ties! Under `repo` label order, adapting kNN degrades reward (0.4058 → 0.4007). Proposing only a `cheapest` tie-breaker still discards 17/18 per-model observations. |
| **Issue #164** (`Add model fallback mechanism`) | OPEN (created 2026-01-22 by `swamy18`, 4 comments; last comment 2026-06-07 by `Olaiwonismail`) | **Confirmed unresolved** | Contributor asked whether fallback should use 2nd-ranked router score (requires changing `route_single` across 16+ routers), config list, or smallest model; stalled since June 2026. |
| **Issues #163, #162, #161, #156, #155** | OPEN (all created 2026-01-22 by `swamy18`, 0 comments each) | **Confirmed unresolved** | Concurrency bugs (#163), multilingual support (#162), embedding latency (#161), telemetry (#156), and A/B testing (#155) remain untouched feature requests with zero maintainer replies. |

---

## 2. `vllm-project/semantic-router` (head `main @ 96af6ca5f3`, 2026-12-07; Release `v0.5.0` Ariadne, 2026-12-02)

| Ref | Status (2026-12-08) | Classification | Verified Evidence & Technical Analysis |
|---|---|---|---|
| **Issue #2346** (`shared Router Learning strategy benchmark protocol`) | CLOSED (`NOT_PLANNED`, 2026-11-05) | **Closed without implementation; replacement invited** | Closing comment by maintainer `subin9` (2026-11-05): *"The Evaluation Plane interfaces this protocol was built on were removed in #3913, and routing is moving to decision models, so I'm closing this as not planned. A benchmark for decision-model routing would be welcome as a new issue."* |
| **PR #3503** (`[Research] Add Router Learning evaluation benchmark` by `ethanjyx`) | CLOSED (stale auto-close 2026-11-08) | **Closed without merge; review blockers documented** | Inspected all review turns by `Xunzhuo`. Exact final validity blockers that prevented merge before staleness: (1) Server plan validated only worker-supplied `planned` subset without binding cardinality to the manifest (allowing 1 easy case per trial to seal as complete); (2) Frozen per-arm `quality_seed` values in corpus were never wired into replay initialization (arms defaulted to `0.5`); (3) Estimator metadata IDs were earlier mislabeled `normal-95` while implementing Student-t ($df=31$). |
| **Issue #2333** (`[Epic] Build reproducible decision-level routing evaluation` by `Xunzhuo`) | OPEN (`accepted`, `roadmap`, `wg/evaluation-quality`) | **Confirmed unresolved active epic** | Active parent epic for reproducible decision-level evaluation harnesses (load versioned recipe/config + dataset, execute decisions deterministically without upstream LLM calls, expose expected vs. actual decision/model/evidence, support safety/exploration/protection gates). |
| **Issue #2975** (`[Epic] Build a reproducible Router Model training and artifact pipeline`) | OPEN (`accepted`, unassigned since 2026-10-26) | **Confirmed unresolved active epic** | Needs versioned dataset/run/evaluation/artifact manifests and immutable qualification provenance. |
| **Issue #1140** (`learn from typed request and outcome signals`) | CLOSED (`COMPLETED`, 2026-08-22) | **Superseded** | Superseded by accepted Router Learning & recipe optimization lifecycle (#2238) and #2975. |
| **Issue #1512** (`DSL feedback loop from routing history`) | CLOSED (`NOT_PLANNED`, 2026-08-22) | **Superseded** | Consolidated into #2238 and #2975. |
| **Issue #1452** (`Authenticate and rate-limit Router Learning outcome ingestion`) | CLOSED (`COMPLETED`, 2026-08-31) | **Solved and verified** | Completed via #2753: requires authenticated management permission, server-side principal attribution, idempotency keys, per-principal rate limits, and Replay/model binding validation. **Important design lesson adopted by RouteForge's security layer!** |
| **Issue #8036 & #5499** | OPEN (Dec & Oct 2026) | **Active production bugs** | `#8036` (recipe learning leaking replay evidence across recipes); `#5499` (decision-drift reset zeroing unaffected pricing/cache state). |

---

## 3. `lm-sys/RouteLLM` (last pushed 2024-08-10)

| Ref | Status (2026-12-08) | Classification | Verified Evidence |
|---|---|---|---|
| **Issue #23** (Multi-model support > 2 models) | OPEN since 2024-07-11 | **Abandoned / superseded by ecosystem** | Repo unmaintained for >2 years; multi-model routing is thoroughly solved by LLMRouter, vLLM-SR, SaveRouter, ORBIT. |
| **Issue #62** (Open-source embeddings), **PR #81**, **PR #91** | OPEN since 2024–2026 | **Unmerged in inactive repo** | Not worth contributing upstream; poor maintainer responsiveness. |

---

## 4. `ynulihao/LLMRouterBench` & `RouteWorks/RouterArena`

- **`LLMRouterBench` (`arXiv:2601.07206`, Findings@ACL'26)**: Confirmed open-source dataset on HuggingFace (`NPULH/LLMRouterBench`) and 21+ benchmarks. Highlights the persistent **simple-baseline competitiveness** and **oracle gap** problem.
- **`RouterArena` (leaderboard snapshot 2026-12-08)**: Verified live leaderboard showing commercial/academic routers clustering around 72–77 Arena score, with stark **robustness fragility** in adaptive contextual bandits (e.g., `OrcaRouter-Adaptive` at 22.62% robustness vs. 67.62% for `vLLM-SR` and 99.76% for `R**2`).
