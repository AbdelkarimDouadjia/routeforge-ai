# RouteForge AI — Research Opportunity Ranking & Novelty Assessment

**Date**: 2026-12-08  
**Evaluation Rubric Weights** (Total = 100):
- Evidence Problem Matters (EVM): 20
- Distinctiveness from Existing Work (DIS): 20
- Potential Measurable Improvement (IMP): 15
- Feasibility on Available CPU/Zero-Budget Hardware (FEA): 15
- Production Relevance (PRD): 10
- Scientific Evaluability (SCI): 10
- Portfolio & Interview Value (PRT): 5
- Upstream Contribution Potential (OSS): 5

---

## 1. Candidate Opportunities Evaluated (10 Candidates)

| Rank | Opportunity | EVM (20) | DIS (20) | IMP (15) | FEA (15) | PRD (10) | SCI (10) | PRT (5) | OSS (5) | **Total** | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **Uncertainty-Gated Hierarchical Bandit Routing (`RouteForge-SGA`) under Partial/Delayed Feedback & Drift** | 20 | 18 | 14 | 15 | 10 | 10 | 5 | 4 | **96** | **PRIMARY CONTRIBUTION** |
| **2** | **Decoupled Tie-Free Quality & Cost Modeling (Price-Shift Invariance & Eliminating 93.5% `idxmax` Bias)** | 19 | 15 | 14 | 15 | 10 | 10 | 4 | 5 | **92** | **CORE COMPONENT + LLMRouter PR** |
| **3** | **Online Total-Economics & Feedback-Acquisition Break-Even Accounting (Extending SA-BEP/SA-CR Online)** | 18 | 17 | 12 | 15 | 9 | 9 | 5 | 3 | **88** | **COMPLEMENTARY CONTRIBUTION #1** |
| **4** | **Decision-Model Routing Evaluation Harness for vLLM Semantic Router v0.5 (Fixing PR #3503 Blockers)** | 18 | 15 | 11 | 14 | 9 | 10 | 4 | 5 | **86** | **COMPLEMENTARY CONTRIBUTION #2 (Upstream OSS)** |
| **5** | **Routing-Usefulness Meta-Gate (Detecting When Learned Routing Loses to Fixed/Tracker Policies)** | 19 | 17 | 13 | 15 | 9 | 9 | 4 | 3 | **89** | **INTEGRATED INTO #1 (`ForgeGuard`)** |
| 6 | Economical Cold-Start New-Model Onboarding via Metadata + Active Probes | 16 | 12 | 11 | 13 | 9 | 8 | 4 | 3 | **76** | Tested as robustness experiment (E12), not primary novelty (SaveRouter/SemiRouter overlap) |
| 7 | Conformal / Post-Response Verification & Cascade Escalation | 15 | 11 | 11 | 12 | 9 | 8 | 4 | 2 | **72** | Deferred (requires multi-call latency budget; AutoMix/FrugalGPT crowded) |
| 8 | Workflow-Level Coding Agent Routing (SWE-bench / TwinRouterBench) | 17 | 11 | 12 | 6 | 9 | 7 | 5 | 3 | **70** | Rejected as primary (requires expensive live agent API runs; TRACE-Router/TwinRouterBench active) |
| 9 | Multi-Provider Proxy Gateway with Intelligent Failover | 13 | 5 | 7 | 14 | 8 | 6 | 3 | 1 | **57** | Rejected as core novelty (LiteLLM, TensorZero, OrcaRouter-Lite dominate) |
| 10 | Static Prompt-Complexity Classifier (4-model router) | 8 | 2 | 5 | 15 | 5 | 6 | 1 | 0 | **42** | Explicitly rejected |

---

## 2. Deep Analysis of the Top 3 Candidates

### Candidate 1 (SELECTED PRIMARY): Uncertainty-Gated Hierarchical Bandit Routing (`RouteForge-SGA`) + Routing-Usefulness Arbitration (`ForgeGuard`)
- **Exact Research Question**: *Under realistic non-stationary LLM traffic with selected-action (bandit), sparse, delayed, and noisy feedback, can a decoupled tie-free quality/cost model combined with a discounted hierarchical contextual bandit and sequential safety arbitration (`ForgeGuard`) outperform both static/incremental supervised routers AND non-contextual fixed/tracker baselines across both domain-shift (`blocks`) and heterogeneous (`interleaved`) streams — while never degrading silently when routing context is uninformative or OOD?*
- **Why Existing Approaches Are Insufficient**:
  1. `LLMRouter` PR #209 relies on winner-label `idxmax` (93.54% tie bias) and unrealistic full-information feedback, yet *still* loses to `best_fixed` on both streams and to non-contextual trackers on `blocks`.
  2. `OrcaRouter` (`arXiv:2605.30736`), `WISERouter` (`arXiv:2607.23765`), and Wei et al. (`arXiv:2609.05820`) use standard contextual bandits without hierarchical non-contextual shrinkage or sequential safety arbitration; under shift, contextual models hallucinate OOD rewards (evidenced by OrcaRouter's 22.62% RouterArena robustness and `arXiv:2610.01535`'s shift collapse).
  3. `SaveRouter` (`arXiv:2609.37402`) is strictly offline matrix acquisition, not online non-stationary adaptation.
- **Proposed Alternative (`RouteForge-SGA`)**:
  - **Component 1 (Decoupled Tie-Free Models)**: Separate per-model quality $\hat{q}_k(x) \in [0, 1]$ and expected token/cost $\hat{c}_k(x)$ predictors, eliminating `idxmax` collapse and enabling zero-retrain adaptation to provider price changes.
  - **Component 2 (Discounted Hierarchical Contextual Bandit — `ForgeLearn`)**: For each candidate model $k$, maintain (a) a fast-adapting discounted non-contextual Beta/Gaussian arm estimator $\hat{\mu}_{k,t}$ with variance $v_{k,t}$ and (b) a discounted Bayesian ridge contextual residual model $\hat{\delta}_k(x) = x^\top \hat{\theta}_{k,t}$ with epistemic variance $s^2_{k,t}(x) = x^\top A_{k,t}^{-1} x$. Combine via precision-weighted hierarchical shrinkage:
    $$\hat{q}_k(x) = \hat{\mu}_{k,t} + w_{k,t}(x) \, \hat{\delta}_k(x), \quad w_{k,t}(x) = \frac{\tau^2}{\tau^2 + s^2_{k,t}(x)}$$
    **Key insight**: When a query $x$ is **in-distribution** (low contextual variance $s^2_{k,t}(x)$), $w_{k,t}(x) \to 1$ and the router exploits full contextual specialization (winning on `interleaved` streams!). When a query is **out-of-distribution / newly shifted** (high $s^2_{k,t}(x)$), $w_{k,t}(x) \to 0$ and the router smoothly collapses to the fast-adapting discounted non-contextual tracker $\hat{\mu}_{k,t}$ (winning on `blocks` drift!).
  - **Component 3 (Safe Policy Arbitration & Champion-Challenger Gate — `ForgeGuard`)**: Maintains online importance-weighted (logged propensity, self-normalized IPS/DR when overlap holds) and prequential sliding-window paired lower confidence bounds comparing the contextual candidate against (i) the non-contextual discounted tracker and (ii) the validation-selected safe fixed model. Automatically gates back to the safe champion when contextual routing underperforms or feedback is poisoned/absent, with versioned checkpoints & instant rollback.
- **Required Datasets**: `ulab-ai/xRouteBench` (212,058 real query-model executions across 6 domains and 18 LLMs; zero paid API cost; SHA256-verified locally).
- **Strongest Applicable Baselines**:
  - Always-cheapest, Always-most-expensive, Uniform random, Validation-best-fixed (honest deployable!), Hindsight-best-fixed (reference), Domain-oracle-fixed (reference), Per-query Oracle (upper bound).
  - LLMRouter-style winner-label `idxmax` kNN (`repo` order & `cheapest` tie-break, static + incremental).
  - Reward-regression kNN (`knnreg` from PR #209, static + incremental).
  - Offline LightGBM / Ridge per-model reward+cost predictor (static & periodic retrain).
  - Non-contextual discounted bandit tracker (Discounted UCB / Thompson / EWMA).
  - Standard un-gated Discounted LinUCB / LinTS contextual bandit (ablation without hierarchical shrinkage or ForgeGuard).
- **Main Confounders & Falsification Conditions**:
  - *Confounder*: Embedding/feature quality vs. learning objective. Controlled by giving ALL contextual methods the **exact same pre-decision feature matrix** $X$.
  - *Falsification*: If `RouteForge-SGA` fails to beat (a) winner-label kNN, (b) un-gated contextual bandits under shift + bandit feedback, OR (c) fails to match/beat the honest best-fixed baseline on both `blocks` and `interleaved` streams (with paired bootstrap 95% CIs across 5 seeds), the hypothesis is falsified and will be reported honestly.

### Candidate 2 (INTEGRATED + UPSTREAM PR): Decoupled Tie-Free Quality & Cost Modeling
- Directly solves `ulab-uiuc/LLMRouter` Issue #210 (93.54% tie bias) and enables dynamic price-shift adaptation (E13) without retraining quality estimators.
- Generates a clean, minimal, reviewable local patch + regression test suite for `ulab-uiuc/LLMRouter`.

### Candidate 3 (COMPLEMENTARY): Online Feedback Economics + vLLM-SR Decision Evaluation Harness
- Extends SaveRouter's SA-BEP / SA-CR to online judge/feedback acquisition cost + exploration regret + router CPU overhead (E16, E17).
- Delivers a clean local RFC + standalone verified Decision-Model Evaluation Harness addressing the exact PR #3503 blockers (`Xunzhuo`'s manifest cardinality sealing + wired `quality_seed` priors + Student-t estimator metadata) aligned with vLLM Semantic Router v0.5 Epic #2333.
