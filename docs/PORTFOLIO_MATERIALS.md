# RouteForge AI — Portfolio, CV, Interview & Owner ML Guide

For current CV wording and talking points use the [Milestone 3 interview guide](INTERVIEW.md). The earlier text below is archived and should not be used as current evidence.

## Current description for interviews

Built and tested a cost-aware LLM router with separate execution and feedback records, recoverable SQLite learning state and reproducible comparisons against static policies on two public benchmarks. Found cases where buying feedback reduced net utility.

For a three-minute demonstration, show Studio's archived evidence, then run the live Ollama smoke test. Explain why the failed primary gets no quality update. Show the repeated process exits and the comparison between free and paid feedback. Close with the selective-feedback counterexample and the need for a fresh evaluation corpus. The earlier bullets below are historical drafts. Do not present their rankings as general guarantees.


> **Owner**: Abdelkarim Douadjia  
> **Integrity Note**: Every single number below is directly verified in `results/experiment_results.json` and `results/independent_audit_report.json`. Upstream datasets (`ulab-ai/xRouteBench`) and baselines are explicitly distinguished from original engineering & research contributions.

---

## 1. Verified CV Bullets (Pick 2–3 Depending on Target Role)

- **Applied AI / ML Engineer**:
  > Engineered **RouteForge AI**, an uncertainty-gated adaptive LLM routing engine (`RouteForge-SGA`) combining decoupled tie-free quality/cost modeling, vectorized BLAS discounted hierarchical contextual bandits, and model-free canary safe arbitration (`ForgeGuard`); evaluated on `ulab-ai/xRouteBench` (212K real executions, 18 LLMs, 6 domains), achieving #1 offline Pareto utility across all 5 cost weights (up to **42.4% cost reduction at higher accuracy** on `N=3,432` held-out test queries), cutting online bandit regret by **82.1%** vs. un-gated `DiscountedLinUCB` under cost-aware domain drift, and routing in **3.38 ms P50 / 5.85 ms P99** on 2 CPU cores (zero GPU).
- **LLM Infrastructure / Backend Engineer**:
  > Built a production-oriented FastAPI routing & evaluation layer featuring OpenAI-compatible `/v1/chat/completions`, strict pre-routing hard eligibility enforcement (`local_only`, provider outages, budget caps, live dynamic pricing with **65.8% post-price-hike spend reduction**), role-separated auth, HMAC-SHA256 decision-bound idempotent feedback ingestion, checkpoint rollback, counterfactual SNDR replay (`ESS=436.8`), Docker/CI, and 18 behavioral/property/security tests.
- **Open-Source & Research**:
  > Independently reproduced `ulab-uiuc/LLMRouter` Issue #210 (93.54% tie-rate `idxmax` collapse, `-0.156` test utility) and PR #209 drift limitations, extended evaluation to sparse/delayed/bandit feedback and online SA-BEP break-even economics, and authored local upstream contribution artifacts including a `vllm-project/semantic-router` v0.5 decision-model evaluation harness resolving PR #3503's manifest-sealing and prior-initialization review blockers.

---

## 2. LinkedIn Project Announcement Draft

> Most "LLM routers" are just static prompt classifiers picking between 3–4 APIs. After auditing 12 open-source routing repos (`LLMRouter`, `vLLM Semantic Router v0.5`, `SaveRouter`, `OrcaRouter`, `TensorZero`, `LLMRouterBench`) and 2026 bandit literature, I found a much harder, real-world problem: **online routers often perform WORSE than a strong fixed model under domain shift and realistic partial (bandit) feedback.**
>
> So I built **RouteForge AI** — an evidence-driven, uncertainty-gated adaptive routing & evaluation engine evaluated across 212,058 real LLM executions (`ulab-ai/xRouteBench`, 18 models, 6 domains):
>
> 1. **Eliminated 93.5% tie-label collapse**: Standard `idxmax()` winner-label routing drops `-0.156` utility on untouched test data. Decoupled per-model quality + Duan-smeared token-cost modeling tops the offline Pareto curve across every cost weight (cutting spend **42.4%** at higher accuracy vs. `honest_best_fixed` at $\beta=0.4$) and cuts post-price-hike spend **65.8%** with zero retraining.
> 2. **Knowing when NOT to route (`ForgeGuard`)**: Under realistic selected-action bandit feedback, un-gated contextual bandits bleed regret on narrow-headroom workloads. Adding a model-free 4% canary Welch sequential gate cuts bandit regret by **82.1%** vs. un-gated `DiscountedLinUCB` while preserving recovery probes.
> 3. **Honest economics & CPU speed**: End-to-end routing runs in **3.38 ms P50 / 5.85 ms P99** on 2 CPU cores (no GPU). Extending SaveRouter's SA-BEP analysis online reveals break-even at **22K–24K queries** with cheap/sparse feedback — while proving continuous `$0.005`/eval LLM-as-a-judge pipelines lose money!
> 4. **Security & upstream OSS**: Built HMAC decision-bound idempotent feedback ingestion, checkpoint rollback, counterfactual SNDR replay, and local contribution patches for `LLMRouter` and `vLLM Semantic Router`.
>
> Every claim is backed by 16 reproducible experiments (`E01–E16`), paired bootstrap & Student-t 95% CIs, an independent adversarial audit script, and honest negative findings.

---

## 3. Concise 90-Second Product Demo Recording Plan

1. **0:00–0:20 (The Problem)**: Show `E02` tie rate (`93.54%`) and `E06` bandit chart where naive `WinnerKNN` & un-gated `LinUCB` collapse below `honest_best_fixed`.
2. **0:20–0:45 (RouteForge Studio Live)**: Open the interactive dashboard — switch between `(0.8, 0.2)` and `(1.0, 0.0)` Pareto/Bandit tabs, inspect the E10 3×–4× price-hike chart (`65.8%` cost drop), and run 2 live requests in the Routing Playground (e.g., short factual QA → cheap model; complex coding + `local_only=true` → local eligible model with grounded reason codes and <6ms latency).
3. **0:45–1:10 (Safe Online Loop & Security)**: Demonstrate authenticated feedback submission with HMAC `decision_token`, show duplicate `idempotency_key` returning `409 Conflict`, and trigger `/v1/policies/rollback` to `warm_start`.
4. **1:10–1:30 (Honest Economics & Audit)**: Show E14 break-even curve (`22.4K` queries vs. negative ROI at `$0.005` judge) and `scripts/independent_audit.py` passing (`audit_passed: true`).

---

## 4. Practical Explanation of the ML Methods (For Interview Mastery)

1. **Why decoupled quality & cost beats winner-label classification**:
   - Imagine 10 out of 18 LLMs all get `1.0` on an easy math prompt. Taking `argmax` forces you to throw away 9 correct models and pick whichever happened to sit first in the CSV (93.5% of the time!). Instead, we predict each model's success probability $\hat{q}_k(x)$ and expected output tokens $\widehat{\text{out}}_k(x)$ separately, multiply by exact prompt length and *live* provider prices, and pick the highest utility. If a provider triples prices tomorrow, you update 1 number in the registry — zero retraining!
2. **Why Duan's smearing + pre-decision prompt length mattered so much**:
   - Predicting `log(1 + output_tokens)` and taking `exp(pred)` underestimates expected tokens by Jensen's inequality ($\mathbb{E}[e^Z] > e^{\mathbb{E}[Z]}$). Multiplying by the empirical smearing factor $\frac{1}{n}\sum e^{r_i}$ corrects this bias cleanly. And using `len(prompt)/3.6` for input tokens prevented a 16× cost underestimation when shifting from 160-token generic prompts to 3,300-token time-series prompts!
3. **How precision-weighted hierarchical shrinkage works**:
   - Each model keeps a fast non-contextual average $\hat{\mu}_k$ (adapts quickly to domain shifts) plus a linear contextual correction $\delta_k(x) = x^\top \theta_k$ with Bayesian epistemic variance $s_k^2(x) = x^\top A_k^{-1} x$. When $x$ is unfamiliar/OOD, $s_k^2(x)$ is large, so $w_k(x) = \tau^2/(\tau^2 + s_k^2(x))$ automatically shrinks $\delta_k(x)$ toward 0 — falling back gracefully to $\hat{\mu}_k$!
4. **Why `ForgeGuard` uses a 4% canary instead of trusting the router's own predictions**:
   - In our first prototype, `ForgeGuard` used the contextual model's own predicted utility to decide whether contextual routing was winning — so when the model was overconfident on OOD prompts, `ForgeGuard` was fooled! Sending 4% canary traffic to the validated fixed model gives an **unbiased, model-free live A/B test** (Welch t-test on *realized* utilities).
5. **Tough Interview Questions & Honest Answers**:
   - *Q: "Did your online bandit beat the best fixed model at (0.8, 0.2)?"*  
     A: "No — and that's actually our strongest finding! `gpt-oss-120b` is so cost-effective (`$0.119/1k`) that even a Domain Oracle only has `0.016` headroom over it. Un-gated bandits bled `-0.040` to `-0.082` utility trying to beat it; `ForgeGuard` detected that contextual routing wasn't paying off and cut regret by **82%**."
   - *Q: "What failed in your experiments?"*  
     A: "Two real things: (1) our single-point residual poison filter caught out-of-range rewards but missed subtle binary `{0,1}` label flips because predicted probabilities sit near `0.5–0.75` — next step is an arm-level CUSUM shift detector; (2) training online on a 77% OOD stream caused forgetting on generic-heavy test data, which empirically proves why versioned checkpoints and rollback are non-negotiable in production."
