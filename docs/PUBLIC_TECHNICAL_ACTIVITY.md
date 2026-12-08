# RouteForge AI — Public Technical Activity & Coverage Report

**Investigation Date**: 2026-12-08 UTC  
**Policy**: Public professional/technical artifacts only (GitHub repos/commits/PRs, arXiv, OpenReview, official project blogs). No private personal information collected.

---

## 1. Key Organizations, Maintainers & Public Technical Signals

| Entity / Contributor | Public Technical Artifacts Inspected | Verified Direction & Implications for RouteForge |
|---|---|---|
| **UIUC U Lab (`ulab-uiuc`)** | `LLMRouter` repo (`f026119a18`), `ulab-ai/xRouteBench` HF dataset (Aug 2026) | Actively merging modular routing PRs (e.g., PR #212 Dec 2, 2026), but slow to review large continual-learning PRs (#208, #209) and Issue #210. Focus is multi-scenario benchmarking via `xRouteBench`. |
| **Contributor `shaikn6`** | `ulab-uiuc/LLMRouter` PR #208, PR #209, Issue #210; public GitHub repos (`credit-arena`, `fin-lora`, `agent-autopsy-demo`) | Strong empirical discipline (paired bootstrap CIs, explicit leakage checks, honest negative reporting). Explicitly left **partial/bandit feedback**, **delayed feedback**, **non-winner-label library trainers**, and **safe fallback policies** unimplemented — giving RouteForge a clean, non-duplicative, complementary research & contribution path. |
| **vLLM Semantic Router Team / Xunzhuo Liu (`Xunzhuo`), `subin9`, Huamin Chen** | `vllm-project/semantic-router` (`96af6ca5f3`, v0.5.0 Ariadne release 2026-12-02), `arXiv:2603.04444`, PR #3503 reviews, Epics #2333 & #2975, `vllm-sr.ai` | Moving aggressively to **System One Decision Models** (`d3`, `Vela`), standalone CPU-friendly serving, and **reproducible decision-level evaluation** (Epic #2333). Maintainer review standards on PR #3503 demonstrate strict demand for: (1) server-owned manifest cardinality sealing, (2) wired prior seeds, (3) exact statistical estimator naming, and (4) authenticated/idempotent feedback ingestion (#1452). |
| **LAMDA Model Reuse + SinapisAI (Guannan Lai, Han-Jia Ye et al.)** | `ORBIT` (FCS 2026), `SaveRouter` (`arXiv:2609.37402`, Sep 2026, PyPI `saverouter`) | Pioneered **supervision-amortized routing economics** (SA-BEP, SA-CR) and hierarchical group-model capability priors for *offline* sparse supervision. Did not yet address *online non-stationary drift + safe fallback gating*. |
| **Continuum AI (`Continuum-AI-Corp`)** | `OrcaRouter-Lite` (4,137★, MIT, Dec 4, 2026), `arXiv:2605.30736` (May 2026), RouterArena submission | Split between OSS BYOK budget-cap gateway (`OrcaRouter-Lite`) and commercial hybrid contextual bandit (`OrcaRouter-Adaptive`). Public paper acknowledges shift/paraphrase fragility and online sample complexity; RouterArena confirms 22.62% robustness. |
| **RouteWorks (`RouterArena`) & CommonstackAI (`TwinRouterBench`)** | Live leaderboards & `arXiv:2605.18859` | Standardizing multi-metric evaluation (Accuracy-Cost Arena + Robustness + per-step agentic routing). |
| **Independent 2026 Evaluation Researchers** | Chen (`arXiv:2607.03436`), Task-Type Gap (`arXiv:2608.23023`), Safety Shift (`arXiv:2610.01535`), Wei et al. (`arXiv:2609.05820`) | Growing consensus in late 2026 that: (1) per-query single-draw oracles overstate headroom, (2) naive routers fail under shift against honestly chosen fixed models, and (3) partial-feedback online routing requires principled regret & safety controls. |

---

## 2. Source Coverage Audit

| Source Category | Status | Notes |
|---|---|---|
| GitHub API (repos, commits, issues, PRs, reviews, releases) | **Fully accessible** | Direct read-only verification via `gh` CLI on all 12 core repos. |
| Hugging Face Hub API & Parquet datasets | **Fully accessible** | Verified `ulab-ai/xRouteBench`, `NPULH/LLMRouterBench`, `withmartian/routerbench`; downloaded full `xRouteBench` (6 scenarios + candidates). |
| arXiv / OpenReview / ACL Anthology metadata & abstracts | **Accessible via web search** | Verified 2025–2026 papers listed in `RESEARCH_LANDSCAPE.md`. |
| X / LinkedIn / Private Discords / Commercial closed APIs | **Not directly accessed / out-of-scope** | Absence of evidence from X/LinkedIn is not treated as proof of absence; no auth bypass attempted. |
