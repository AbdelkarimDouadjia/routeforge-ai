# Changelog

## [0.1.0] - 2026-12-08
### Added
- **Research & Archaeology**: Competitive analysis across 12 routing repositories, deep GitHub issue/PR audit (`ulab-uiuc/LLMRouter`, `vllm-project/semantic-router`, `lm-sys/RouteLLM`), opportunity ranking, novelty assessment, and frozen experimental protocol (`docs/`).
- **Core Routing Engine (`src/routeforge/`)**:
  - Time-dependent `ModelRegistry` with hard pre-routing eligibility constraints and live pricing updates.
  - Leak-free `PreDecisionFeaturizer` (TF-IDF + TruncatedSVD-48 + 12 structural lexical signals) fit exclusively on `warm_train`.
  - Strong baselines: `FixedModelPolicy`, `UniformRandomPolicy`, vectorized `WinnerKNNPolicy` (`repo` & `cheapest` tie rules), `RewardRegressionKNNPolicy`, `LightGBMRewardCostPolicy`, `DiscountedTrackerPolicy`, and vectorized `DiscountedLinUCBPolicy`.
  - Primary research contribution: `RouteForgeSGAPolicy` (decoupled tie-free quality + Duan-smeared output-token cost, vectorized BLAS discounted hierarchical Bayesian residual bandit, plausible-set exploration, model-free canary `ForgeGuard` safe arbitration, poison quarantine, and checkpoint rollback).
- **Evaluation, Replay, Security & API**:
  - Causal prequential stream simulator (`bandit`, `full_info`, sparse, delayed, noisy/poisoned, price shifts, outages, cold-start onboarding).
  - Statistical suite (paired bootstrap 95% CIs, exact Student-t CIs, ECE/Brier calibration, risk-coverage, SNDR off-policy audit, online SA-BEP/SA-CR economics).
  - vLLM Semantic Router v0.5 Decision-Model Evaluation Harness resolving PR #3503 blockers.
  - FastAPI service (`/v1/route`, `/v1/chat/completions`, `/v1/feedback`, `/v1/decisions/{id}`, `/v1/policies`, `/v1/replay`, `/v1/metrics`, `/health`, `/ready`) with role-based auth, HMAC decision-bound feedback, idempotency, rate limiting, and prompt redaction.
  - Interactive RouteForge Studio dashboard backed by real experiment outputs.
  - 18 automated behavioral, anti-leakage, property, security, and API tests + independent adversarial audit script.
