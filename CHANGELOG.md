# Changelog

## [0.2.0] - 2026-12-08 (Branch `v0.2-phase2`)
### Fixed
- **Clean-Environment CI**: Fixed failed GitHub Actions workflow (`run 48033464972`) by adding manifest-locked dataset caching, download, and SHA256 verification for both `xRouteBench` and `RouterBench` in `.github/workflows/ci.yml` (`30/30` tests passing, 0 skipped).
- **Critical `ForgeGuard` Attribution & Selection-Bias Bugs**: Deleted global mutable `self._last_decision_arm_source` and model-equality canary guessing; introduced immutable `DecisionEvent`/`FeedbackEvent` contracts keyed by `decision_id`.
- **Sequential Peeking Type I Error Inflation**: Replaced repeated fixed-horizon Welch `z=1.96` (`37.5%` FPR) with Waudby-Smith & Ramdas (2024) unit-interval anytime-valid `EmpiricalBernsteinCS` over Time-Paired Randomized Blocks (`0.0%` FPR, `100%` power).
- **Catastrophic Forgetting**: Switched `RouteForge-SGA v0.2` to cumulative decoupled Bayesian ridge (`gamma_ctx = 1.0`), lifting post-stream frozen test accuracy on `xRouteBench (1.0, 0.0)` from `65.4%` to `70.3%`.
- **Binary `{0,1}` Label-Flip Poison Detection**: Added exact sequential Bernoulli log-likelihood ratio Page-CUSUM (`BernoulliCUSUMPoisonDetector`), lifting sustained flip quarantine from `0.0` (v0.1) to `132.7` (`RouteForge-Meta`) / `49.7` (`RouteForge-SGA v0.2`) at `0.0` clean false positives.
- **API Concurrency & Economics Accounting**: Eliminated shared `policy.alpha/beta` request mutation via per-request arguments + `threading.RLock`; separated ongoing vs. frozen-post-window break-even on real per-rate trajectories (`P2_09`).

### Added
- **Safe-by-Default Meta-Router (`RouteForgeMetaPolicy`)**: Arbitrates `{PRICE_AWARE_FIXED, FROZEN_OFFLINE_SGA, NONCONTEXTUAL_TRACKER, ONLINE_SGA_BANDIT}` with preregistered `warm_val` lift gating + anytime-valid time-paired CS, achieving `-0.0007` worst-case minimax regret across all 8 `(benchmark × objective × stream)` regimes.
- **Independent External Benchmark (`withmartian/routerbench`)**: `scripts/download_routerbench.py`, `data/routerbench/manifest.json`, and leak-free `src/routeforge/data/routerbench.py` (36,497 complete prompts × 11 LLMs × 86 tasks, 0 cross-split text overlap).
- **Six Matched-Resource Late-2026 SOTA Competitors**: `PriceAwareFixedPolicy`, `ZeroRouterPolicy`, `OrcaRouterAdaptivePolicy`, `BaRPLinearPolicy`, `WISERouterOnlinePolicy` (K-means + ALP `linprog`), and `ConservativeLinUCBPolicy`.
- **Durable WAL SQLite Persistence & Real Multi-LLM Execution**: `SQLiteStateStore` (restart-safe decisions, idempotency, checkpoints, atomic HTTP 402 tenant budgets), `OllamaBackend` / `OpenAICompatibleBackend` / `RoutedInferenceExecutor` with live outage fallback, and `scripts/run_live_local_demo.py` (`results/live_local_inference_demo.json`, 2 real local GGUF models, 9/10 verified quality + live outage recovery).
- **Verified Upstream Patches (`docs/contribution/`)**: `vllm_sr_decision_model_eval_harness.patch` (passes `go test` on `00e263c54d` in `0.030s`) and `llmrouter_issue210_tie_fix.patch` (passes `pytest` on `f026119a18` across 50,544 rows).
- **Phase 2 Confirmatory Suite (`P2_01`–`P2_11`)**: `src/routeforge/experiments/run_phase2.py` + `scripts/verify_phase2.py` (`23/23` checks passed, `results/v0.1/` strictly preserved).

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
