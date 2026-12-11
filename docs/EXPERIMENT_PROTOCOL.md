# RouteForge AI — Frozen Experimental Protocol

> Historical protocol only. Both benchmarks have been examined in development. See the [future confirmation conditions](PHASE3_EXPERIMENT.md#future-confirmation).

**Protocol Version**: `v1.0-frozen`  
**Frozen Date**: 2026-12-08 UTC (prior to running final evaluations)  
**Primary Dataset**: `ulab-ai/xRouteBench` (6 scenarios, 18 real LLMs, 212,058 query-model rows; SHA256 manifest in `data/xroutebench/manifest.json`)

---

## 1. Strict Split & Anti-Leakage Rules

1. **Deduplication**: `llmrouter_generic/train` (4,489 `embedding_id`s, 4,487 unique query texts) is grouped by normalized query text before splitting so identical prompts never appear on both sides of a split.
2. **Warm-Start / Validation Split** (`split_seed=42`, inside `llmrouter_generic/train` only):
   - `warm_train`: 80% of unique queries (used for fitting featurizer, warm-start models, and fixed cost normalizer).
   - `warm_val`: 20% of unique queries (used ONLY for selecting `honest_best_fixed`, tuning regularization/shrinkage hyperparameters, and calibration).
3. **Online Adaptation Stream** (`N = 4,418` queries):
   - `P0` (Control, in-distribution): 1,000 queries sampled with `split_seed=42` from `llmrouter_generic/test`.
   - `P1` (Memory): `memory_locomo/train` (885) + `memory_longmemeval/train` (277) = 1,162 queries.
   - `P2` (Time-series): `timeseries/train` = 976 queries.
   - `P3` (Multimodal math/geometry): `multimodal_mathvista/train` (800) + `multimodal_geometry3k/train` (480) = 1,280 queries.
   - Stream modes: **`blocks`** (`P0 → P1 → P2 → P3`) and **`interleaved`** (seeded shuffle of all 4,418 stream queries).
4. **Frozen Untouched Final Test Set** (`N = 3,432` queries):
   - Remaining 2,729 queries of `llmrouter_generic/test` + `memory_locomo/test` (314) + `memory_longmemeval/test` (101) + `timeseries/test` (127) + `multimodal_mathvista/test` (100) + `multimodal_geometry3k/test` (61).
   - **NEVER** used for model fitting, hyperparameter selection, threshold tuning, or fixed-model selection!
5. **Pre-Decision Feature Constraint**:
   - Features are extracted *exclusively* from `query` text. `task_name`, `metric`, `ground_truth`, `response`, `output_tokens`, `response_time`, and `performance` are strictly excluded from decision-time inputs (enforced by automated leakage unit tests).

---

## 2. Reward, Cost & Statistical Inference Protocol

- **Monetary cost**: `cost = (input_tokens * input_price_per_1m + output_tokens * output_price_per_1m) / 1e6`, computed from the active `ModelRegistry` pricing table at time $t$.
- **Composite utility**: $U(t, k) = \alpha \cdot \text{perf}_{t,k} - \beta \cdot (\text{cost}_{t,k} / c_{95,\text{warm}})$, where $c_{95,\text{warm}}$ is the 95th-percentile cost computed **once** on `warm_train`.
  - Setting A (Quality-focused): $(\alpha, \beta) = (1.0, 0.0)$.
  - Setting B (Cost-aware balanced): $(\alpha, \beta) = (0.8, 0.2)$.
  - Setting C (Aggressive cost-saving Pareto sweep): $\beta \in \{0.0, 0.1, 0.2, 0.4, 0.6\}$.
- **Seeds**: 5 independent random seeds (`seeds = [42, 43, 44, 45, 46]`) controlling stream permutation within phases, bandit sampling, feedback subsampling, and noise injection.
- **Confidence Intervals**:
  - Within-stream paired differences against `honest_best_fixed`: **1,000-resample paired bootstrap 95% CIs** over queries (preserving query pairing) + across-seed mean and Student-t / bootstrap 95% CI.
  - All estimator IDs are labeled honestly (`paired-bootstrap-95`, `student-t-95-df4`) — never mislabeled as normal approximations.

---

## 3. Experiment Suite (E01–E16)

| ID | Experiment | Hypothesis / Purpose | Primary Failure / Falsification Condition |
|---|---|---|---|
| **E01** | Dataset Integrity & Leakage Audit | Verify checksums, duplicates, zero cross-split text overlap, missing values, and model coverage on `xRouteBench`. | Any undetected overlap or malformed rows. |
| **E02** | Model Specialization & Oracle Gap | Quantify per-domain best models, tie rates (reproducing LLMRouter Issue #210), and gap between best fixed model, domain-oracle, and per-query oracle. | No meaningful cross-domain specialization. |
| **E03** | Winner-Label Tie Bias Reproduction & Tie-Free Fix | Reproduce `idxmax` `repo` vs `cheapest` tie bias vs. decoupled per-model reward regression (Ridge, LightGBM, kNN-reg). | Tie-free regression fails to beat winner-label `idxmax` kNN. |
| **E04** | Offline Cost-Quality Pareto Frontier | Evaluate offline policies on untouched frozen test across $\beta \in \{0.0, 0.1, 0.2, 0.4, 0.6\}$; compare cost reduction at matched quality vs. `honest_best_fixed`. | Learned router dominated by fixed models across the Pareto curve. |
| **E05** | Full-Info Drift Reproduction (`blocks` & `interleaved`) | Independently reproduce `LLMRouter` PR #209 dynamics and compare `RouteForge-SGA` against `Winner-kNN`, `Reward-kNN`, `DiscountedTracker`, and `HonestBestFixed`. | `RouteForge-SGA` fails to beat `Winner-kNN` and `HonestBestFixed`. |
| **E06** | **Primary Experiment**: Realistic Selected-Action Bandit Feedback (`blocks` & `interleaved`, 5 seeds) | Compare `RouteForge-SGA` vs. un-gated `Discounted-LinUCB`, `Discounted-Tracker`, `Winner-kNN`, `Reward-kNN`, `HonestBestFixed` when ONLY the chosen model's outcome is observed. | `RouteForge-SGA` fails to beat un-gated bandit or degrades below `HonestBestFixed`. |
| **E07** | Sparse Feedback Regime ($p_{\text{fb}} \in \{1.0, 0.5, 0.25, 0.10\}$) | Measure sample efficiency and safe gating when 50%–90% of requests receive no feedback. | Catastrophic collapse under 10–25% feedback. |
| **E08** | Delayed Feedback ($D \in \{0, 50, 200, 500\}$ requests) | Test idempotent delayed-feedback queue and staleness resilience. | Policy diverges or leaks future outcomes. |
| **E09** | Noisy & Poisoned Feedback Robustness | Inject 15% random label noise and adversarial reward-flipping attacks on a subset of requests; verify `ForgeGuard` anomaly quarantine & rollback. | Poisoned feedback causes persistent quality collapse. |
| **E10** | Dynamic Price Shift & Provider Outage | Double prices of top models mid-stream and simulate a provider outage (`Together` unavailable / top model offline); verify zero-retrain decoupled cost adaptation & strict eligibility. | Any ineligible model selected or decoupled model fails to outperform coupled scalar router. |
| **E11** | New-Model Cold-Start Onboarding | Hold out 2 strong models during warm-start (`llama-4-maverick`, `gpt-oss-120b`), introduce them mid-stream, measure calibration speed vs. baselines. | Router never discovers or over-explores new models. |
| **E12** | Uncertainty Calibration & Selective Abstention / Escalation | Evaluate ECE, Brier score, and risk-coverage curve of `RouteForge-SGA`'s calibrated quality & epistemic uncertainty; test selective escalation to fallback model. | Uncertainty is uncalibrated or abstention fails to improve selective risk. |
| **E13** | Ablation Study (`SGA` vs. `NoGuard` vs. `NoShrinkage` vs. `CoupledCost` vs. `Static`) | Isolate the exact contribution of each component across `blocks` and `interleaved` bandit streams. | Component shows zero or negative marginal value (reported honestly if so!). |
| **E14** | Online Total Economics & Break-Even Analysis (Online SA-BEP / SA-CR) | Compute total net benefit including inference cost, exploration regret, judge/feedback acquisition cost (`$0.0005`–`$0.005`/eval), and CPU overhead; find break-even volume. | Routing savings never recover feedback/judge cost (report exact break-even threshold honestly!). |
| **E15** | Router-Only Latency & Throughput Benchmark | Measure CPU P50/P95/P99 routing decision latency and update latency on 2-core devbox. | Router decision P99 > 25 ms on CPU. |
| **E16** | Frozen Final Test Evaluation & Off-Policy IPS/DR Audit | Evaluate final frozen checkpoints on the 3,432 untouched held-out test queries and audit logged-propensity SNDR diagnostics (ESS, weight clipping). | Untouched test diverges from stream findings or ESS collapses without warning. |
