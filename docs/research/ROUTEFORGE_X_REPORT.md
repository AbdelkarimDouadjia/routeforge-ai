# RouteForge-X: Auditing the Limits of Cost-Aware LLM Routing

**Status:** Closed research summary (public companion to stable release `v0.3.0`).  
**Repository boundary:** This public repository preserves the audited stable `v0.3.0` codebase (**97** CI-verified tests). The full three-round RouteForge-X experimental code, scripts, and **137**-test suite are archived separately in a private research archive to keep this public repository clean and free of experimental artifacts.  
**Spend & hardware:** $0 paid API inference, $0 cloud compute; Intel Core i7-8550U (4C/8T CPU), 24 GB RAM.

> **Executive verdict:** RouteForge-X **did not** establish superiority over CARROT-kNN or Avengers-Pro, **did not** produce an official RouterArena ranking, and claims **no state-of-the-art performance and no algorithmic novelty** (its decision rule is CARROT's plug-in utility rule). On a single, pre-registered, custodian-executed external test on SPROUT (`n = 6,637`), RouteForge-X cleared its primary contrast against a validation-fitted non-contextual model mixture (`+2.94 pt` more cost saved at `−0.68 pt` macro accuracy, inside a 3-point noninferiority margin), reproduced identically by independent scratch-built code. Independent adversarial review confirmed the arithmetic while showing the win is fragile: a trivial `always-gpt-4o-mini` policy nearly passes the same test, the cost gap varies from `+0.55` to `+7.71 pt` across price tables, and the accuracy margin fails on both the overlap-free and near-duplicate-free subsets. Algorithm development was closed on this evidence.

---

## 1. Study Design & Evaluation Separation

```mermaid
flowchart TB
  subgraph DEV["Development Environment (Approved Train / Dev Data Only)"]
    TRAIN["xRouteBench, RouterBench,\nLLMRouterBench seed-42 train, SPROUT train+val"]
    FEAT["Query Representation\nTF-IDF (1-2 gram, 100k) + MiniLM-L6-v2"]
    QUAL["Per-Model Quality Heads\nTie-Aware Multilabel Logistic Regression"]
    COST["Per-Query Cost Estimator\nMiniLM 25-NN Mean Cost"]
    RULE["Plug-In Utility Rule (CARROT-equivalent)\nargmax_m  p_hat_m(x) - lambda * 100 * c_hat_m(x)"]
    TRAIN --> FEAT --> QUAL --> RULE
    FEAT --> COST --> RULE
  end
  subgraph FREEZE["Pre-Registration & Cryptographic Freeze"]
    REC["Frozen Commit + SHA-256 Receipt\nLocked weights, lambda grid, deployable setting"]
  end
  subgraph EVAL["Isolated Evaluation & Independent Reproduction"]
    ISO["Audit-Hook Isolation / Fresh Custodian Agent"]
    OUT["Single-Pass Frozen Evaluation\nPaired Stratified Bootstrap + Scratch-Built Reproduction"]
  end
  RULE --> REC --> ISO --> OUT
```

---

## 2. Progression Across Three Research Rounds

| Round | Target & Data Status | Key Outcome |
|---|---|---|
| **Stage 0 & Round 1** | RouterArena (rules & aggregate cache counts only); xRouteBench & RouterBench (dev) | Zero-spend competitive RouterArena submission proved infeasible (official free cache covers the full 8,400 split for `gpt-4o-mini` only; all top leaderboard routers pay for 2025–2026 models). Dev tournament proved tie-aware multilabel beats first-index winner labels by `+15.5` to `+21.0` dev points, but learned policies lost to best fixed on xRouteBench P0 and degraded up to `−18` points under shifted phases. |
| **Round 2** | LLMRouterBench performance-cost (`13` models, `10` datasets, `12,448` prompts; seed-42 untouched test `n = 3,738`) | RouteForge-X achieved `45.4%` discrete / `47.0%` interpolated CostSave and `5.7%` PerfGain vs. tuned Avengers-Pro `34.4%` / `37.5%` and `4.8%`. **Primary H1 failed:** paired 95% CI for interpolated CostSave diff = **`[−8.2, +29.4]` pt**. Independent review exposed asymmetric grids, wide individual CIs (`20.1%–66.6%`), and 70% cross-seed overlap. |
| **Round 3 (Diagnostics)** | LLMRouterBench (now examined data, exploratory) | Audited all `161,520` raw records (`1,574` API failures, `504` cost-unrecorded, `304` absent) and corrected Round 2's filled-row claim. Equal `8 × 61` budgets showed CARROT-kNN ≥ RFX > AvP (all CIs cross 0), while a task-family LP reached `62.8%`. LODO failed on `7/10` unseen datasets (quality-ranking shift; all 3 fixes failed); benign wrappers flipped `14–24%` of RFX choices. |
| **Round 3 (Fresh Test & Falsification)** | SPROUT test (`n = 6,637`, `6` families, `13` models; single custodian run after freeze) | **Primary met (narrow):** RFX beat the validation-fitted non-contextual mixture by `+2.94 pt [+2.71, +3.16]` cost save at `−0.68 pt [−2.52, +1.25]` accuracy (within 3-pt margin). Tied CARROT-kNN (`−0.13 pt`, Holm *p* = 0.88). Failed to preserve `gpt-4o` accuracy (`−1.59 pt [−4.41, +1.16]`). Independent scratch-built reproduction matched every choice (`0` mismatches) and established five material caveats. |

---

## 3. Round 2 Frontier & Round 3 Missing-Outcome / Equal-Budget Audits

![LLMRouterBench Seed-42 Cost-Quality Frontier](figures/fig1_lrb_frontier.svg)

Auditing all **161,520 raw records** in LLMRouterBench's 13-model performance-cost setting (`ynulihao/LLMRouterBench` @ `811df08b`, `bench-release.tar.gz` SHA-256 `b79f8cde...c8f1`) revealed that `BaselineDataLoader` and `AvengersProAdaptor` collapse distinct states into `(score=0, cost=0)`:
* **1,574 API execution failures** (`1,251` on `qwen3-235b-a22b-thinking-2507`; `hle` 920, `livecodebench` 216, `mmlupro` 194).
* **504 graded responses with unlogged `$0` cost** (`499` on `gpt-5` in `hle`, mean `7,898` / median `5,106` completion tokens, mean score `0.2645`). On seed-42 test (`n = 3,738`), `gpt-5` has `151` zero-cost rows: `39` graded correct plus `112` with `(score=0, cost=0)`, of which `108` are graded-incorrect HLE answers with real token usage and `4` are empty/zero-usage rows (correcting Round 2's earlier filled-row attribution).
* **112 empty responses**, **47 zero-usage rows**, **304 adaptor-filled absent cells** (`278` `gpt-5-chat` on `tau2` plus `26` from two prompt-text mismatches), and missing `encoding="utf-8"` in `baselines/data_loader.py` (skipping 3 datasets after logging a warning under Windows `cp1252`).

![Missing-Outcome Sensitivity and Equal-Budget Development Comparison](figures/fig4_missing_outcomes_and_fairness.svg)

Under every missing-outcome treatment (official, OLS-imputed GPT-5 cost, common support), the RouteForge-X vs. Avengers-Pro 95% CI spans zero. Under equal `8 × 61` development tuning budgets, CARROT-kNN (`47.5%`) matched or exceeded RouteForge-X (`44.3%`; CI `[−27, +27]` pt), while a calibration-fit **task-family LP** using the dataset label achieved `62.8%` CostSave. Developer-reported Primitive Router Lite (`49.2%`) could not be reproduced or compared because its 30-model roster shares zero models with LLMRouterBench and its evaluation harness is unreleased.

---

## 4. Generalization Failure & Prompt Sensitivity

![Generalization Failure Under Shift and Benign-Context Sensitivity](figures/fig3_shift_and_robustness.svg)

* **Leave-one-dataset-out (LODO):** Frozen RouteForge-X fell below GPT-5 on **7 of 10** unseen datasets (mean `−4.4 pt`, worst `tau2` `−20.6 pt` and `livemathbench` `−16.7 pt`). Oracle decomposition showed quality-level and ranking errors (Spearman $\rho \approx 0$ on `aime` and `livemathbench`) drive regret—not cost estimation. Prior shrinkage (`−5.6 pt`), dataset balancing (`−5.4 pt`), and observed-only label hygiene (`−4.9 pt`, collapsing in-distribution CostSave to `12.5%`) all failed.
* **Benign-context sensitivity:** Harmless prefixes, suffixes, and instructions flipped **14.4%–23.7%** of RouteForge-X choices (vs. `4.4%–7.7%` for Avengers-Pro), driven by TF-IDF quality shifts (`|\Delta \hat{p}| \approx 0.04`) exceeding the `0.028` median top-2 utility margin. Wrapper augmentation worsened sensitivity (`16.2%–26.6%`) and cut CostSave from `55.3%` to `41.3%`.

---

## 5. Protected External SPROUT Test & Independent Falsification

All methods received equal `8 × 61` tuning budgets on `CARROT-LLM-Routing/SPROUT` train (`n = 31,452`) and validation (`n = 6,636`), and all parameters, reference model (`openai-gpt-4o`), and hypotheses were frozen before a context-isolated custodian downloaded and ran the untouched test split (`n = 6,637`, SHA-256 `d40ac32d...948f`) once:

![Protected SPROUT Test Evaluation and RA-39 Sensitivity Checks](figures/fig2_sprout_contrasts.svg)

| Policy (Frozen Setting) | Test Macro Acc | $\Delta$ vs. `gpt-4o` | Cost Save vs. `gpt-4o` | Total Cost ($) |
|---|---:|---:|---:|---:|
| `openai-gpt-4o` (pre-declared reference) | 75.74% | — | 0.00% | $33.16 |
| **RouteForge-X** (C=0.3, k=25, s51) | **74.15%** | −1.59 pt | **93.30%** | $2.22 |
| CARROT-kNN (`kcv`, s51) | 74.01% | −1.72 pt | 93.42% | $2.18 |
| Avengers-Pro (c100, k=1, s14) | 76.05% | +0.31 pt | 92.08% | $2.62 |
| Non-contextual mixture (33.5% `4o-mini` / 66.5% `llama-3.3-70b`) | 74.83% | −0.90 pt | 90.36% | $3.20 |
| Task-family LP *(uses family label)* | 73.78% | −1.96 pt | 94.78% | $1.73 |

An independent adversarial review rebuilt the evaluation from raw parquet without importing `routeforge`, reproducing all `61 × 6,637` choices (`0` mismatches) and every contrast, while establishing five critical limitations:
1. **Trivial baseline nearly passes:** `always-gpt-4o-mini` saves `+2.80 pt [+2.62, +2.99]` over the mixture at `−1.72 pt [−3.48, +0.13]` accuracy, missing the 3-pt margin by `0.48 pt`.
2. **Price-table sensitivity:** Halving `llama-3.3-70b`'s price shrinks the gap to `+0.55 pt`; doubling it raises it to `+7.71 pt`.
3. **Failed subset margins:** Removing `550` LLMRouterBench-overlapping prompts or `575` training near-duplicates causes the accuracy CI lower bound to drop outside `−3.0 pt` (`−3.18` and `−3.31`).
4. **Reference quality not preserved:** RouteForge-X trailed `gpt-4o` by `−1.59 pt [−4.41, +1.16]`; only Avengers-Pro cleared 3-pt noninferiority to `gpt-4o`.
5. **Narrow bootstrap scope:** Conditioned on frozen policies and 6 fixed families (`GPQA`, `n = 94`, carries 1/6 of macro weight where RouteForge-X trails the mixture by `−8.2 pt`).

---

## 6. Supported Conclusions & Documented Future Work

* **Supported:** Tie-aware supervision strongly beats first-index winner labels when top ties dominate; CARROT-style per-query routing saves ~30% spend over a fixed mixture on SPROUT within a 3-pt accuracy margin (bounded to those families and price table); raw benchmark auditing and equal-budget/non-contextual baselines prevent overstating router gains.
* **Not supported:** No superiority over CARROT-kNN or Avengers-Pro, no algorithmic novelty, no SOTA claim, no official RouterArena score, no zero-shot transfer to unseen datasets, and no robustness below 5% under benign context.
* **Future research (documented only, not executed):** **Few-shot workload calibration**—probing a small stratified labeled batch on a target workload to recalibrate per-model quality levels and rankings while charging full labeling/exploration cost against net serving savings on a genuinely fresh corpus.
