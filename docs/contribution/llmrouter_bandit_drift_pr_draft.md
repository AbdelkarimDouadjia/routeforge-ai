# Upstream Contribution Draft #1 — `ulab-uiuc/LLMRouter`

> **Status**: Prepared locally for owner review (`AbdelkarimDouadjia`). **NOT submitted publicly** pending explicit owner authorization.  
> **Target Repository**: `ulab-uiuc/LLMRouter` (inspected at `main @ f026119a18`, 2026-12-02)  
> **Related Open Items**: PR #208 (`shaikn6`), PR #209 (`shaikn6`), Issue #210 (`shaikn6`), Issue #164 (`swamy18`)  
> **Attribution**: Directly credits and complements `shaikn6`'s drift-stream protocol in PR #209 and tie-label analysis in Issue #210 without duplicating their incremental trainer implementation.

---

## 1. Summary of Verified Limitation

In `ulab-uiuc/LLMRouter`:
1. **Tie-Order Bias (Issue #210)**: `llmrouter/models/knnrouter/router.py:59-61` (and `mlprouter`, `svmrouter`, `causallm_router`, `mfrouter`) builds single-winner training targets via `groupby("query")["performance"].idxmax()`. Independently reproduced on `ulab-ai/xRouteBench`: **93.54%** of `llmrouter_generic/train` queries and **96.03%** of `test` queries have multiple models tied for maximum performance. Row ordering decides labels, and under `repo` ordering incremental kNN degrades below static kNN and trails `honest_best_fixed` by `-0.0594` to `-0.0674`.
2. **Full-Information Evaluation Assumption (PR #209 Limitation)**: `benchmark_pipeline/DRIFT.md` explicitly notes as a limitation: *"After each window the outcomes of all 18 models are revealed, which a deployed router never sees. Partial (bandit) feedback, where only the chosen model's outcome is observed, is not simulated."*
3. **Missing Tie-Free Online Bandit / Safe Fallback Router**: Under realistic selected-action bandit feedback, even PR #209's `knnreg` and non-contextual decayed trackers drop significantly below `honest_best_fixed` on both `blocks` and `interleaved` streams.

---

## 2. Proposed Complementary PR (Small, Reviewable Scope)

**Title**: `feat(drift): add selected-action bandit feedback mode, tie-free decoupled reward regression, and Issue #210 regression tests`

### Changes Included
1. **`benchmark_pipeline/drift_stream.py` & `run_drift.py`**:
   - Add `--feedback-mode {full_info,bandit}` (default `full_info` for backward compatibility with PR #209) plus `--feedback-rate` and `--feedback-delay`.
   - Under `bandit`, reveal ONLY `(chosen_model, perf, input_tokens, output_tokens, cost)` and log `propensity` for optional SNDR counterfactual evaluation.
2. **`llmrouter/models/decoupled_bandit/` (new optional router plugin)**:
   - Tie-free decoupled quality + token-cost hierarchical contextual bandit (`RouteForge-SGA`) that eliminates `idxmax` tie collapse, survives provider price changes without retraining, and includes a model-free canary `ForgeGuard` safe fallback when contextual routing underperforms `honest_best_fixed`.
3. **`tests/test_tie_label_invariance.py`**:
   - Minimal regression test reproducing Issue #210 (row permutation flips `idxmax` labels) and asserting invariance for per-model reward regression trainers.

---

## 3. Verification & Backward Compatibility (Phase 2 Verified Patch)
- **Upstream Base Commit**: `ulab-uiuc/LLMRouter @ f026119a18376596ea7254c20493ab5987ed0953`
- **Exported Minimal Patch**: [`docs/contribution/llmrouter_issue210_tie_fix.patch`](llmrouter_issue210_tie_fix.patch) (vectorized `select_best_routing_rows()` in `llmrouter/utils/dataframe_utils.py`, wired into `KNNRouter`, `MLPRouter`, and `SVMRouter`, with `tests/test_tie_breaking_issue210.py`; verified cleanly with `git apply --check`).
- Zero breaking changes to existing `LLMRouter` configs (`tie_breaking="first"` preserves legacy `idxmax()` behavior; default `"cost_aware"` is 100% row-order invariant and prefers lower `cost`/`response_time`/`token_num` on ties).
- **Real Upstream Execution (`pytest -v tests/test_tie_breaking_issue210.py`, including 50,544-row `default_routing_train_data.jsonl`)**:
```text
tests/test_tie_breaking_issue210.py::test_cost_aware_tie_breaking_is_row_order_invariant PASSED [ 33%]
tests/test_tie_breaking_issue210.py::test_drop_all_tie_and_random_modes PASSED [ 66%]
tests/test_tie_breaking_issue210.py::test_example_dataset_tie_invariance PASSED [100%]
============================== 3 passed in 4.42s ===============================
```

