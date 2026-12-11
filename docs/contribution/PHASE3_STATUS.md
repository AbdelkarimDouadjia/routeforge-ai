# Upstream verification, 2026-12-12

These are local findings. No issue, PR or upstream write was made. Both historical patches passed `git apply --check` and applied in separate clean sparse clones at the revisions below. Windows line endings in the patch files triggered whitespace warnings on apply. Preserve the originals as historical artifacts.

## LLMRouter

[MIT, f026119a18376596ea7254c20493ab5987ed0953](https://github.com/ulab-uiuc/LLMRouter/tree/f026119a18376596ea7254c20493ab5987ed0953). [#208](https://github.com/ulab-uiuc/LLMRouter/pull/208) and stacked [#209](https://github.com/ulab-uiuc/LLMRouter/pull/209) remain open. The [drift protocol](https://github.com/ulab-uiuc/LLMRouter/blob/56efc99/benchmark_pipeline/DRIFT.md) reveals all models after each window. [#210](https://github.com/ulab-uiuc/LLMRouter/issues/210) remains open and [kNN](https://github.com/ulab-uiuc/LLMRouter/blob/f026119a18376596ea7254c20493ab5987ed0953/llmrouter/models/knnrouter/router.py#L59-L61) still uses first maximum.

Correction to the [older audit](../ISSUE_AND_PR_AUDIT.md) — [#164](https://github.com/ulab-uiuc/LLMRouter/issues/164) remains open but [#195](https://github.com/ulab-uiuc/LLMRouter/pull/195) merged a configured fallback chain, [#194](https://github.com/ulab-uiuc/LLMRouter/pull/194) added warnings, [#212](https://github.com/ulab-uiuc/LLMRouter/pull/212) added handoff candidate lists and [#213](https://github.com/ulab-uiuc/LLMRouter/pull/213) proposes in-memory fallback statistics. Avoid duplicating that work.

### Tie patch — hold

In the pinned checkout include `llmrouter`, `tests` and `data/example_data/routing_data`. Apply [the draft](llmrouter_issue210_tie_fix.patch) and run `uv run --isolated --no-project --python 3.12 --with pandas --with pytest python -m pytest -q -rs tests/test_tie_breaking_issue210.py`. All three draft tests passed including example data. They load the helper directly. Heavy trainer integration remains unverified.

Recounted raw generic Parquet rows using the following calculation for each grouping key.

```python
top = df.performance.eq(df.groupby(key).performance.transform("max"))
counts = top.groupby(df[key]).sum()
print(len(counts), counts.gt(1).sum())
```

Train has 4,199 ties among 4,487 query strings or 4,489 embedding IDs. Test has 3,581 among 3,729 for both keys. The raw files have no cost column. The draft's default therefore sorts on response time before token count, silently changing the training target. It covers kNN, MLP and SVM only. Other winner paths still use idxmax.

Independent reproduction in the patched checkout follows.

```python
import pandas as pd
import runpy
pick = runpy.run_path("llmrouter/utils/dataframe_utils.py")["select_best_routing_rows"]
d = pd.DataFrame(dict(query=["z","z","a"], model_name=["A","B","C"],
                      performance=[1,1,1], cost=[.3,.1,.1]))
print(d.loc[d.groupby("query").performance.idxmax()].model_name.tolist())  # C,A
print(pick(d, tie_breaking="first").model_name.tolist())  # A,C
d.index = [0,0,1]
print(pick(d, tie_breaking="cost_aware").model_name.tolist())  # C,A,B
```

The last result returns both z rows through label-based indexing. Preserve the legacy default and group order, use unique positional indices internally and require explicit prices for cheapest mode. Coordinate with #210's author before expanding scope. The [PR template](https://github.com/ulab-uiuc/LLMRouter/blob/main/.github/pull_request_template.md) calls for affected routers, documentation and tests. The draft lacks configuration documentation.

## vLLM Semantic Router

[Apache-2.0, ede209ede9b86b109b2039216bdb7fb5b73b400a](https://github.com/vllm-project/semantic-router/tree/ede209ede9b86b109b2039216bdb7fb5b73b400a), latest release [v0.5.0](https://github.com/vllm-project/semantic-router/releases/tag/v0.5.0). [#2346](https://github.com/vllm-project/semantic-router/issues/2346) closed after [#3913](https://github.com/vllm-project/semantic-router/pull/3913) replaced evaluation with sr-bench. [#3503](https://github.com/vllm-project/semantic-router/pull/3503) closed unmerged. Reviewers acknowledged the estimator naming fix but still identified worker-defined sample counts and ignored priors. [#2333](https://github.com/vllm-project/semantic-router/issues/2333) and [#2975](https://github.com/vllm-project/semantic-router/issues/2975) remain open. [#7148](https://github.com/vllm-project/semantic-router/pull/7148) already added candidate evaluation, calibration, static mixtures and budget comparisons using full recordings.

### Go harness — hold

The [draft](vllm_sr_decision_model_eval_harness.patch) creates two new files. Clean application tests no existing lines. Current [selector](https://github.com/vllm-project/semantic-router/blob/ede209ede9b86b109b2039216bdb7fb5b73b400a/src/semantic-router/pkg/selection/decision_model.go) uses the returned choice. The test hardcodes that choice from query words while priors change probabilities only. Seed arguments are unused. The manifest hashes sorted IDs alone, accepts replacement outcomes and reordered replay, and can be resealed from a subset. Absent map entries score zero. The claimed exact t interval uses an approximation for unlisted degrees of freedom. At 11 degrees it uses 2.17818 versus SciPy's 2.20099.

The checkout requests Go 1.25.0. No Go or Docker executable was available and Ubuntu WSL2 failed with HCS_E_HYPERV_NOT_INSTALLED. No Go pass is claimed. On a prepared full checkout, run `go test ./pkg/selection -run TestDecisionModelEvalHarness` from `src/semantic-router` after applying the draft. Require independent manifest ownership, mutation tests, explicit missing-outcome errors and a prior perturbation that switches the selected arm before reconsidering.

### Local PR draft — escape temporary paths in policy evaluation tests

In [policy_eval](https://github.com/vllm-project/semantic-router/tree/ede209ede9b86b109b2039216bdb7fb5b73b400a/src/training/model_selection/policy_eval) run `python -m pytest -q tests` with NumPy and pytest under Windows Python 3.12.1. The inherited tests interpolated Windows paths directly into regular expressions. The Users directory triggered an incomplete Unicode escape before the expected validation error could be checked. Pytest reported 8 failed and 32 passed including subcases. The same run after this test-only change reported 33 passed and 7 subtests passed. The two files are the only changes to this Python suite. Linux was not tested.

**Suggested description.** Escape the file path in four validation assertions so path separators and regex metacharacters match literally. Keep the line, duplicate ID and candidate assertions intact. The existing duplicate and out-of-range cases exercise this on Windows. The patch has no serving overhead or additional dependencies.

From the upstream root save the following diff and run `git apply --unidiff-zero` with the saved filename. Before any submission recheck for duplicates and observe the [acceptance and assignment process](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md). No tracking issue has been requested.

```diff
diff --git a/src/training/model_selection/policy_eval/tests/test_candidate_eval.py b/src/training/model_selection/policy_eval/tests/test_candidate_eval.py
index 308cc1a..b79f504 100644
--- a/src/training/model_selection/policy_eval/tests/test_candidate_eval.py
+++ b/src/training/model_selection/policy_eval/tests/test_candidate_eval.py
@@ -6,0 +7 @@ import json
+import re
@@ -260 +261 @@ class InputTest(unittest.TestCase):
-                ValueError, f"^{path}:3: duplicate estimate for id 'a', candidate 'm'$"
+                ValueError, f"^{re.escape(str(path))}:3: duplicate estimate for id 'a', candidate 'm'$"
@@ -279 +280 @@ class InputTest(unittest.TestCase):
-                    with self.assertRaisesRegex(ValueError, f"^{path}:1: "):
+                    with self.assertRaisesRegex(ValueError, f"^{re.escape(str(path))}:1: "):
diff --git a/src/training/model_selection/policy_eval/tests/test_policy_eval.py b/src/training/model_selection/policy_eval/tests/test_policy_eval.py
index 8228adc..53ddad5 100644
--- a/src/training/model_selection/policy_eval/tests/test_policy_eval.py
+++ b/src/training/model_selection/policy_eval/tests/test_policy_eval.py
@@ -6,0 +7 @@ import json
+import re
@@ -276 +277 @@ class ReadScoresTest(unittest.TestCase):
-                        ValueError, f"^{path}:3: duplicate id 'a'$"
+                        ValueError, f"^{re.escape(str(path))}:3: duplicate id 'a'$"
@@ -315 +316 @@ class ReadScoresTest(unittest.TestCase):
-                        ValueError, f"^{path}:5: duplicate id '{prefix}1'$"
+                        ValueError, f"^{re.escape(str(path))}:5: duplicate id '{prefix}1'$"
```
