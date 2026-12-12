# Upstream verification, 2026-12-12

## Milestone 3 · kNN batch label draft

Use the [complete M3 patch](llmrouter_issue210_m3.patch) alone. It includes the earlier narrow helper, two trainer-path regression cases and configuration documentation. LF SHA-256 is 03c295f11e3677792aa0ac43f06f4fc9151d57146a0c0f362dab47a745311ab1. No upstream submission or acceptance.

**Maintainer summary.** [Issue 210](https://github.com/ulab-uiuc/LLMRouter/issues/210) reports row-order sensitivity. The proposed kNN option preserves first maxima by default, resets ambiguous DataFrame indices and permits explicit cheapest selection among exact top performers. It requires finite nonnegative numeric costs in comparable units on all tied winners, then uses stable model names for equal costs. No latency or token proxy. It changes batch training labels only. Model-vote ties, other routers and online updates are outside this patch. Keep the default for unpriced data.

At review, #210 remained open without comments. [PR 208](https://github.com/ulab-uiuc/LLMRouter/pull/208) adds another first-maximum path for incremental training. [PR 209](https://github.com/ulab-uiuc/LLMRouter/pull/209) documents this sensitivity and varies row ordering in drift experiments. Neither supplies this opt-in batch policy. [PR 213](https://github.com/ulab-uiuc/LLMRouter/pull/213) concerns fallback statistics. Coordinate with #210's author before submission and reconcile batch and incremental targets if #208 lands. The alternative vLLM harness stays on hold after the upstream refresh at [9bed14c](https://github.com/vllm-project/semantic-router/tree/9bed14c5809d3c421e2630c56c01ea408ed9c2b2).

**Reproduce.** After [local setup](../LOCAL_SETUP.md) and strict dataset checks, use a fresh path.

~~~powershell
git clone --filter=blob:none --sparse https://github.com/ulab-uiuc/LLMRouter.git .venv/knn-review
git -C .venv/knn-review checkout --detach f026119a18376596ea7254c20493ab5987ed0953
python scripts/m3_knn_check.py .venv/knn-review
~~~

[The check](../../scripts/m3_knn_check.py) extracts pinned Git blobs into a temporary directory, normalizes patch line endings and checks then applies the patch. On Windows Python 3.12.1, pandas 3.1.2, scikit-learn 1.10.0, PyYAML 6.0.4 and pytest 9.2.0, **10/10 passed**. Eight exercise the helper. Two run real YAML and JSONL ingestion, DataLoader, MetaRouter, KNNRouter, BaseTrainer, KNNRouterTrainer, scikit-learn fit and prediction, and a temporary pickle save. Embeddings are controlled vectors. Heavy package initializers and Torch are isolated, inference calls forbidden. The first isolation attempt wrongly classified Python integers as tensors in SciPy. A dedicated dummy tensor type corrected that fixture. Full package imports, real Torch, Longformer embeddings, checkpoint reload and upstream CI remain untested. In a fully installed upstream checkout apply the LF patch and run python -m pytest -q tests/test_knn_tie_breaking.py tests/test_knn_tie_fit.py before submission.

**Sensitivity.** Using the pinned generic xRouteBench splits, the default exactly reproduced existing labels in original order. Reversing rows changed the selected model for 4,198 of 4,487 train query strings and 3,581 of 3,729 test strings. There were 4,199 and 3,581 ties respectively. Two train strings map to multiple embedding IDs. Check that grouping by query is appropriate before use. These unpriced files support a sensitivity claim only. They cannot establish cost savings or better routing accuracy.

## Earlier verification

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

## Milestone 2 refresh · December 12, 2026

Fetched both repositories again in isolated sparse clones. The previous working directories already contained applied patches. Checking against those directories produced expected duplicate-file failures. Instead, use a temporary Git index populated with each fetched revision (`git read-tree origin/main` with a separate GIT_INDEX_FILE), and `git apply --cached --check` with the LF-normalized patch from the RouteForge Git blob. On Windows the CRLF copy of the historical tie patch failed against LF index contents. Both original patches passed after normalization.

* [LLMRouter f026119a](https://github.com/ulab-uiuc/LLMRouter/tree/f026119a18376596ea7254c20493ab5987ed0953) remains unchanged. The GitHub API still shows [#210](https://github.com/ulab-uiuc/LLMRouter/issues/210), [#209](https://github.com/ulab-uiuc/LLMRouter/pull/209) and [#213](https://github.com/ulab-uiuc/LLMRouter/pull/213) open. All three original helper tests passed locally again including the example dataset. They missed the duplicate-index failure described above.
* [vLLM Semantic Router 3dfc5dd](https://github.com/vllm-project/semantic-router/tree/3dfc5dd2ecaab760ee24695dfae34ea15bc59bc1) advanced ten commits. No changes were observed in the selection and Python policy evaluation directories relative to ede209e. [Publisher failover #8658](https://github.com/vllm-project/semantic-router/pull/8658) is relevant when drawing conclusions from multiple deployments sharing a gateway. The earlier objections to the Go harness still stand. Its new files passed the patch check only. No Go binary was available. The earlier Windows test fix remains relevant and unsubmitted.

### Revised local package for #210

[The narrower patch](llmrouter_issue210_knn_only.patch) targets kNN alone. It leaves the original winner rule and query order in place by default, resets duplicate indices before selection, and adds an optional `optional.tie_breaking: cheapest` rule. Only exact top-performance ties enter cost selection. Missing or invalid tied prices produce an error. When eligible prices match, model name determines the label. This still assumes comparable numeric prices, a single embedding per query and stable model IDs. The default retains row-order dependence by design. Teams with unpriced data must supply audited costs before choosing cheapest mode.

Apply the LF patch in a clean checkout of the pinned head, then run `python -m pytest -q tests/test_knn_tie_breaking.py`. Eight cases passed with the project virtualenv on Windows, using an isolated copy of the two unmodified upstream source files and the patch. The helper loads directly, without GPU dependencies. The first run exposed an integer-typed test fixture that rejected fractional performance under pandas. Changing its initial dtype to float fixed that fixture. The full trainer and package import graph remain unverified. Confirm integration and preferred behavior with maintainers before submission. No external issue or PR was opened.
