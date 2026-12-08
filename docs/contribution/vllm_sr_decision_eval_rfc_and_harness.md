# Upstream Contribution RFC & Harness — `vllm-project/semantic-router` (v0.5 Ariadne)

> **Status**: Prepared locally for owner review (`AbdelkarimDouadjia`). **NOT submitted publicly** pending explicit owner authorization.  
> **Target Repository**: `vllm-project/semantic-router` (inspected at `main @ 96af6ca5f3`, 2026-12-07; Release `v0.5.0` Ariadne)  
> **Related Issues/PRs**: Open Epic **#2333** (`[Epic] Build reproducible decision-level routing evaluation`), Closed **#2346** (`subin9` invited a new decision-model routing benchmark on 2026-11-05), Closed **PR #3503** (`ethanjyx`, reviewed by `Xunzhuo`).

---

## 1. Context & Why This Aligns with v0.5 Ariadne

On 2026-11-05, maintainer `subin9` closed Issue #2346 with:
> *"The Evaluation Plane interfaces this protocol was built on were removed in #3913, and routing is moving to decision models, so I'm closing this as not planned. A benchmark for decision-model routing would be welcome as a new issue."*

Meanwhile, parent Epic **#2333** (`[Epic] Build reproducible decision-level routing evaluation`, labeled `accepted`, `roadmap`, `wg/evaluation-quality`) remains OPEN with four explicit completion criteria:
1. A maintained dataset contract expressing expected routing outcomes and evidence.
2. Deterministic execution of recipes/decision models without requiring upstream LLM completions.
3. Stable machine-readable reports exposing expected vs. actual decision/model plus signal evidence.
4. Explicit safety/exploration/protection graduation gates.

---

## 2. Exact PR #3503 Review Blockers Resolved in RouteForge's Reference Harness

Direct audit of `Xunzhuo`'s review comments on PR #3503 revealed **three concrete validity blockers** that our standalone reference implementation (`src/routeforge/benchmarks/vllm_sr_harness.py` + `tests/test_vllm_sr_harness.py`) explicitly solves and pins via regression tests:

| PR #3503 Blocker (`Xunzhuo` Review) | Root Failure Mode | RouteForge Reference Implementation Fix | Regression Test |
|---|---|---|---|
| **Blocker 1**: Unbound worker-supplied `planned` subset | A 12-case benchmark could submit 1 easy case per trial and still seal as complete | `DecisionModelEvalHarness.validate_and_seal()` derives `expected_case_ids` exclusively from the frozen server-owned `BenchmarkManifest` and raises `ValueError` on any omitted, duplicated, or reordered case or missing seed | `test_manifest_completeness_blocks_partial_submission` |
| **Blocker 2**: Unwired `quality_seed` prior initialization | Corpus froze per-arm `quality_seed`, but replay initialized all arms at default `0.5` | `ArmPriorSpec.quality_seed` and `prior_strength` directly initialize Beta$(\alpha_k, \beta_k)$ posteriors; sensitivity test confirms flipping `quality_seed` changes initial arm selection | `test_quality_seed_priors_provably_influence_decisions` |
| **Blocker 3**: Mislabeled statistical estimator IDs | Catalog registered `normal-95` while implementing Student-t ($df=31$) | `student_t_ci()` emits canonical exact estimator IDs (`student-t-95-df{n-1}`) matching the exact degrees of freedom | Verified in `test_manifest_completeness_blocks_partial_submission` and E16 sealed output |

---

## 3. Proposed New Issue & Minimal PR Plan for `vllm-project/semantic-router`
- **Step 1 (Issue)**: Open a concise proposal linked to Epic #2333 referencing #2346's closing note, proposing a standalone Go harness in `pkg/selection` exercising `DecisionModelSelector` deterministically with sealed manifest verification.
- **Step 2 (PR)**: Submit a clean, self-contained PR (`docs/contribution/vllm_sr_decision_model_eval_harness.patch`) with zero modifications to existing Go data-plane code, runnable in CI in `<0.1s` on CPU.

---

## 4. Phase 2 Verified Upstream Go Patch (`00e263c54d`)

- **Upstream Base Commit**: `vllm-project/semantic-router @ 00e263c54d62379477873d509f81797558bc6102`
- **Exported Patch**: [`docs/contribution/vllm_sr_decision_model_eval_harness.patch`](vllm_sr_decision_model_eval_harness.patch) (adds `src/semantic-router/pkg/selection/decision_model_eval_harness.go` and `decision_model_eval_harness_test.go`, verified cleanly with `git apply --check`).
- **Real Upstream Execution (`go test -v ./pkg/selection -run "TestDecisionModel"`)**:
```text
=== RUN   TestDecisionModelEvalHarnessRunsRealDecisionModelSelector
--- PASS: TestDecisionModelEvalHarnessRunsRealDecisionModelSelector (0.00s)
=== RUN   TestDecisionModelEvalHarnessRejectsTruncatedSubset
--- PASS: TestDecisionModelEvalHarnessRejectsTruncatedSubset (0.00s)
=== RUN   TestDecisionModelEvalHarnessRejectsInvalidQualitySeed
--- PASS: TestDecisionModelEvalHarnessRejectsInvalidQualitySeed (0.00s)
=== RUN   TestDecisionModelSelectorChoosesTheAnswer
--- PASS: TestDecisionModelSelectorChoosesTheAnswer (0.00s)
=== RUN   TestDecisionModelSelectorErrorsFallBack
--- PASS: TestDecisionModelSelectorErrorsFallBack (0.00s)
PASS
ok  	github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection	0.030s
```

