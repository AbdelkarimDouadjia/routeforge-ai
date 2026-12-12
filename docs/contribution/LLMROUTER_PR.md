# Draft for maintainers · kNN batch label ties

**Status** Local proposal only. [Issue #210](https://github.com/ulab-uiuc/LLMRouter/issues/210) is open. The original reporter expressed interest. Before submission ask whether they are working on this and offer the tests or review first. Do not open a competing PR while someone owns the fix. No public comment has been sent.

### Suggested title

Allow optional lowest-cost tie breaking for kNN training labels

### Problem and reproduction

Two candidate rows for a single query have equal performance. The current grouping takes the first maximum. Reversing the rows therefore changes the supervised class. Nonunique DataFrame indices can also expand a label lookup to several rows.

~~~python
import pandas as pd
d = pd.DataFrame(dict(query=["q","q"], model_name=["Z","B"],
                      performance=[1.,1.], cost=[.3,.1]))
for rows in (d, d.iloc[::-1]):
    print(rows.loc[rows.groupby("query").performance.idxmax(), "model_name"].tolist())
~~~

### Proposed behavior

Keep first maximum by default, preserving established labels for ordinary unique indices. Use positional indices for unambiguous lookup. Setting optional.tie_breaking to cheapest selects the lowest finite nonnegative numeric cost among **exact** top ties. Resolve equal cost by model name. A slightly lower performance never qualifies. Reject malformed or missing tied costs. Untied rows need no cost. No tariff is inferred from latency or tokens.

### Validation

[Release patch](llmrouter_issue210_rc.patch) against f026119a18376596ea7254c20493ab5987ed0953, still the upstream default head on December 12, 2026. It equals the archived [M3 patch](llmrouter_issue210_m3.patch) plus `pytest.importorskip("torch")` in the trainer test, following upstream's conftest convention so the test skips instead of failing without torch. [Reproduction commands](PHASE3_STATUS.md). Ten checks passed, including trainer ingest, sklearn fit, save and prediction with controlled embeddings and Torch substitutes. Full package initialization, real embedding inference, GPU and upstream CI are unverified.

Reversing xRouteBench generic rows changed 4,198 of 4,487 training labels and 3,581 of 3,729 test labels under the original tie rule. The files lack comparable prices. For a deterministic stress check only, assign sorted model codes modulo three as synthetic prices. The optional rule then changed zero model labels under reversal in either split and preserved maximum performance. The harness separately compares to a sorted reference. This establishes label behavior only.

### Scope and review questions

Batch labels only. No changes to voting, online training, embedding computation or other router families. Two training query strings have multiple embedding IDs. A stable model label does not guarantee identical chosen rows or embeddings. Use one embedding per query. Check compatibility with [incremental work #208](https://github.com/ulab-uiuc/LLMRouter/pull/208) and [drift evaluation #209](https://github.com/ulab-uiuc/LLMRouter/pull/209). Does the project prefer this opt-in key or a common label selector across trainers?

## Draft issue comment (not sent)

Post only with the owner's approval. It defers to the reporter, who offered a PR in the issue.

> Thanks for the clear write-up. I hit the same row-order dependence and wrote a small kNN-only patch with tests while reproducing it. I don't want to duplicate your PR. Are you still planning to send one?
>
> If useful, I can share what I have for you to fold in or review:
> * opt-in cheapest tie-breaking among exact top ties, with the current first-maximum behavior as the default;
> * equal costs resolved by model name, missing or invalid tied costs rejected, untied rows needing no cost;
> * positional indexing so non-unique DataFrame indices don't expand a label lookup;
> * ten targeted tests, two of which run the kNN trainer's ingest, fit, save and predict with fixed embedding vectors. They pass with real CPU torch, and the trainer test skips without torch like the other router tests. The existing suite shows no new failures locally on Windows. I haven't run your GitHub CI.
>
> I used `tie_breaking: cheapest` as the config key, but your `label_tie_break` naming works too, and a shared selector across the trainers you listed may be better than a kNN-only option. Happy to follow whatever you and the maintainers prefer.

### Evidence levels

Checked December 12, 2026 on Windows with Python 3.12 against a fresh f026119 checkout.

| Level | Status |
|---|---|
| Helper unit and regression tests | 8 passing |
| Trainer integration, RouteForge isolation harness (stubbed Torch) | 2 passing (`scripts/m3_knn_check.py`, patch SHA-256 a977e98c…) |
| Trainer integration with the full upstream dependency set (real CPU torch 2.15, transformers) | 2 passing. Only the `.pt` embedding loader is stubbed with fixed vectors. |
| Upstream CI command (`pytest tests/test_hermes_handoff.py tests/test_websocket.py`, pytest only) | 11 passed, 1 skipped, same as unpatched. With the patch tests added and no torch: 19 passed, 2 skipped. |
| Whole upstream `tests/` with full dependencies | Unpatched: 101 passed, 2 failed, 4 skipped, 13 collection errors. Patched: 111 passed with the identical failures and errors. These pre-existing Windows failures are unrelated to the patch. |
| GitHub Actions on the upstream repository | Not run |
| Real Longformer embeddings, GPU | Not run |
| Submitted upstream | No |
| Accepted upstream | No |
