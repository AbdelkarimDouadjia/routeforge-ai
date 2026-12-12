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

[Patch](llmrouter_issue210_m3.patch) against f026119a18376596ea7254c20493ab5987ed0953. [Reproduction commands](PHASE3_STATUS.md). Ten checks passed, including trainer ingest, sklearn fit, save and prediction with controlled embeddings and Torch substitutes. Full package initialization, real embedding inference, GPU and upstream CI are unverified.

Reversing xRouteBench generic rows changed 4,198 of 4,487 training labels and 3,581 of 3,729 test labels under the original tie rule. The files lack comparable prices. For a deterministic stress check only, assign sorted model codes modulo three as synthetic prices. The optional rule then changed zero model labels under reversal in either split and preserved maximum performance. The harness separately compares to a sorted reference. This establishes label behavior only.

### Scope and review questions

Batch labels only. No changes to voting, online training, embedding computation or other router families. Two training query strings have multiple embedding IDs. A stable model label does not guarantee identical chosen rows or embeddings. Use one embedding per query. Check compatibility with [incremental work #208](https://github.com/ulab-uiuc/LLMRouter/pull/208) and [drift evaluation #209](https://github.com/ulab-uiuc/LLMRouter/pull/209). Does the project prefer this opt-in key or a common label selector across trainers?
