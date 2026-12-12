# Where RouteForge fits · 12 December 2026

**Claim only an integration and a reproducible negative result.** A follow-up design that precisely resolves the missing outcomes can leave completely wrong reported outcomes untouched. Rechecking a probability sample of all outcomes changes the threat model only if the second source is credible. Even resolving the correct sign on a finite workload may not justify a future change in policy.

## Comparison

Entries describe the linked method or artifact as reviewed. A dash means not established in the inspected evidence. It is not a categorical absence claim about an entire project.

| Work | Portfolio headroom and static choice | Pricing and adaptation | Selective or MNAR labels, rechecks, corruption | Feedback cost and partial identification | Abstention and commitment | Delay and sequential inference | Fallback and service |
|---|---|---|---|---|---|---|---|
| [RAP](https://arxiv.org/html/2611.34825v1) | Portfolio-specific, ties, predictors | Fixed benchmarks | Selective routing, different from response selection | — | Retrospective interpretation | Split family tests | — |
| [MARC](https://arxiv.org/html/2611.20417v1) | Frozen menu | Serving cost tolerance | Scored audit | Changes in audit size | Risk and coverage contract, retain, replace, defer | Split audit and test | — |
| [Coppock et al.](https://doi.org/10.1017/pan.2016.6) | — | — | Nonignorable attrition, sampled follow-up | Bounds after follow-up | Inconclusive effects possible | Fixed experiment | — |
| [Levis et al.](https://arxiv.org/abs/2204.02432) | — | — | Informative missingness, second-phase design | Identification under assumptions, efficient estimation | — | — | — |
| [Anytime OPE](https://arxiv.org/abs/2210.10768) | Target policy | Adaptive logging | Needs valid reward process and support | — | Time-uniform inference | Martingale confidence sequences | — |
| [Dueling feedback](https://arxiv.org/abs/2510.00841) | Pairwise preference | Contextual online updating | Comparisons, not independently trusted truth | Feedback efficiency | — | Bandit learning | — |
| [SaveRouter](https://arxiv.org/abs/2609.37402) | Model selection | Supervision budget | Samples multiple models | Amortized label cost | — | — | — |
| [SPIBB](https://proceedings.mlr.press/v97/laroche19a) | Baseline policy | Offline policy improvement | Insufficient action support | — | Constrain deviation from baseline | Batch RL | — |
| [TensorZero](https://github.com/tensorzero/tensorzero/tree/62eb8f63e8ec62018d70420dbf1a8c5d1c026315) | Variants | Experimentation | Feedback collection | — | Operational configuration | Feedback plumbing | Gateway |
| RouteForge release | Tie audit, frozen and greedy | Registry updates, offline adaptive trials | MNAR masks, trusted rechecks, shared-error counterexample | Request fees, worst-case bounds | One-look offline decisions | Delay stress only, no anytime claim | Local single-writer service |

## Consequences for design

[RAP Appendix J](https://arxiv.org/html/2611.34825v1) describes frozen split IDs, input metadata, evidence checks and release restrictions. The paper varies portfolio and predictor, uses 30 seeds with paired tests and Holm family adjustment, and finds gains concentrated in particular Omni-MATH portfolios. We could verify the specification, not a separately licensed runnable benchmark distribution. We use best single, virtual best, model ties and frozen predictions descriptively. No RAP reproduction or inferential portfolio search is claimed.

[MARC](https://arxiv.org/abs/2611.20417) separates policy construction, audit and held-out contract evaluation. MARC-P uses policywise bootstrap adjustments and margins. MARC-S uses simultaneous menu resampling. Both address risk of choosing the cheapest apparently feasible policy. Relative win share does not measure a service risk or coverage contract. Our audit assumes selectively hidden grades and charges for acquisition. Applying MARC unchanged to respondents would change the target. No head-to-head superiority follows.

[Double sampling with bounds](https://doi.org/10.1017/pan.2016.6) predates LLM routing. The [subsequent medical statistics paper](https://doi.org/10.1002/sim.10298) gives identification and robust estimation with additional sampling assumptions. [Active inference](https://proceedings.mlr.press/v235/zrnic24a.html) can allocate labels according to predictions. None of those names alone guarantees responses, identification or an unbiased adjudicator. Known, positive observation probabilities can justify inverse weighting. For MAR conditional on logged history, augment with prequential outcome regression and supported assignment propensities. Neither nuisance model repairs arbitrary hidden selection. [Delayed feedback](https://proceedings.mlr.press/v202/shi23g.html) needs an explicit arrival model or bounds. The adaptive logger and execution chain would need their own filtration and positivity argument before using anytime intervals.

## Artifact checks and exclusions

The [AutoBench matrix](M3_EXTERNAL.md) supplied explicit scores, costs and a license. The other candidates retain the [M2 review limitations](M2_CORPORA.md). GitHub default heads checked on December 12 include [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a), [TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench/tree/1f9c3aac01d82d27d81ef1f2ff3d04f279348ecb) and [RouterArena's tariff update](https://github.com/RouteWorks/RouterArena/pull/304). A refreshed price table cannot reconstruct costs for an old answer automatically. [ORBIT](https://github.com/LAMDA-Model-Reuse/ORBIT/tree/a037ec37ae31e8096246d8b0552e56f233b86a61) is a broad routing evaluation toolbox. [SaveRouter](https://github.com/LAMDA-Model-Reuse/SaveRouter/tree/250b7ef35a741c598aaf1bb264930d1e0bfd1a61) is a closer supervision comparator when multiple labels per request are available. No direct execution of these systems was attempted. See [specific upstream issues and integration checks](../contribution/PHASE3_STATUS.md).

The review is scoped, not exhaustive. Neither a new missing-data theorem nor first use of abstention, adaptive routing or economic evaluation is claimed.
