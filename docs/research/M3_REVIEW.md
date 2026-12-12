# Independent implementation review of the AutoBench first run

**Verdict.** The primary screen failed by construction. The arithmetic reproduces. This is a finite-panel result about a particular selection law, with no evidence of deployment readiness.

## Why the positive screen cannot pass

Let each paired comparison be a win (1), tie (½) or loss (0) for the challenger. The simulator always reveals wins and ties. It can hide only zeros. Therefore the sum of revealed values divided by the **full** panel size equals the complete win share on every tape. That ratio is also the worst-case lower endpoint before requesting any audits. Whenever the complete share exceeds ½, the baseline procedure already favors the challenger on every tape. Missing-pair adjudication cannot strictly increase resolution for a true winner. The primary condition requires exactly that increase. This proof applies for any portfolio, sample size or seed under this mechanism. It concerns a limitation of the experiment, not evidence that auditing can never help. A practitioner unaware of the selection mechanism could use the lower endpoint without knowing it is exact here.

Audits can still identify unfavorable directions by reducing the upper endpoint. For cheap versus fixed there are 56 losses. At most 24 are reviewed. Even if all 56 losses are hidden, the upper endpoint after a random sample of 24 zeros is at most (16.5 + 56 × sqrt(log(240)/48)) / 73 = 0.48524 approximately. Ridge versus fixed has just 16 losses, always within the 24-pair cap. Successful follow-up adjudication is a census there. These features help explain the very high simulated coverage.

## What was independently checked

The reviewer had access to the primary implementation and report. This was an independent calculation after disclosure, not blinded custody. Using the project Python environment after strict dataset checks, I used Python CSV parsing and separate calculations in memory, without importing either evaluation script. I verified the three input digests, the four normalized frozen files from Git at 88a2535acc14403982808f92b24fd7b57294d2d5 and the first result digest in the [receipt](../../results/phase3/m3-arb/first/receipt.json). The [protocol](M3_PROTOCOL.md) and [publisher metadata](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/blob/fd62968b8c7ef21206098c19ac4f8d3db867c044/README.md) define the population. Derived statistics from AutoBench, *Do LLM Routers Pay for Themselves?*, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

* Original wave keys form the complete 252 × 20 Cartesian product. For 199 questions every arm had an answer, finite score, nonnegative billed cost and at least eight judges. All 3,960 retained cells have exactly the declared number of non-null rank entries, including 7 with eight and 227 with nine.
* I recomputed normalized equality and five-word containment using an inverted index and counts of distinct shared shingles. I used the project loaders for 11,970 RouterBench and 12,339 xRouteBench prompt entries and read the 60, 32 and 24 local prompts from recorded manifests. The only external flag was q-corpus-1/q50_4/24 against RouterBench. No within-panel flag was found. All 198 retained IDs in CSV order matched the frozen membership.
* I ranked arms by arithmetic means using the leading domain character, reconstructed greedy using per-arm lists of actually selected scores, and refit the specified construction-only ridge model with the same scikit-learn implementation. All five policy score means and execution cost sums matched in each evaluation panel. Luna led construction (4.847802) and audit (4.804092). Sol led transfer (4.817606). The cheapest construction arm was Gpt-oss-120b.
* For each comparison, I recreated the seeded draws in NumPy. I used the analytical zero-loss simplification above for the missing stratum and directly intersected the 24-row uniform interval with its finite completion range. The six intervals jointly contained truth on 500/500 tapes. The following counts matched the [first run](../../results/phase3/m3-arb/first/result.json). Net USD assumes switching after paying for audit disagreement executions and the average follow-up fee. It is hypothetical even when the decision was to retain.

| Challenger versus reference | Audit W/T/L | Transfer W/T/L | Bounds alone | Missing-pair audit | Uniform 24 | Transfer USD saved net |
|---|---:|---:|---|---|---|---:|
| Fixed versus cheap | 56/1/16 | 52/0/22 | 500 favor | 500 favor | 76 favor | −0.394520 |
| Cheap versus fixed | 16/1/56 | 22/0/52 | 500 abstain | 500 retain | 69 retain | +0.117560 |
| Ridge versus fixed | 8/49/16 | 19/51/4 | 500 abstain | 500 retain | 500 abstain | −2.951105 |

Unspecified uniform outcomes are abstentions. Cheap loses 0.458141 mean score on transfer. Neither higher-scoring transfer alternative pays for the shadow calls and fees. Ridge reverses sign between panels. A valid interval for the audit panel does not predict the transfer panel.

## Residual limitations

Five source-run identifiers occur in all three splits. The lexical screen does not isolate related topics, translations, training exposure or correlated judges. In 1,996 retained cells a non-null judge key equals the candidate alias. This does not establish evaluator identity, weighting or self-preference. The published score differs from the simple mean of available rank entries by more than 1e-8 on 3,803 cells (median absolute difference across all cells 0.003127, maximum 0.323280). I verified the supplied score analysis, not a reconstruction of the publisher's grading procedure. There is no basis here for calling the scores ground truth.

Git, the digest receipt and exclusive creation guard against accidental reuse. They cannot establish that an operator with access to the CSV never inspected outcomes. Environment and input records are local. The two opposite comparisons reuse the same arm outcomes. Repeated observation masks are not new independent workloads. No rule was changed and no replacement test was performed after learning the results.
