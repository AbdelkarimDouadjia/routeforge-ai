# RouteForge AI — Phase 3 handover and research report

## Milestone 3 release candidate

Start with the [release report](RELEASE.md), [independent review](research/M3_REVIEW.md) and [operating limits](SETTLEMENT.md). Locked external scoring at 88a2535 failed a structurally impossible positive screen. The follow-up run at 9eb8ea1 is exploratory only. See [current instructions](HANDOFF.md). Earlier sections are historical.

## Milestone 2 update · December 12, 2026

The prior [200/200 reversal](research/SELECTIVE_FEEDBACK.md) reproduced exactly. Random assignment left the selected outcomes biased. A one-look follow-up audit passed [four registered simulation screens](research/NEGATIVE_FINDINGS.md), but hidden label inversion defeated it and unanswered audits could leave the sign unknown. No production authorization follows.

[Matched acquisition](research/ADAPTATION_VALUE.md) separated the impact of running different models from buying different labels. Neither pilot beat the strongest static control on its own matrix. The [new local pilot](LOCAL_BENCHMARK.md) showed heavy option bias. [Settlement](SETTLEMENT.md) supersedes prior budget guidance. Read [next steps](HANDOFF.md) before following any earlier plans. The original 24 static matches remain a subset of historical experiments.

December 12, 2026 · Local branch v0.3-local-research · Development evidence

## Recovery

Initial checkout was clean on main at b6e34ff. Authenticated fetch found two heads, no advertised tags, no open PR and one worktree. [GitHub run 48110038199](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/48110038199) succeeded on 9ad4bbb. Run 48033464972 on main had failed. Main remains unchanged.

* 179c166 introduced the pre-decision featurizer, hierarchical SGA, ForgeGuard, E01–E16, FastAPI, Studio and upstream drafts. b6e34ff added presentation assets. Winner labels were sensitive to ties. Discounting weakened post-stream retention and repeated fixed-horizon checks produced false alarms.
* b41ef7f preserved v0.1 and added clean-run data acquisition. 0b9881e introduced immutable decisions, paired arbitration, Meta, SQLite, real inference and the second benchmark. 9ad4bbb corrected audit reporting. The original source passed 30 tests locally. Rechecking the 23 historical audit conditions passed, including normalized-text overlaps. Neither establishes independence from prior tuning, semantic family separation or deployment safety.
* See [setup and missing artifacts](LOCAL_SETUP.md), [control replication](PHASE3_EXPERIMENT.md), [event and crash contract](PHASE3_SAFETY.md), [live pilot](LOCAL_BENCHMARK.md) and [repository audit](contribution/PHASE3_STATUS.md). The [related work](research/RELATED_WORK.md), [comparison matrix](research/COMPETITIVE_ANALYSIS.md) and [research decision](research/RESEARCH_DECISION.md) motivate testing whether labels earn their cost.

## P3-02 · When does feedback pay?

Use the original interleaved stream at seed 42, weights 0.8 quality and 0.2 normalized cost. Compare each adaptive trajectory against that same policy with no observations. The latter still explores. Its probe schedule can differ because feedback itself changes state. This estimates the total effect of enabling feedback. Frozen SGA and price-aware routing are separate controls without online exploration. SGA uses epsilon 0.05. Research arbitration can switch strategies, unlike the serving configuration.

| Mean utility | xRouteBench, 4,418 | RouterBench, 3,970 |
|---|---:|---:|
| Best observed static control | 0.346037 price-aware | 0.501569 frozen SGA |
| SGA without feedback | 0.323093 | 0.494947 |
| SGA immediate, free | 0.337079 | 0.538328 |
| SGA immediate, $0.0002 per label | 0.269618 | 0.529767 |
| SGA 25% sampled, 50-step delay, same fee | 0.312821 | 0.514384 |
| Meta without feedback | 0.340995 | 0.496265 |
| Meta immediate, free | 0.342782 | 0.533733 |
| Meta immediate, same fee | 0.275321 | 0.525172 |
| Meta 25% sampled, 50-step delay, same fee | 0.322428 | 0.505990 |

Full feedback helped both policies relative to their own exploring controls before fees. On xRouteBench even free feedback lost to repricing. On RouterBench SGA improved from 0.7284 to 0.7372 quality and registry cost fell from $8.14 to $4.77 relative to no feedback. Charging 3,970 labels at $0.0002 adds $0.794. At $0.001 per label its utility falls to 0.495524, below frozen SGA. Costs are reconstructed from registry prices and tokens. They omit unmeasured infrastructure costs. The sparse condition bought 1,140 and 1,020 labels, of which 1,124 and 1,010 arrived during replay. It confounds feedback rate and delay. No optimal sampling rate follows.

[Initial audit](../results/v0.3/adaptation.json) and [clean replication](../results/v0.3/replication.json) use the same examples. The latter started on bd79510 and includes label fees, raw effective sample size and unclipped estimates. Run `python scripts/phase3_adaptation.py results/v0.3/new-run.json` after setup checks. Keep each run separate. This comparison checks computational repeatability only. The fee scenarios and error interpretation are exploratory, without prespecified promotion thresholds or valid cross-workload intervals.

## Replay audit

P2_10 computed reward predictions using the final fitted logger after processing its evaluation rows. It also compared registry-based logged rewards with target costs from the cached dataset. P3-02 captures predictions before feedback and evaluates PriceAwareFixed under the same registry convention for logger and target. On SGA logs the self-normalized doubly robust estimate with weights capped at 20 was 0.389697 versus 0.346037 on xRouteBench and 0.459878 versus 0.455635 on RouterBench. Raw effective sample sizes were about 190 and 215. Moving the cap from 5 to 50 changed RouterBench from 0.509903 to 0.422936. The apparently small error at 20 is unstable. Meta could not support the target on 51 and 4 rows respectively. Its original reward predictions also depended on strategy assignment. No replay estimate authorizes switching.

## Decision and remaining work

The contribution so far is a reproducible comparison of updates, exploration and already-trained controls, plus a failure-aware execution and evaluation implementation. Originality remains open. A finite disagreement pilot failed to exceed the best frozen mean. The local pilot also found no incremental accuracy. Keep strong static policies as controls and treat incremental adaptation gains as workload-specific.

The next independent study needs an unseen licensed corpus with protected family boundaries, repeated generations, independent workload units and a sealed analysis plan. Separate delay from sparsity, compare equal-cost random and targeted labels and test benign shifts alongside contamination. Measure calibration, retention, actual failed-attempt charges, resource costs and subgroup outcomes. The current service has no replicated writer, provider settlement log, authenticated production identity system or proven safe-switching theorem. Legacy checkpoint rollback targets SGA alone. No release, external issue, merge or upstream acceptance is claimed.
