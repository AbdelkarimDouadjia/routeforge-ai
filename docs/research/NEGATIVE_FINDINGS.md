# M2 evidence and failure cases

## Milestone 3 additions

* [The external usefulness screen was structurally impossible](M3_REVIEW.md). Follow-up can reject harm even when no extra true winner can be recovered. The [post hoc sensitivity](M3_EXTERNAL.md) cannot replace this failure.
* [Shared judgment error](M3_STATS.md) defeated the recheck in 399/400 trials. A complete log can still be wrong.
* [Choice reversal](../LOCAL_BENCHMARK.md) changed which model led. Numeric controls showed no oracle gain over the larger model.
* [Paired economics](../RELEASE.md) supplied neither general superiority nor an equivalence margin. No tested external switch met both economic conditions.

## Registered synthetic study

The [protocol](PROTECTED_EVALUATION_PROTOCOL.md), generator, monitor and code lock were committed at 1579923 before drawing the registered synthetic batch. This is a new seed and larger sample from specified mechanisms, not an external benchmark. The working tree contained concurrent unrelated engineering changes and output files. The locked inputs were clean and verified. Only the research scripts consume recommendations.

[Registered results](../../results/phase3/registered-01/result.json) use a single decision after 2,000 pairs and 500 follow-up requests. Each request costs a hypothetical $0.0002, including failures. Each condition used 500 independent repetitions. We paid the simulated $0.10 even when no follow-up answered. The comparison targets quality and does not monetize its benefit.

| Condition | Favor challenger | Retain baseline | Abstain | Mean observed contrast | True effect |
|---|---:|---:|---:|---:|---:|
| Harm, favorable reporting | 0 | 487 | 13 | +.3431 | −.15 |
| Gain, random reporting | 407 | 0 | 93 | +.1507 | +.15 |
| Equal, policy-dependent rates | 0 | 0 | 500 | −.0003 | 0 |
| Harm, follow-up failures missing too | 0 | 0 | 500 | +.3426 | −.15 |

The registered screens passed. The simultaneous one-sided Monte Carlo upper limit per no-gain condition was .00873, below .05. The lower limit on favoring the beneficial challenger was .7717, above .5. The intervals for the quality contrast contained the target in 500/500 trials of each condition. This empirical coverage reflects conservative widths. It does not show exact calibration. Equal-value abstentions do not establish equivalence. There is no sequential detection time because only one look is allowed.

The means in the first and fourth rows look nearly identical. In the first, the random follow-up recovers the missing failures. In the fourth, it receives zero answers since every originally missing label is a failure and the same failures refuse again. The oracle inverse-observation-weighted diagnostic was −.1492 and −.1498 respectively because the simulator supplied the true initial selection law. A real user log would rarely contain that information.

## Why these results are limited

[Development stress](../../results/phase3/selective-dev-02/result.json) used 200 trials of 500 pairs and seven follow-up caps. At 25% of pairs the new method favored the randomly observed beneficial policy just 2/200 times, versus 144/200 with complete initial observations. For selectively observed harm it retained the baseline 6/200 times and abstained 194 times. A small or ineffective audit can be nearly useless. The larger registered design changes both sample size and multiplicity, so this is not a controlled estimate of sample-size effects.

With unrecognized label inversion it favored the harmful challenger **141/200** times. Declaring the channel unreliable blocks inference. This flag is a human or upstream assumption, not a learned detector. The synthetic reversal and combined shift also abstain by an explicit flag. This tests the refusal path, not drift detection. The zero-support regime excludes some initial contexts, but a separate follow-up channel may still access them. It does not justify extrapolation to inaccessible users. Read [assumptions and counterexamples](SELECTIVE_FEEDBACK.md).

Two development attempts were rejected. A NumPy count failed JSON serialization and a changed source hash prevented combining an in-flight replay with new code. Their incomplete outputs remain outside the research tree in the ignored environment. The second runs used fresh directories. Neither interruption involved the registered run.

## Reproduction

From the repository root follow [setup](../LOCAL_SETUP.md), including both strict downloads. Use `python scripts/verify_m2.py` to verify recorded source fingerprints, historical equality, the registered screens and pilot cost identities. The result manifests include dependencies, environment, commands, configuration, file hashes and run revisions. The successful development runs used 1579923 with unrelated concurrent changes. The independent action-control follow-up used 003a1cf. Use `python scripts/m2_selective.py dev results/phase3/new-development` to repeat exploratory scenarios. Keep the registered directory closed. For an explicit computational reproduction use a separate checkout at 1579923, check materialized line endings against the lock and run the locked command there. Such a repetition does not create independent evidence.
