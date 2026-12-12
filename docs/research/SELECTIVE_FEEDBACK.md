# Why a harmful challenger looked better

## Reproduction on the inherited tree

At b068390af5b8e6bd940f5fb23b5a493bfdbb38e5, calling `scripts.stress_monitor.run()` without arguments and comparing the resulting dictionary with the historical JSON reproduced all six scenarios exactly. See [rerun and source hashes](../../results/phase3/reproduction/original.json). The original CLI opens an exclusive historical path. Importing the function preserves it. Run the entire sequence because all scenarios share NumPy's seed 413 generator.

Each of 200 runs uses 500 independent pairs. Two request success probabilities q are drawn independently from Uniform(.25,.75). The simulator generates Bernoulli potential outcomes for baseline q and challenger q−.15. A fair coin, independent of potential outcomes, assigns the challenger to one request and the baseline to the other. The second assignment is determined by the first. Neither policy adapts here. No actual models, prompt features, provider outages or money are involved. The paired observation is challenger minus baseline, from −1 to 1. The monitor receives only completed differences. It sees neither the unobserved values nor the oracle response probabilities.

Baseline expectation is .5. Challenger expectation is .35. The true difference is **−.15**. A pair always completes after a challenger success and completes with probability .1 after its failure. Thus P(complete)=.35+.65×.1=.415. Conditional success is .35/.415=.84337. The independently assigned baseline retains mean .5. The observed contrast is **+.34337**. This reverses the sign without adaptive stopping, drift, zero support or any learning interference.

The old predictable empirical-Bernstein monitor uses delta .05 and bound 1.1. A favorable crossing is the first positive lower bound in completion order. Selective harm produced 200 positive crossings and 200 positive terminal bounds. The median first crossing was pair 147. With the same distribution of effects and complete feedback there were zero positive and 183 negative crossings. This is a monitor failure for the intended estimand, not 200 production deployments. In a separate equal-value simulation, delaying failures by 200 pairs led to 200 positive crossings and 125 positive bounds after all arrivals. Early weighting can persist after the backlog clears.

## Identification

Given only the completed-pair law and the number missing, setting all unseen challenger scores to zero or one and keeping baseline mean .5 yields identical observable data with complete contrasts −.15 and +.435. With both members hidden and no restriction on the missing baselines, worst-case bounds widen further. Known positive assignment probabilities do not resolve this. The synthetic oracle knows the success and failure response rates, so inverse observation weighting can recover the mean in expectation. Those conditional rates generally cannot be estimated from reported outcomes alone.

| Quantity | Unit, information and limits |
|---|---|
| Population policy value | Expected utility over a declared workload. Needs representative outcomes or justified recovery of missing values. |
| Respondent value | Mean given observed response. Identifiable on respondents. Can move opposite to the workload mean. |
| Disagreement value | Difference among requests with different proposed actions. Multiply by prevalence only if all other strategies and downstream paths are identical on agreements. |
| Assigned model value | Quality on the contexts actually assigned. Fallback, eligibility and nonresponse change the sample. |
| Strategy value | Intent-to-treat utility including all attempts, failures, deadlines and charges. Requires complete execution and settlement definitions. |
| Continued adaptation | Difference between two full trajectories starting from the same warm state. Updating only selected labels changes future actions and acquisition. |
| Net value | Utility difference after incremental charges and operational costs, with a stated conversion or a separate quality constraint. |

## Fixed-horizon alternative

[Implementation](../../src/routeforge/evaluation/selective.py) and [registration](PROTECTED_EVALUATION_PROTOCOL.md). Assume n independent pairs with bounded scores in [0,1], frozen strategies and fair within-pair assignment. The target is the average expected difference over this epoch. Pair distributions may differ. The realized difference D is bounded by L and U, filling missing challenger scores with 0 or 1 and baseline scores with 1 or 0 respectively. Preserve each observed half. Let M pairs be incomplete. Their latent residuals R=D−L lie between zero and w=max(U−L), at most 2.

After the deadline, sample k of those M uniformly without replacement, using a fresh independent RNG. Request adjudication of the original responses. A repeat generation is a different outcome. Count requests even when adjudication fails. For each sampled residual use its new feasible interval, retaining the original bounds whenever no answer is returned.

* For family size J let d=.05/J. By [sampling without replacement concentration](https://arxiv.org/abs/1309.4029), the full residual mean on incomplete rows differs from the latent sample mean by at most w√(log(4/d)/(2k)) with probability at least 1−d/2. Substitute the respective sample endpoints. Multiply by M, add the sum of L, and intersect with the deterministic remaining bounds. With a census the sampling radius is zero. With no sample use deterministic bounds.
* Divide by n. Add and subtract √(2 log(4/d)/n) for independent differences of range length 2. Intersect with [−1,1]. The union bound covers both uncertainties and the declared family. This argument does not require the two errors to be independent. No responder-only effective sample size is substituted for k. Missing audit responses widen the endpoints. Small samples naturally lose power.
* Favor only above the explicit prospective hurdle, retain only below it, otherwise abstain. A caller must explicitly attest independence, trust and stability. A known violation blocks inference. The cost field is accounting. For prospective decisions include incremental future costs in the hurdle using a stated conversion and horizon. Already incurred evaluation costs enter retrospective net utility once. The registered comparison tests quality only.

A random sample of initial nonrespondents is an instance of [double sampling](https://arxiv.org/abs/2204.02432). [Active inference](https://proceedings.mlr.press/v235/zrnic24a.html) motivates efficient acquisition when labels can be obtained. When inclusion and response probabilities conditional on measured history are known, positive and correctly specified, weighted or augmented estimates can use prequential predictions. Unknown outcome-dependent refusal, support gaps and corrupted labels break the usual interpretation. [Anytime-valid contextual bandit inference](https://arxiv.org/abs/2210.10768) requires a suitable filtration and supported target. This audit permits one look only. Repeated looks require an additional error allocation or a separate proof.

## Independent falsification

Two reviewers identified a shared-cluster counterexample. If the entire template family has contrast +1 with probability .4 and −1 otherwise, its future mean is −.2. Treating 500 copies as independent favors it on 40% of such families even after complete auditing. Count independent clusters and redefine the weighting before applying bounds. A second counterexample gives perfect labels at $1,000 per request. A favorable quality decision says nothing about recovering $500,000. Hidden label inversion can defeat even complete coverage. Monitoring never changes serving strategy.

The historical SNDR estimator remains descriptive. It checks full target support and observation masks, reports raw and clipped effective sample sizes and weight sensitivity, and lacks a policy-valid confidence interval. There is no authorization to promote from it. The paired bounds here are a separate design, not confidence intervals for SNDR.
