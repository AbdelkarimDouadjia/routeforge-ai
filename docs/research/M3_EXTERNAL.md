# A useful refusal, a failed usefulness screen

[Locked design](M3_PROTOCOL.md) · [Receipt](../../results/phase3/m3-arb/first/receipt.json) · [All measured outcomes](../../results/phase3/m3-arb/first/result.json)

**The primary screen was impossible to pass.** Because every hidden value was zero, the sum of reported wins plus half ties divided by all 73 questions equaled the full share. That value is exactly the no-assumption lower bound. Every true winner therefore cleared .5 on every tape before follow-up. This design error invalidates a general negative conclusion about usefulness. See the [independent derivation and grading caveats](M3_REVIEW.md). The one clear quality winner was already supported by worst-case bounds without buying follow-up. Trusted follow-up helped reject inferior challengers. These are different benefits. No rule was changed after scoring.

## Evidence boundary

This analysis uses the [October AutoBench release](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/tree/fd62968b8c7ef21206098c19ac4f8d3db867c044), AutoBench, *Do LLM Routers Pay for Themselves?*, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformations below are ours. The repo contains derived measurements and eligible IDs only. The publisher describes the [judging methodology](https://arxiv.org/abs/2510.22593). We use the recorded committee mean and billed USD. We cannot independently validate each grade, original invoice, model training exposure or alias.

The first scoring run used commit 88a2535. No Wave 3 passes, fill cells, vendor decisions or answer texts entered. Of 5,040 original cells, 107 lacked a score. Requiring at least eight judges and all 20 model scores and costs retained 199 questions. A conservative overlap flag against RouterBench removed one more. The screen covered 11,970 RouterBench and 12,339 xRouteBench prompt occurrences plus 116 local variants. Counts include related examples. A word-shingle flag does not establish copying. Short or translated matches can escape. Exclusion of incomplete prompts can select easier examples. Scores apply to these panels alone.

## What was routable?

The first 51 construction examples by specified domain groups determined the fixed leader (Luna), cheapest average model (GPT-OSS-120B) and TF-IDF ridge predictor. The greedy policy updates only the selected mean in file order. No reordering for performance. Costs below are sums over each panel, before feedback. Scores are in native judge points, not probabilities.

| Policy | Audit mean (73) | USD | Transfer mean (74) | USD |
|---|---:|---:|---:|---:|
| Fixed leader | 4.8041 | .2551 | 4.6615 | .1469 |
| Cheapest | 4.3320 | .0142 | 4.2033 | .0103 |
| Frozen ridge | 4.7469 | 2.2226 | 4.7109 | .9962 |
| Greedy updates | 4.7589 | 2.3881 | 4.7771 | 1.9356 |
| Hindsight per question | 4.9249 | 1.2514 | 4.9082 | .8494 |

The best single in hindsight changed from Luna to Sol. Oracle headroom above that single was .1208 and .0906 points, respectively. Two audit prompts and zero transfer prompts tied at the top. Mean pairwise score correlations were .450 and .272. On transfer, ridge and greedy both beat construction-fixed Luna on mean score and lost to the hindsight single. Greedy incurred a further modeled $.0148 for labels. This comparison confounds model choice and updating. No causal online-learning gain follows. No arm was selected by looking at transfer results.

## What did the audit recover?

A paired win counts one, a tie half. The audit masks are simulated, not observed user behavior. Each row below summarizes 500 masks of the **same 73 questions**. Favorable signs refer to the first policy. The reversed comparison tests direction-dependent missingness, not a second independent policy pair.

| Comparison | Full win share | Naive favors | Bounds alone | Missing-pair audit | Uniform 24 | Transfer share |
|---|---:|---:|---|---|---|---:|
| Fixed vs cheap | .7740 | 500 | 500 favor | 500 favor | 76 favor, 424 abstain | .7027 |
| Cheap vs fixed | .2260 | 500 | 500 abstain | 500 retain | 69 retain, 431 abstain | .2973 |
| Ridge vs fixed | .4452 | 499 | 500 abstain | 500 retain | 500 abstain | .6014 |

The fixed winner had enough known wins for the sign even if every missing label was a loss. With adverse reporting for the cheap challenger, the naive comparison wrongly favored it on every tape. The extra 24 labels costing $.0048 per tape rejected that challenger every time. For ridge the mean 14.376 requests recovered the missing losses. A refused audit left the original bounds unchanged despite fees. When fewer than 24 labels were missing the design often achieved a census. The uniform arm discards the original reports and uses a standalone random sample. It is not a matched conditional-information comparison.

The six simultaneous sampling intervals covered their fixed targets on 500/500 tapes. With independent simulated tapes a one-sided 95% exact lower bound on conditional joint coverage is .9940. This tells us about random masking on these rows only. Fixed-horizon Hoeffding bounds use sampling without replacement from a finite unseen stratum. They do not require iid domains. The naive point comparison has no confidence interval. There was no sequential stopping or measured detection delay.

## Transfer and economics

Ridge's paired majority changed sign across domains. Correct recovery on an audit panel cannot certify a new workload. Under the registered no-quality-loss and positive-dollar-savings rule, none of the three hypothetical switches qualified. Switching from fixed to cheap could save $.11756 after extra audit execution and follow-up but lost .4581 mean points. Moving to fixed from cheap raised quality and cost an extra $.39452. Switching fixed to ridge gained .0495 points on transfer at an extra $2.95111 including the shadow calls. These are modeled scenario totals, with baseline traffic already funded. Actual API spend was zero. No claim follows about monetized utility without a buyer's valuation.

The independent real deployment gate remains closed. This is a procedurally frozen external replay on a public panel with a known published headline. It cannot certify future quality, tariff portability, vendor safety or external statistical independence.

## Release audit of exclusions and paired spread

Added at release review from [a descriptive script](../../scripts/audit_release.py) committed at 6cb4f68. It fits no policy and only re-reads the disclosed matrix and archived results. The publisher's later `fill_7_4` supplement holds 388 cells, all for models outside the 20-model panel. None entered this study.

| Prompts | n | Mean characters | Rated difficult or very difficult | Mean judge score | Mean USD per cell |
|---|---:|---:|---:|---:|---:|
| Retained | 198 | 902 | 60 (30%) | 4.631 | .00778 |
| Excluded | 54 | 1,512 | 36 (67%) | 4.212 | .02292 |

The completeness and overlap rules **selected an easier, shorter and cheaper panel**. Excluded rows are typically missing scores, so their mean covers fewer cells (973 of 1,080). Every score and cost in this report applies to the retained population. It does not describe the full benchmark or the publisher's headline.

Fixed leader versus cheapest, per prompt: audit 56 wins, 1 tie, 16 losses, mean difference .4721 points, paired SD .6865 (standard error about .080). Transfer 52/0/22, mean .4581, paired SD .9336 (standard error about .109). The greedy policy's transfer serving cost was 13.18 times the construction-fixed policy's ($1.9356 vs $.1469). The audit also re-derives all 1,020 development replay cells and the 84.34% selection arithmetic. These are descriptive panel summaries, not population intervals.

## Exploratory sensitivity after the independent objection

After viewing results we committed [a separate script](../../scripts/m3_sensitivity.py) at 9eb8ea1. Wins report with probability p, losses with 1−p, ties with .5, independently. Same audit panel, trusted follow-up cap of 24, 500 new masks per cell, seed 93172. The design includes random reporting and opposite selection directions. We retained the original width for each interval. No simultaneous claim across these nine exploratory cells. [Results](../../results/phase3/m3-arb/sensitivity/result.json) count correct resolutions before and after follow-up.

| Challenger vs incumbent | p=.25 | p=.50 | p=.75 |
|---|---:|---:|---:|
| Fixed vs cheap | 0 → 480 | 5 → 497 | 477 → 500 |
| Cheap vs fixed | 475 → 500 | 3 → 499 | 0 → 469 |
| Ridge vs fixed | 0 → 155 | 0 → 50 | 0 → 15 |

All remaining decisions were abstentions. No wrong direction appeared in this small, bounded study. With random reporting the weak ridge contrast remained unresolved on 450/500 masks. The result illustrates that additional judgments can help **under the simulated recovery assumptions**. It cannot replace the failed primary or supply new independent workload evidence.
