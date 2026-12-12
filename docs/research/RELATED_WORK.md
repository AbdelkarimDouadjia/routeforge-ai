# What the routing literature changes for Phase 3

See the [Milestone 3 comparison](M3_POSITION.md) for RAP, MARC, double sampling, repository revisions and our limited contribution.

Reviewed 2026-12-12. This supplements the [Phase 2 survey](../RESEARCH_LANDSCAPE.md). The numbers below are author reports. We have neither rerun these studies nor pooled scores across different prices, model pools or tasks. The [comparison matrix](COMPETITIVE_ANALYSIS.md) separates code references from paper-only leads.

## What can a router know?

[LLMRouterBench](https://arxiv.org/abs/2601.07206) reports similar performance across many routers despite complementary model outcomes. Three distinct questions follow.

1. How much does hindsight help? [Chen's repeated-draw analysis](https://arxiv.org/abs/2607.03436) attributes 12–36% of the observed gap in the tested open-model pools to sampling noise. A single recorded response per arm cannot identify the repeatable advantage.
2. Which gains can a request-time signal predict? [Task-type routing](https://arxiv.org/abs/2608.23023) reports 262 correct answers on 294 questions for a fixed lookup table versus 245 for a single model. Require a deployable task classifier or metadata available before routing. Dataset identifiers can serve as diagnostics only when unavailable at deployment.
3. What survives model selection? [Selection-valid diagnostics](https://arxiv.org/abs/2608.08265) report that the strongest deployable prompt router captured only 7.5–14.4% of estimated oracle opportunity. Separately, [Dynamic LLM Routers are Often Misguided](https://arxiv.org/abs/2610.02762) finds no winner over a cost-matched random pair among six commercial routers in 14 settings. Select the pair and mixing rule on development data and report realized budget error. A frontier fit on the test set is descriptive.

[False Floors](https://arxiv.org/abs/2610.01535) motivates a fixed comparator selected before distribution shift. A router can beat that comparator by having a better prior, even without receiving feedback. Its own frozen twin therefore matters as much as the strongest external comparator.

## How much information does adaptation consume?

[Limited-feedback regret bounds](https://arxiv.org/abs/2609.05820) distinguish observing a vector from observing the chosen reward under a label budget. The latter incurs a dependence on pool size. [SaveRouter](https://arxiv.org/abs/2609.37402) reports using about 33–41% of available training feedback in its main setting across four benchmarks. Both make the acquisition mechanism central. Charge for all attempted measurements and track delivery, refusal and observation time separately.

[Drift-aware sparse routing](https://arxiv.org/abs/2609.00662) already considers rolling multi-model audits, changing rewards, resource prices and a hard meter. Its conditional control argument depends on prediction error bounds. Compare the information purchased by a shadow audit against that available from serving one arm. [AdaptRouter](https://arxiv.org/abs/2611.30162) uses expert descriptions, policy learning and cached API feedback across changing task and model pools. The authors report at most 0.4 points of old-task loss over four stages. Measure old tasks again after each change, including recurring regimes and model removal.

For multi-step work, [Relay-Router](https://arxiv.org/abs/2612.10269) considers a single optional handoff after initial strong-model execution, accounting for cache rewrites and additional steps. Per-turn replay cannot recover a different future trajectory. Keep one-shot utility and episode cost in separate tables.

## Where a safety argument would need to start

[Conservative contextual linear bandits](https://arxiv.org/abs/1611.06426) constrain cumulative performance against a baseline under explicit reward assumptions. [Beyond linear representations](https://proceedings.iclr.cc/paper_files/paper/2025/hash/dbca58f35bddc6e4003b2dd80e42f838-Abstract-Conference.html) extends the comparator question. Neither establishes that RouteForge's adaptive switch is safe. [Anytime-valid off-policy inference](https://arxiv.org/abs/2210.10768) gives confidence sequences for specified estimands under adaptive logging. Before applying one, identify the filtration, target policy, support, feedback mechanism and reward bounds. A provider failure followed by a deterministic retry changes the execution path. Its probability generally cannot be recovered from the original action propensity alone.

## Technical discussions checked against artifacts

The [LMSYS authors' explanation of RouteLLM](https://www.lmsys.org/blog/2024-07-01-routellm/) motivates threshold calibration for a weak/strong pair. [TensorZero's engineering article](https://www.tensorzero.com/blog/bandits-in-your-llm-gateway/) describes adaptive experimentation across variants. Neither comparison isolates the value of per-request adaptation by itself. The [upstream review](../contribution/PHASE3_STATUS.md) checks LLMRouter's drift proposal and vLLM maintainer feedback against source and patch behavior.

## Milestone 2 · Selection and second-phase verification

A relevant precedent is [double sampling under informative missingness](https://arxiv.org/abs/2204.02432). Select a subsample of initially missing records for additional ascertainment. Distinguish the randomized *invitation* from the probability of recording a valid label. A failed second contact can remain informative. With no identifying restriction, [partial identification](https://www.sciencedirect.com/science/article/pii/S0888613X04001124) protects against assigning an optimistically imputed outcome. The reusable idea here is to test how often such bounds settle an actual routing choice and at what measured expense. Random follow-up itself has precedent.

[Active statistical inference](https://proceedings.mlr.press/v235/zrnic24a.html) allocates labels using predictions. Log the probability determined before observation and retain support. A model trained on selectively returned outcomes is not automatically calibrated on nonrespondents. [Delayed bandit inference](https://proceedings.mlr.press/v202/shi23g.html) motivates treating arrival as a distinct process. Replacing pending failures with missing-at-random feedback requires assumptions about timing. The [anytime inference paper](https://arxiv.org/abs/2210.10768) addresses a different stopping problem from a single closed batch. Repeated fixed-horizon checks require an explicit error budget.

### Implementation refresh

* The official MIT [SaveRouter collector](https://github.com/LAMDA-Model-Reuse/SaveRouter/blob/250b7ef35a741c598aaf1bb264930d1e0bfd1a61/saverouter/supervision.py#L16) reveals a fixed number of distinct models per query and checks for finite returned feedback. Its [metrics](https://github.com/LAMDA-Model-Reuse/SaveRouter/blob/250b7ef35a741c598aaf1bb264930d1e0bfd1a61/saverouter/metrics.py#L52) amortize supervision. This supersedes the older paper-only classification. It is an appropriate comparator when multi-model measurements are purchased. Match total execution and verification spend. For selective nonresponse, specify how refused calls enter the denominator before reusing those metrics.
* [OrcaRouter-Lite selection](https://github.com/Continuum-AI-Corp/OrcaRouter-Lite/blob/7fd7b05a52cc2bdc4e5f90e52e59e962b1c6498e/app/auto_routing.py#L251) contains capability checks and catalog scoring. It does not by itself establish parity with the [hybrid online paper](https://arxiv.org/abs/2605.30736). [RouteLLM](https://github.com/lm-sys/RouteLLM) remains a two-model threshold comparator. [TensorZero](https://github.com/tensorzero/tensorzero) is relevant for feedback plumbing. [RouterBench](https://github.com/withmartian/routerbench) remains development-only.
* [WISERouter](https://arxiv.org/abs/2607.23765) targets workload constraints, [BaRP](https://arxiv.org/abs/2510.07429) preference-conditioned bandit routing, [PILOT](https://arxiv.org/abs/2508.21141) budgeted allocation and [MixLLM](https://aclanthology.org/2025.naacl-long.545/) dynamic model pools. No implementation parity or independent replication is claimed. [Limited feedback](https://arxiv.org/abs/2609.05820) and [drift-aware sparse routing](https://arxiv.org/abs/2609.00662) rule out broad priority claims for budgeted feedback or shadow monitoring.
* See [candidate review](M2_CORPORA.md) for LLMRouterBench, RouterArena and TwinRouterBench and the [patch review](../contribution/PHASE3_STATUS.md) for LLMRouter and vLLM. Existing work covers important components. This search does not establish a new theorem or a universal solution for unknown outcome-dependent nonresponse.
