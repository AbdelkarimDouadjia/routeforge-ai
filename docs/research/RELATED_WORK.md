# What the routing literature changes for Phase 3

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
