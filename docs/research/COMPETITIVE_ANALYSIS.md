# Routing comparison matrix

Snapshot 2026-12-12. [Related work](RELATED_WORK.md) gives reported outcomes and statistical caveats. Licenses here refer to repository code only, based on GitHub metadata and root license files. Check each release, dataset, model and provider separately. Paper-only rows indicate that implementation identity, redistribution terms and numerical reproduction remain unverified. RouteForge analogues must be labeled as such.

| Project and code | Evidence and scope | Reuse decision |
|---|---|---|
| [LLMRouter](https://github.com/ulab-uiuc/LLMRouter), MIT | xRouteBench, winner classifiers and regression. Proposed [drift replay](https://github.com/ulab-uiuc/LLMRouter/pull/209) reveals every outcome per window. | Match its tracker and report tie sensitivity. Full observation is an upper-information control. |
| [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench), [license](https://github.com/ynulihao/LLMRouterBench/blob/main/LICENSE) starts with MIT | Multi-domain comparison including coding and reasoning. Simple competitors remain strong. | Possible external replication after duplicate and rights checks. |
| [RouterBench](https://github.com/withmartian/routerbench), MIT | [Recorded outcomes](https://arxiv.org/abs/2403.12031) across models support replay. | Already exposed here. No fresh holdout claim. |
| [RouterArena](https://github.com/RouteWorks/RouterArena), Apache-2.0 | [Difficulty-stratified evaluation](https://arxiv.org/abs/2510.00202) with cost and robustness metrics. | Reuse perturbation ideas. Avoid ranking against shifting leaderboard values. |
| [RouteLLM](https://github.com/lm-sys/RouteLLM), Apache-2.0 | [Preference-trained pair](https://arxiv.org/abs/2406.18665) with threshold control. | Compare at a calibrated call rate against the same random pair. |
| [ORBIT](https://github.com/LAMDA-Model-Reuse/ORBIT), MIT | Shared text and vision-language cost frontiers including VL-RouterBench. | Cross-check metric definitions before exporting scores. |
| [vLLM Semantic Router](https://github.com/vllm-project/semantic-router/pull/7148), Apache-2.0 | Merged offline CONCUR evaluation, task-grouped validation, static mixtures and budget policies. | Reuse full-matrix references. Selected-only logs need different estimators. |
| [TensorZero](https://github.com/tensorzero/tensorzero), Apache-2.0 | Gateway feedback and adaptive experiments. GitHub API reported archived at inspection. | Study variant attribution. Check maintenance before integration. |
| [LiteLLM](https://docs.litellm.ai/release_notes/v1.114.0rc1/v1-114-0-rc-1), [MIT with enterprise exceptions](https://github.com/BerriAI/litellm/blob/main/LICENSE) | Release candidate covers provider reconciliation and first-token timeout fallback. | Test separate attempt and settlement records. No performance inference from release notes. |
| [NVIDIA blueprint](https://github.com/NVIDIA-AI-Blueprints/llm-router/blob/experimental/README.md) and [Switchyard](https://github.com/NVIDIA-NeMo/Switchyard), Apache-2.0 | Blueprint deprecated in favor of extensible routing library. | Consider Switchyard for an adapter only if provider interoperability is needed. |
| [OrcaRouter](https://arxiv.org/abs/2605.30736), [Lite](https://www.orcarouter.ai/solutions/orcarouter-lite/) MIT per publisher | Full-matrix ridge warm start, optional selected-arm LinUCB. Adaptive report gives 75.54% RouterArena accuracy at submission. | Verify Lite parity independently before calling it the reported router. |
| [TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench), Apache-2.0 | [970 static prefixes and live evaluation](https://arxiv.org/abs/2605.18859). | Test downstream success separately from prefix classification. |

| Paper-only comparison | Experiment or assumptions | Constraint on Phase 3 |
|---|---|---|
| [WISERouter](https://arxiv.org/abs/2607.23765) | Workload budget, offline and exploratory variants on RouterBench and SWE-Bench. | Report realized budget violations as well as mean utility. |
| [BaRP](https://arxiv.org/abs/2510.07429) | Preference-conditioned policy trained with simulated chosen-arm feedback. | Sweep preference without test-time model selection. |
| [PILOT](https://arxiv.org/abs/2508.21141) | Preference initialization, online LinUCB and knapsack allocation. | Equalize prior data and distinguish allocation from feedback. |
| [MixLLM](https://aclanthology.org/2025.naacl-long.545/) | Tagged prompts, quality and cost predictors, dynamic pool. | Separate predictor improvement from online updates. |
| [SaveRouter](https://arxiv.org/abs/2609.37402) | Sparse supervision across four benchmarks. | Include warm-start expenditure and ongoing label costs separately. |
| [TRACE-Router](https://arxiv.org/abs/2607.22465) | Task-consistent routing on tau2-Bench and Terminal-Bench. | Require episode-level measurements for agent claims. |
| [DRS](https://arxiv.org/abs/2609.00662), [AdaptRouter](https://arxiv.org/abs/2611.30162), [Relay-Router](https://arxiv.org/abs/2612.10269) | Shadow audits, changing experts and cache-sensitive handoffs respectively. | These are prior art for monitoring, continual routing and execution economics. See [design implications](RELATED_WORK.md). |
