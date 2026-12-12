# RouteForge AI v0.3.0 · local research-engineering release

**This is a local research-engineering release, not a production-ready public inference service.** It is supported only as a trusted, single-writer service on loopback. Its demo API keys are public and provide no production authentication. Automatic policy switching is disabled and no paid provider is configured.

## What RouteForge is

A reproducible study of when an LLM router should change its policy under selective and costly feedback, with a FastAPI and SQLite service that runs real local Ollama models, falls back on failure, credits feedback to the model that actually answered and settles usage durably. See the [README](../README.md) and [technical report](RELEASE.md).

## Findings

* **Selective feedback can reverse a comparison.** A challenger with 35% true accuracy appeared to score 84.34% when every success but only 10% of failures were reported. A randomized comparison favored it in 200 of 200 trials. Without further assumptions the reported data are consistent with any rate from 35% to 93.5%, so the sign against a 50% baseline is not identified. [Identification](research/SELECTIVE_FEEDBACK.md)
* **Randomized follow-up audits help only with trustworthy grades.** They recovered correct decisions in synthetic tests. With a verifier sharing the original grading error the monitor favored harm 399 of 400 times. With undetected label inversion it favored a harmful challenger 141 of 200 times. [Corruption study](research/M3_STATS.md)
* **Paid adaptation did not beat a strong frozen policy** across 1,020 cached development replay comparisons. This is a failed superiority test, not proof of equivalence. [Adaptation economics](research/ADAPTATION_VALUE.md)
* **Audit conclusions did not transfer automatically.** On the locked external AutoBench replay (198 retained questions, 20 models), the greedy online policy scored 4.7771 versus 4.6615 for the construction-best fixed model at 13.18 times its serving cost. The retained panel is easier and cheaper than the full benchmark. Scores are LLM-committee grades, and this was not a blinded confirmation. [External study](research/M3_EXTERNAL.md)

## Negative results kept

The original monitor favored harm in 200/200 trials. The registered external usefulness screen was impossible to pass under its loss-only masking, as proven in the [independent review](research/M3_REVIEW.md). Paid acquisition never beat the frozen control. The small local Qwen benchmark was dominated by answer-position bias. See [negative findings](research/NEGATIVE_FINDINGS.md).

## Changes in 0.3.0

* Package, API and documentation report version 0.3.0.
* `routeforge serve` and the Docker app serve frozen routing by default. `--research` opts into learner updates. Automatic switching stays off in both.
* `routeforge serve` refuses non-loopback hosts unless `--allow-non-loopback` is given, which is unsupported.
* Dataset downloads fetch immutable upstream commits whose files match the existing SHA-256 manifests. No dataset bytes, manifests or results changed.
* `httpx2` added to the test dependencies, removing Starlette's test-client deprecation warning. CI actions moved to Node 24 versions.
* `verify_m2.py` reads frozen inputs at the recorded Milestone 2 revision when later releases edit them. Digests must still match exactly.
* Settlement docs state that caller-attested route-only usage is supported only under the trusted local threat model.
* Since v0.1: Phase 2 online routing and RouterBench replay, Phase 3 execution-bound feedback, transactional learner recovery, per-attempt settlement, selective-feedback audits, the locked AutoBench replay, licensing notices and release documentation. See the [experiment registry](EXPERIMENT_REGISTRY.md).

## Verification

See the [release checklist](RELEASE_CHECKLIST.md) for local results, remote CI runs and the exact commits they covered.

## Limitations

No production traffic, user study, invoice authentication, multi-writer storage or authenticated tenant identity. xRouteBench and RouterBench declare no license, so only manifests and aggregates are included. Docker was not built during release verification. See [licensing](LICENSING.md).
