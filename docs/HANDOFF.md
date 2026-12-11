# Next session

Start on v0.3-local-research. [Project history, P3-02 and conclusions](PROJECT_HANDOVER.md) · [Setup](LOCAL_SETUP.md) · [Engineering and statistical audit](PHASE3_SAFETY.md).

## Verified locally on Windows, December 12, 2026

* Remote base 9ad4bbb. The original source passed 30 tests. Local manifest recovery verified 14 xRouteBench files and one RouterBench pickle. The earlier verifier passed 23 checks. No independent confirmation follows from those counts.
* ed54d48 recorded the [static controls and failed disagreement pilot](PHASE3_EXPERIMENT.md). 9071f60 recorded [upstream findings](contribution/PHASE3_STATUS.md). 2d5a4c5 recorded [120 local answers](LOCAL_BENCHMARK.md). 74f5c79 pinned dependencies and RouterBench bytes.
* efa5ae4 introduced execution-bound feedback, transactional state, propensity correction and monitor-only service arbitration. bd79510 is the clean P3-02 replication source. All 12 replay cells matched the initial run on utility, quality, reconstructed costs, sampled and delivered counts.
* Review fixes cover budget activation during pending work, same-origin API access, pending feedback, pre-assignment Meta predictions and staged-run provenance. The process-exit check passed all nine stages. The post-review suite passed 51 tests, with one Starlette test-client deprecation warning. The real Ollama smoke test received a primary HTTP error, a correct backup answer, then one accepted backup update after reopening SQLite. New CI has not run remotely.

## Resume

Activate the virtualenv, run both strict manifest checks and use the commands in [setup](LOCAL_SETUP.md). For replay use fresh output names. Do not mix earlier files with changed source. Studio contains static experiments. The local demo uses a synthetic warm start. No service needs to remain running.

Review the [research decision](research/RESEARCH_DECISION.md). Prioritize separating delay from sparse sampling and collecting independent streams with adequate completion budgets. Keep strategy switching off in the service. Missing cloud resources, the absence of a sealed corpus, unverified provider settlement and missing Go tooling remain open. No upstream submission is authorized.
