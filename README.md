# RouteForge AI

**Auditing LLM routing decisions under selective and costly feedback.**

RouteForge is a local research-engineering project that asks when a system choosing between language models should change its routing policy. It pairs a reproducible Python evaluation suite with a FastAPI and SQLite service that routes real local Ollama requests, falls back on failure, attributes feedback to the model that actually answered and settles usage durably.

## Why it matters

Routers are often tuned on user ratings, and users rate only some answers. In a reproducible simulation, a challenger with **35% true accuracy appeared to score 84.34%**: every success was reported, only one failure in ten. A randomized comparison favored the inferior policy in **all 200 trials**. Requests were assigned at random, but the feedback was selective. RouteForge measures that bias, decides when to buy more evidence and abstains when the evidence cannot settle the question.

[Technical report and release notes](docs/RELEASE.md) · [Local setup](docs/LOCAL_SETUP.md) · [Three-minute demo](docs/DEMO.md) · [Interview guide](docs/INTERVIEW.md) · [Claims registry](docs/claims_registry.json) · [Release checklist](docs/RELEASE_CHECKLIST.md)

## Architecture

~~~mermaid
flowchart LR
  C[Client] -->|API key, idempotency key| A[FastAPI service]
  A --> P[Frozen routing policy<br/>eligibility and prices]
  P -->|intended action + propensity| L[(SQLite ledger<br/>decisions, attempts, reservations)]
  P --> E[Executor]
  E -->|attempt 1| M1[Ollama model A]
  E -->|fallback| M2[Ollama model B]
  E -->|usage and responder| L
  F[Delayed feedback] -->|signed decision token| A
  A -->|quality credited to responder| L
  R[Offline research suite] -.->|replay, audits, bounds| S[Studio: archived results]
~~~

Decision, execution and feedback are separate records. A model-selection probability is never reused as an execution probability. See [architecture](docs/ARCHITECTURE.md) and [settlement](docs/SETTLEMENT.md).

## Core findings

1. **Selective feedback can reverse a comparison.** With 585 of 1,000 outcomes missing, the reported data are consistent with any challenger rate from 35% to 93.5%. Against a 50% baseline the sign is not identified without further assumptions. [Identification and assumptions](docs/research/SELECTIVE_FEEDBACK.md)
2. **Rechecking missing reports cannot catch every bad grade.** Randomized follow-up audits recovered the right decision in synthetic tests. When the verifier shared the original grading error, the monitor favored harm 399 times in 400 trials. With undetected label inversion it favored a harmful challenger 141 times in 200. [Corruption study](docs/research/M3_STATS.md) · [Negative findings](docs/research/NEGATIVE_FINDINGS.md)
3. **A frozen strategy can win.** Across 1,020 cached development replay comparisons, neither paid feedback-acquisition design beat the strongest frozen control on its benchmark. A failed superiority test is not proof of equivalence. [Adaptation economics](docs/research/ADAPTATION_VALUE.md)
4. **A correct audit does not guarantee transfer.** On an external AutoBench panel, a contextual predictor lost to a fixed model in the audit domains but beat it on transfer domains at about 6.8 times the serving cost. The registered positive screen was impossible to pass under its masking design. We kept the failure and documented the proof. [External study](docs/research/M3_EXTERNAL.md) · [Independent recalculation](docs/research/M3_REVIEW.md)

## External benchmark

The [AutoBench October 2026 matrix](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/tree/fd62968b8c7ef21206098c19ac4f8d3db867c044) has 252 questions, 20 models, committee judge scores and billed costs. Completeness rules kept 199 questions, an overlap screen removed one, and the remaining 198 were split by domain into construction (51), audit (73) and transfer (74). The methodology was frozen at commit 88a2535 before policy scoring.

| Transfer panel (74 questions) | Mean judge score | Serving cost |
|---|---:|---:|
| Cheapest fixed | 4.2033 | $0.0103 |
| Construction-best fixed | 4.6615 | $0.1469 |
| Frozen contextual ridge | 4.7109 | $0.9962 |
| Greedy online updates | 4.7771 | $1.9356 |
| Hindsight per-question oracle | 4.9082 | $0.8494 |

Scores are cached LLM-committee grades in native judge points, not verified factual accuracy. The excluded questions were longer, harder and costlier than the retained ones, so these numbers describe the retained panel only. The dataset's published headline was known in advance and no independent custodian held the data. This is a **locked external replay with independent recalculation, not a blinded confirmation**.

## Why adaptation is not always worthwhile

| Development stream | Best single quality | Oracle quality | Strongest frozen utility | Best paid acquisition pilot |
|---|---:|---:|---:|---:|
| xRouteBench | 0.4831 | 0.7442 | 0.346037 | 0.345773 |
| RouterBench | 0.7591 | 0.8876 | 0.501569 | 0.497485 |

Oracle headroom exists, but most rows are top ties (86.9% and 91.0%), and exploiting the gap needs signals available before the decision. Price or availability changes are handled by repricing the registry, not by relearning. A learning update has to repay its exploration and labeling costs over a credible horizon.

## Real local inference

The local benchmark ran 48 new CPU generations with Qwen2.5 0.5B and 1.5B through Ollama. In 29 of 32 matched comparisons the models kept the same answer letter after the options were reversed, and reversing the options reversed the model ranking. Position bias, not routing, dominated this small portfolio, so no further adaptation experiment was justified. The live service demonstrates a deliberate outage, a real fallback answer and feedback credited to the fallback model after a restart. [Local benchmark](docs/LOCAL_BENCHMARK.md)

## Reliability and testing

| Check | Result |
|---|---:|
| Automated test suite | All passing locally and in CI on Ubuntu and Windows |
| Learner forced-process-exit recovery | 9/9 stages |
| Settlement forced-process-exit recovery | 4/4 stages |
| Strict dataset manifests | 15/15 files from pinned upstream revisions |
| Archived evidence verifiers and full M3 recomputation | Passed |
| Dependency audit (pip-audit) | No known vulnerabilities |

Exact counts, commits and CI run links are in the [release checklist](docs/RELEASE_CHECKLIST.md).

Feedback, budget effects, learner state, random state and checkpoints commit in one SQLite transaction. Unknown provider charges stay reserved until reconciled. 

## Quick install

Python 3.12 and [uv](https://docs.astral.sh/uv/). Commands are PowerShell; on Linux or macOS activate `.venv/bin` instead.

~~~powershell
uv venv --python 3.12
uv pip install -r requirements-windows-py312.txt -e ".[dev]"
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PYTHONUTF8 = "1"
python scripts/download_xroutebench.py --strict-manifest
python scripts/download_routerbench.py --strict-manifest
~~~

## Reproduce

**Quick verification (minutes):**

~~~powershell
python -m pytest --strict-markers -ra
python scripts/verify_m2.py
python scripts/verify_m3.py
~~~

**Full reproduction (longer, CPU-bound):**

~~~powershell
python scripts/check_crash_recovery.py
python scripts/check_attempt_crashes.py
python scripts/verify_m3.py --recompute
~~~

**Offline service:** `routeforge serve` starts frozen routing on 127.0.0.1 with offline dry-run responses. `--research` enables learner updates. Non-loopback hosts are refused.

**Live demo** (needs local Ollama with `qwen2.5:0.5b` and `qwen2.5:1.5b`): `python scripts/serve_local.py --smoke` runs the outage, fallback and restart check, and `python scripts/serve_local.py` starts the frozen loopback service with [Studio](http://127.0.0.1:8000/studio/) and [API docs](http://127.0.0.1:8000/docs). No paid provider is configured.

## Technical report

[Release notes and report](docs/RELEASE.md) · [Experiment registry](docs/EXPERIMENT_REGISTRY.md) · [Protocol](docs/research/M3_PROTOCOL.md) · [Statistical audit](docs/research/M3_STATS.md) · [Research position](docs/research/M3_POSITION.md)

## Limitations

* Supported boundary: **one trusted writer on loopback** with a fresh SQLite file. Demo API keys are public in source. Do not expose the service publicly or use it for paid invoices.
* Automatic policy switching is disabled in serving. No safe-switching guarantee is claimed.
* Evidence comes from synthetic simulations, cached benchmark replay, one locked external replay and a small live CPU benchmark. No production traffic or user study was measured.
* All examined datasets are now development data. Stronger claims need a new independent corpus, a trusted evaluator or a real economic mandate.
* Provider invoice authentication, distributed accounting and multi-tenant production security are out of scope.

## Related research

RouteForge builds on existing work and does not claim to have invented these methods: contextual bandits and propensity logging, double sampling for missing outcomes ([Coppock et al.](https://doi.org/10.1017/pan.2016.6); [Levis et al.](https://arxiv.org/abs/2204.02432)), partial identification, portfolio evaluation ([RAP](https://arxiv.org/abs/2611.34825)) and deployment commitment ([MARC](https://arxiv.org/abs/2611.20417)). See [related work](docs/research/RELATED_WORK.md).

## License and attribution

Code and documentation: [MIT](LICENSE). External study derived from AutoBench, *Do LLM Routers Pay for Themselves?* (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with complete-row selection, overlap exclusion and simulated reporting. No benchmark answer text or raw dataset is redistributed. See [licensing and third-party notices](docs/LICENSING.md).
