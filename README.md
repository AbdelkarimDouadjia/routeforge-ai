# RouteForge AI

**When should an LLM router keep its current policy?**

RouteForge is a local research project for comparing fixed, contextual and adaptive LLM routing under incomplete feedback. It pairs a Python evaluation suite with a FastAPI and SQLite service for routing, execution, fallback and settlement.

In a reproducible simulation, a challenger with **35% true accuracy appeared to score 84.34%**. Every success was reported, but only one failure in ten. A randomized comparison favored the inferior policy in all 200 trials. The request assignment was random. The feedback was selective.

[Technical report and release notes](docs/RELEASE.md) · [Local setup](docs/LOCAL_SETUP.md) · [Interview guide](docs/INTERVIEW.md) · [Evidence registry](docs/claims_registry.json)

## Three findings

1. **A frozen strategy can win.** PriceAwareFixed led the frozen controls on xRouteBench. Frozen contextual SGA led on RouterBench. Neither paid acquisition pilot beat the stronger control on its stream. [Matched comparisons](docs/research/ADAPTATION_VALUE.md)
2. **Rechecking missing reports cannot catch every bad grade.** An independent verifier caught concealed harm in a synthetic experiment. With a shared error it favored harm 399 times in 400 trials. [Falsification study](docs/research/M3_STATS.md)
3. **A correct audit does not guarantee transfer.** On an external AutoBench panel, a contextual predictor lost to a fixed model in the audit domains and beat it on quality in other domains at roughly 6.8 times the serving cost. The locked positive screen was impossible to pass under the masking design. We kept the failure and documented the proof. [External study](docs/research/M3_EXTERNAL.md) · [Independent recalculation](docs/research/M3_REVIEW.md)

AutoBench scores are cached committee grades. Reporting masks are simulated. The external analysis used a committed protocol and a public dataset with a known published headline. No independently blinded deployment trial was performed.

## Run locally

Use Python 3.12.1 and uv on Windows. The commands below assume a fresh checkout. See [setup](docs/LOCAL_SETUP.md) for trusted data sources and operating limits.

~~~powershell
uv venv --python 3.12
uv pip install -r requirements-windows-py312.txt -e ".[dev]"
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
python scripts/download_xroutebench.py --strict-manifest
python scripts/download_routerbench.py --strict-manifest
python scripts/verify_m2.py
python scripts/verify_m3.py --recompute
python -m pytest --strict-markers -ra
~~~

With Qwen2.5 0.5B and 1.5B installed in local Ollama, run python scripts/serve_local.py --smoke for a deliberate outage and delayed feedback. Run python scripts/serve_local.py for the frozen demonstration. [Studio](http://127.0.0.1:8000/studio/) displays archived research. [API documentation](http://127.0.0.1:8000/docs) exposes the local service. No paid provider is configured.

## What is supported

Use one trusted local writer, a new SQLite database and loopback access. The Ollama launcher freezes the policy. Research configurations may update model estimates. Automatic strategy switching is disabled in serving. The ledger preserves unknown charges until reconciliation. It cannot authenticate invoices or enforce a provider's ultimate bill.

[Architecture](docs/ARCHITECTURE.md) · [Settlement](docs/SETTLEMENT.md) · [Live inference](docs/LOCAL_BENCHMARK.md) · [Statistical assumptions](docs/research/SELECTIVE_FEEDBACK.md) · [Research comparison](docs/research/M3_POSITION.md) · [Upstream patch](docs/contribution/PHASE3_STATUS.md)

## Provenance

The [experiment registry](docs/EXPERIMENT_REGISTRY.md) preserves earlier versions. Public datasets retain their original terms. External study derived from [AutoBench, Do LLM Routers Pay for Themselves? (2026)](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/tree/fd62968b8c7ef21206098c19ac4f8d3db867c044), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study selects complete rows, removes potential overlap and simulates selective reporting. No vendor answer text is redistributed.
