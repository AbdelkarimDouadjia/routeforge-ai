# RouteForge AI · v0.3.0 local research release

This is a local research-engineering release, not a production-ready public inference service. [Release notes](RELEASE_NOTES_v0.3.0.md) · [Verification](RELEASE_CHECKLIST.md)

## Evidence people can check

The project progressed from tie-sensitive winner labels and frozen comparisons (v0.1) to a hierarchical online router and operational stress suite (v0.2). Milestone 1 fixed attribution, recovery and replay interpretation. Milestone 2 added settlement, missing-outcome audits and matched acquisition. Milestone 3 independently challenged those claims and tested transfer on an external panel. See the [experiment registry](EXPERIMENT_REGISTRY.md) and [claims](claims_registry.json). Earlier rankings are specific to their objective and snapshot. The 24 historical static matches never validated all of Phase 2.

### When is routing useful?

On the development streams the quality gap between a hindsight single and best answer per prompt was .2611 on xRouteBench and .1285 on RouterBench. Top ties occurred on 86.9% and 91.0% of rows. These include all-model ties. Ties and headroom can coexist. Predictable specialization is necessary to exploit that opportunity. Regret against an omniscient chooser does not prove a learnable signal.

| Development stream | Best single quality | Oracle quality | Price-aware utility | Frozen LightGBM | Frozen SGA | Best paid pilot |
|---|---:|---:|---:|---:|---:|---:|
| xRouteBench | .4831 | .7442 | .346037 | .280101 | .311999 | .345773 |
| RouterBench | .7591 | .8876 | .455635 | .501073 | .501569 | .497485 |

Utility weights benchmark quality by .8 and normalized cost by .2. All eight static controls including HonestBestFixed matched the archived replay. Frozen contextual routing helped on RouterBench. Updating registry prices and eligibility is the first response to price or availability changes. Another learning update needs evidence of changed relative quality and a credible future horizon. On stable traffic exploration can cost more than it teaches.

[Paired comparisons](../results/phase3/m3-headroom-01/result.json) use the same examples and five orders per configuration. With immediate return at $.0002 per request the best of 36 positive-budget means per dataset trailed the static leader by .000264 and .004084. Paired ranges across shuffles were [−.000528, +.000019] and [−.005472, −.003643], sample SD .000243 and .000780. The first is a small observed difference and its sign changes once. These are sensitivity ranges subject to retrospective selection, not population intervals. No independent equivalence margin was available. Even the prior favorable full-feedback SGA replay on RouterBench fell below frozen SGA at $.001 per label. [Cost decomposition](research/ADAPTATION_VALUE.md) separates probe execution, switch and acquisition. No claim includes a measured all-in cost of training, storage and electricity.

### Which evidence merits a decision?

Random assignment balances actions before execution. Responding users may have different outcomes. A known positive response law can support reweighting. If response depends on unseen quality, one can bound the missing contribution or recover a random sample using trusted adjudication. Decline to recommend change when the interval includes the prospective hurdle, the target moves, observations are untrusted or traffic has insufficient support. A binary check cannot detect a judge sharing the original error. Repeated looks invalidate the fixed-look interpretation. Compare [registered simulation](research/NEGATIVE_FINDINGS.md), [corruption study](research/M3_STATS.md) and [external report](research/M3_EXTERNAL.md).

The external study is a new committed analysis of AutoBench's public score matrix. It has mechanical protections against accidental reuse, no independent custodian. The independent [review](research/M3_REVIEW.md) proved a design error in the positive screen. The follow-up analysis is exploratory. The transferable finding is a distinction between recovering the finite-panel sign, trusting the grade, generalizing to another domain and paying for the switch. No commercial deployment was measured. [Position relative to RAP and MARC](research/M3_POSITION.md).

### What runs locally?

The [local study](LOCAL_BENCHMARK.md) used 48 new CPU generations. Of 32 matched model/question comparisons, 29 kept their letter under reversal. The preferred model flipped with answer order. A per-order oracle did no better than the better fixed model on these questions. With eight new numeric prompts the oracle and larger model both scored five. Session and format effects remain confounded. Another online pilot would have little observable room for improvement.

The local Ollama launcher freezes routing by default. Demo API keys, a trusted SQLite file and a single writer restrict use to loopback. Managed calls reserve each attempt and preserve unresolved liabilities. New budgets inherit open obligations. Incomplete route-only token counts cannot release a hold. Confirmed billing and optional quality remain separate. Do not expose this service to the public or rely on it for paid invoices. [Settlement limits](SETTLEMENT.md) · [Fallback and recovery](PHASE3_SAFETY.md).

## Reproduce from the repository root

Follow [Windows setup](LOCAL_SETUP.md) for the virtual environment and both strict dataset checks first. Preserve existing output folders.

~~~powershell
python scripts/verify_m2.py
python scripts/verify_m3.py
python scripts/verify_m3.py --recompute
python scripts/m3_headroom.py results/phase3/m3-headroom-reproduction
python -m pytest --strict-markers -ra
python scripts/check_crash_recovery.py
python scripts/check_attempt_crashes.py
~~~

The fast checks verify the M2 screens, receipt, local grades and paired deltas. Recompute uses temporary destinations and validates the three pinned public AutoBench files, eligibility, primary outputs, exploratory sensitivity and 3,200 synthetic trials. It downloads only missing public input files into .venv/m3-arb. Use the same Windows Python 3.12.1 environment for exact equality. Numerical solvers may differ elsewhere. The headroom script separately rebuilds frozen controls. Do not combine newer outputs with older manifests. Check source identities in each run. Some runs recorded unrelated concurrent work. The original M2 locked batch stays closed.

For real inference install the two model digests described in the [local report](LOCAL_BENCHMARK.md), start local Ollama and run python scripts/serve_local.py --smoke. Its deliberate primary failure tests fallback, restart and delayed feedback in research mode. Use python scripts/serve_local.py for the frozen demonstration. Open /studio/ for offline charts or /docs for the live local API. The stylesheet is bundled, with no npm runtime dependency. Regenerate only after changing dashboard classes using Tailwind CSS 3.4.19 CLI with -i dashboard/studio.input.css -o dashboard/studio.css --content dashboard/index.html --minify.

### Release verification

82 tests passed. Nine learner and four attempt termination boundaries passed on Windows. The Starlette test client warns about its httpx dependency. The pinned analysis uses a deprecated pandas integrity option. Neither warning changed these results. The [kNN package](contribution/PHASE3_STATUS.md) passed ten targeted upstream tests with documented doubles. No upstream submission, release publication or automatic promotion is authorized.
