# Pull request draft · v0.3-local-research → main

**Title:** RouteForge AI v0.3.0: auditing LLM routing decisions under selective and costly feedback

Not opened. Requires the owner's approval. Merging requires separate approval.

## Summary

Brings `main` from v0.1 (b6e34ff) to the v0.3.0 local research-engineering release. Includes the v0.2 Phase 2 work, preserved on `v0.2-phase2`, and all Phase 3 milestones. **This is a local research release, not a production-ready public inference service.**

## Project evolution

* **v0.1** tie-sensitive winner labels, frozen benchmark comparisons and a FastAPI service.
* **v0.2** hierarchical online routing, RouterBench external replay, SQLite persistence and real local multi-model execution.
* **Phase 3 M1** execution-bound feedback, atomic learner recovery, propensity correction, monitor-only arbitration and clean replication.
* **M2** per-attempt settlement with unresolved liabilities, selective-feedback reproduction, bounded missing-outcome audits and matched acquisition economics.
* **M3** independent statistical challenge, a locked AutoBench external replay, routing headroom diagnostics and the local position-bias benchmark.
* **Release** v0.3.0 metadata, frozen-by-default launchers, loopback enforcement, pinned dataset revisions, licensing notices and release documentation.

## Findings

See [release notes](RELEASE_NOTES_v0.3.0.md). In short: selective feedback made a 35% model look like 84.34% and won 200/200 randomized comparisons. Follow-up audits help only when grades are trustworthy. Paid adaptation did not beat a strong frozen policy across 1,020 replay comparisons. On the locked external replay the best-scoring adaptive policy cost 13.18 times the fixed model.

## Negative findings preserved

Original monitor failure, impossible registered external screen (proof in [M3_REVIEW](research/M3_REVIEW.md)), no paid acquisition gain, position-dominated local benchmark, and an easier retained AutoBench panel. See [NEGATIVE_FINDINGS](research/NEGATIVE_FINDINGS.md).

## CI evidence

See the [release checklist](RELEASE_CHECKLIST.md) for runs on the exact head commit, including the manual full-reproduction run if authorized.

## Supported boundary

Trusted single-writer loopback service. Public demo keys, no production authentication, no paid provider, automatic switching disabled. Caller-attested route-only usage is trusted only under that local model.

## Security and licensing

No credentials, databases, weights or raw benchmark files tracked. Disclosed in history: owner's Git author email, an old cloud path and two archived interpreter paths. MIT code. AutoBench CC BY 4.0 with attribution. xRouteBench and RouterBench declare no license, so only manifests and aggregates are included. See [LICENSING](LICENSING.md).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
