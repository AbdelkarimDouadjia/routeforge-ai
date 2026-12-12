# 0.3 local research release candidate · checklist and verification report

Branch `v0.3-local-research`. Code verified at 6cb4f68 (6cb4f686fd2625e7b126bb594bcb70fb6f087b71). The release-documentation commit that adds this file changes documentation and one Dockerfile comment only. Remote CI below runs on that documentation commit itself. Automatic policy switching remains disabled.

## Changelog since Milestone 3 (14fe456)

* 3a9c6a9: `verify_m3.py --recompute` works from a Git-free source archive by separating verification from issuing a new receipt. Local demo restricted to loopback hosts. Request size, message count and temperature validated before any routing decision.
* 6cb4f68: descriptive release audit (`scripts/audit_release.py`) of AutoBench exclusions, paired spread and development replay counts. kNN tie check on unpriced rows.
* Release documentation: restructured README, [licensing and notices](LICENSING.md), exclusion audit in the [external report](research/M3_EXTERNAL.md), [demo script](DEMO.md), [maintainer PR draft](contribution/LLMROUTER_PR.md), portfolio copy and three explanation levels in the [interview guide](INTERVIEW.md), Dockerfile warning to publish on loopback only.

## Local verification (Windows 11, Python 3.12.1, December 12, 2026)

| Check | Result |
|---|---|
| `pytest --strict-markers -ra` | 84 collected, 84 passed, 0 skipped, 1 warning (Starlette test-client deprecation) |
| `check_crash_recovery.py` | 9/9 learner stages after forced exit |
| `check_attempt_crashes.py` | 4/4 settlement stages after forced exit |
| Strict manifests | 14 xRouteBench files + 1 RouterBench file |
| `verify_m2.py`, `verify_m3.py` | Passed |
| `audit_release.py` | Passed: 198/199 eligibility, 51/73/74 split, costs, contrasts, 1,020 replay cells |
| Fresh environment (previous session, 14fe456 + 3a9c6a9) | New Python 3.12.1 venv, downloads, 82 tests, Git-free `verify_m3.py --recompute` passed |
| Live Ollama | Frozen server answered. Outage smoke test showed fallback answer and feedback credited to the fallback model after restart |
| Upstream patch | 10 targeted checks with controlled embedding and Torch doubles. Not upstream CI. |

Test subsets are not counted separately. The 84 tests include all targeted regression tests.

## Remote CI

[Run 49007489022](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/49007489022), push event, commit 9e8f332e8f08841ad0d55d61738b98aa18eb3e5d (the release-documentation commit), conclusion **success**.

| Job | Datasets | Tests | Evidence verifiers |
|---|---|---|---|
| test (ubuntu-24.04) | 14 xRouteBench files strict, RouterBench verified | 84 passed, 0 failed, 0 skipped, 1 warning | verify_m2 and verify_m3 passed |
| test (windows-latest) | 14 xRouteBench files strict, RouterBench verified | 84 passed, 0 failed, 0 skipped, 1 warning | verify_m2 and verify_m3 passed |

Both jobs used fresh runners with a clean dependency install and fresh dataset downloads. The warning is the Starlette test-client deprecation. The crash harnesses and full recomputation run only on manual dispatch and were not run remotely. They passed locally (above). Later commits that only edit this checklist are not covered by this run.

## Security and privacy audit

* Full history scanned for common key, token and private-key patterns: none found. No `.env`, database, pickle, parquet or model weight is tracked. Raw datasets are ignored and downloaded with SHA-256 checks.
* Pinned dependencies: `pip-audit` found no known vulnerabilities.
* Signing secret is random per process. API keys are fixed public demo keys, including an admin key. The launcher and `routeforge serve` bind loopback, the Ollama launcher adds a trusted-host check, and compose publishes on 127.0.0.1. The Dockerfile now warns against publishing on all interfaces.
* Route-only (`external`) decisions accept caller-attested token counts from feedback and may meter, releasing most of the hold ([settlement contract](SETTLEMENT.md)). This is intended for a trusted caller that pays its provider directly. In any multi-tenant use a feedback writer could understate usage to free budget. Such counts would then need admin-verified settlement. Raised by an automated push review and accepted as a documented trust assumption, not changed in this release.
* SQLite stores pickled learner state. Open only trusted local databases.
* Disclosed, not rewritten: Git author metadata includes the owner's email. `docs/PROGRESS.md` names a historical cloud path, and two archived baseline results under `results/v0.3/baselines/` record a local interpreter path. They are preserved as historical artifacts.

## Licensing audit

MIT for RouteForge (owner's choice since v0.1). Dependencies permissive or MPL-2.0. Tailwind notice bundled. AutoBench CC BY 4.0 with attribution. xRouteBench and RouterBench declare no license, so only manifests and aggregates are kept. Qwen2.5 0.5B and 1.5B Apache-2.0, not committed. LLMRouter MIT. Details in [LICENSING.md](LICENSING.md).

## Artifact hashes (SHA-256 of committed blob bytes)

| Artifact | SHA-256 |
|---|---|
| docs/research/m3_lock.json | 50d519a0975983fe1aadea9a2b8edc9e65477d4c1a3e2540522d13846ee88149 |
| docs/research/m2_lock.json | 239542bf4a45ae35a896c8f1b62cd370da89b87e106e39ae508133f2ad5ebe9c |
| results/phase3/m3-arb/first/receipt.json | f5fb0bf0dca4169b5ef82c0236345491c79f4b5cc4f112362b5114e3d335123b |
| results/phase3/m3-arb/first/result.json | 31f94855bd16e9db3d1015694af41ecf49c17596f4318a6177fccfca9611e13b |
| docs/contribution/llmrouter_issue210_m3.patch | 03c295f11e3677792aa0ac43f06f4fc9151d57146a0c0f362dab47a745311ab1 |
| requirements-windows-py312.txt | 26f25ff2092ae5f81a439bb94c96282bbe96e05f921cb998851b655b99be18aa |
| data/xroutebench/manifest.json | d4ad21a8bdd512cdedcaaf866c00751d0d5b029ba4916e453ba0dccaa5584486 |
| data/routerbench/manifest.json | ff71ac0c57990646a64013637c32b0148477fc293ecb1879c6dd2936fd3538f1 |
| F:/routeforge-m3-14fe456.bundle (local backup) | e1ec7cf230fdaea9a03c4c684fcbdcb8de051c0c8a352e4f188c9b9e07fc9b76 |
| F:/routeforge-m2-d09f9cb.bundle (local backup) | cd4b4d539986c3cdea1a2cd7cb04a0b8688a7358de90eff317ec9aec4f71a0e5 |
| F:/routeforge-b068390.bundle (local backup) | 92f67a14c0f7db32125926d7a896fc55d90d4ffe07741ac4fdb70c09f71d490f |

## Upstream contribution

[LLMRouter #210](https://github.com/ulab-uiuc/LLMRouter/issues/210) checked December 12, 2026: open, no comments, no linked or competing PR. Upstream default head still f026119, the patch base. The [PR draft](contribution/LLMROUTER_PR.md) asks first whether the reporter is working on a fix. Nothing has been submitted.

## Remaining issues

**Release blockers.** None known. Local and remote checks passed.

**Nonblocking limitations.**
* Download scripts resolve from upstream `main`. An upstream rewrite would fail strict verification rather than change data silently. Pinning revisions would need a separately recorded change.
* The dependency snapshot is Windows-derived and not hash-locked.
* `pyproject.toml` still reports version 0.1.0. Bump it when the owner tags a release.
* The AutoBench retained panel is easier and cheaper than the full benchmark.
* Starlette test-client deprecation warning.

**Optional future research.** Independent corpus with blinded custody, trusted evaluator, delay versus sparsity separation, real economic mandate. Not part of this release.

**Unsupported production capabilities.** Public exposure, multi-writer or replicated storage, authenticated tenant identity, provider invoice authentication, distributed accounting, automatic policy promotion.

## Owner decisions outstanding

Authorize a public release or visibility change, a merge into `main`, a version tag, and any upstream comment or PR. None are performed by this checklist.
