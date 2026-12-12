# v0.3.0 local research release · checklist and verification report

**Local research-engineering release, not a production-ready public inference service.** Branch `v0.3-local-research`. Automatic policy switching disabled. No paid provider configured.

## v0.3.0 changes (after the release candidate 6308ca8)

* 20f4ba4: version 0.3.0 in package, FastAPI, `/health` and `/ready`. `routeforge serve` and the Docker module app serve frozen routing by default, `--research` opts in to learner updates, non-loopback hosts are refused without `--allow-non-loopback`. Downloads fetch immutable upstream commits (xRouteBench ea4b6e1b29d9a734f55f0a637baf326bad6aa681, RouterBench 784021482c3f320c6619ed4b3bb3b41a21424fcb) whose files match every manifest SHA-256; manifests, dataset bytes and results are unchanged. `httpx2` (BSD-3, with httpcore2 and truststore) added for Starlette's test client, removing its deprecation warning. CI actions moved to Node 24 versions (checkout v7, setup-python v7, cache v6) with full history. `verify_m2.py` reads frozen inputs at d09f9cb when the working tree has moved, still requiring exact digests. 13 new regression tests.
* Follow-up: `verify_m3.py --recompute` creates the parent of the locked screen's `.venv/m3-arb` cache, which failed on CI runners that have no project `.venv`. The locked `m3_screen.py` is unchanged.

## Release candidate changelog (14fe456 → 6308ca8)

* 3a9c6a9: `verify_m3.py --recompute` works from a Git-free source archive by separating verification from issuing a new receipt. Local demo restricted to loopback hosts. Request size, message count and temperature validated before any routing decision.
* 6cb4f68: descriptive release audit (`scripts/audit_release.py`) of AutoBench exclusions, paired spread and development replay counts. kNN tie check on unpriced rows.
* Release documentation: restructured README, [licensing and notices](LICENSING.md), exclusion audit in the [external report](research/M3_EXTERNAL.md), [demo script](DEMO.md), [maintainer PR draft](contribution/LLMROUTER_PR.md), portfolio copy and three explanation levels in the [interview guide](INTERVIEW.md), Dockerfile warning to publish on loopback only.

## Local verification of 20f4ba4 (Windows 11, Python 3.12.1, December 12, 2026)

| Check | Result |
|---|---|
| `pytest --strict-markers -ra` | 97 passed, 0 skipped, 0 warnings |
| `check_crash_recovery.py` | 9/9 learner stages after forced exit |
| `check_attempt_crashes.py` | 4/4 settlement stages after forced exit |
| Strict manifests | 15/15 files. Fresh downloads from the pinned revisions into an empty directory also verified. |
| `verify_m2.py` | Passed, with 3 moved inputs read at d09f9cb |
| `verify_m3.py --recompute` | Screen, external, sensitivity and stats reproduced. The follow-up fix was also checked in a source archive with no `.venv` and no `.git`. |
| `pip-audit` on the pinned set | No known vulnerabilities |
| Live Ollama (0.17.7, qwen2.5 0.5b and 1.5b, CPU) | Frozen server: `/ready` reported frozen mode and no switching, `qwen2.5:1.5b` answered `4` without fallback, Studio served. Smoke test: HTTPError on the deliberately broken `qwen2.5:0.5b`, fallback `qwen2.5:1.5b` answered `4`, feedback after restart credited to `qwen2.5:1.5b`. |
| Docker | Not built. Docker is not installed on the verification machine. |

## Remote CI

| Run | Event | Commit | Result |
|---|---|---|---|
| [49007489022](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/49007489022) | push | 9e8f332 | Ubuntu and Windows: 84 passed, verifiers passed |
| [49007909768](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/49007909768) | push | 6308ca8 | Ubuntu and Windows: 84 passed |
| [49019918723](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/49019918723) | push | 20f4ba4 | **Success.** Ubuntu and Windows: strict datasets 15/15, 97 passed, 0 skipped, `verify_m2` (moved inputs at d09f9cb) and `verify_m3` passed. Crash and recompute steps skipped by design on push. |
| [49019917507](https://github.com/AbdelkarimDouadjia/routeforge-ai/actions/runs/49019917507) | workflow_dispatch | 20f4ba4 | **Failure.** Ubuntu and Windows: 97 passed, verifiers passed, **9/9 learner and 4/4 settlement forced-exit stages passed remotely**. Windows `verify_m3.py --recompute` failed: `FileNotFoundError: '.venv\\m3-arb'` because runners have no project `.venv`. Fixed in the follow-up commit. |

Runs on later commits, including any repeated full recomputation, are recorded in the pull request and the GitHub release, not here, because this file cannot name its own commit. No runtime-deprecation annotations remained on 20f4ba4. Git's default-branch hint appears in runner logs and is informational.

## Security and privacy audit

* Full history scanned for common key, token and private-key patterns: none found. No `.env`, database, pickle, parquet or model weight is tracked. Raw datasets are ignored and downloaded with SHA-256 checks.
* Pinned dependencies including httpx2, httpcore2 and truststore: `pip-audit` found no known vulnerabilities.
* Signing secret is random per process. API keys are fixed public demo keys, including an admin key. `routeforge serve` and the Ollama launcher bind loopback, the CLI refuses other hosts without `--allow-non-loopback`, the Ollama launcher adds a trusted-host check, compose publishes on 127.0.0.1 and the Dockerfile warns against publishing on all interfaces. These public keys are not production authentication.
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
| requirements-windows-py312.txt (0.3.0, adds httpx2) | 6810d4fc0e17b73d37d37d88f9b56cd2e631a894924d41a2f3c05dbb900ac777 |
| requirements-windows-py312.txt (M2 locked, at d09f9cb) | 26f25ff2092ae5f81a439bb94c96282bbe96e05f921cb998851b655b99be18aa |
| docs/contribution/llmrouter_issue210_rc.patch | a977e98c46d1adbc3b460818500d62e2675779772d091e914417f57f9aacf092 |
| data/xroutebench/manifest.json | d4ad21a8bdd512cdedcaaf866c00751d0d5b029ba4916e453ba0dccaa5584486 |
| data/routerbench/manifest.json | ff71ac0c57990646a64013637c32b0148477fc293ecb1879c6dd2936fd3538f1 |
| F:/routeforge-m3-14fe456.bundle (local backup) | e1ec7cf230fdaea9a03c4c684fcbdcb8de051c0c8a352e4f188c9b9e07fc9b76 |
| F:/routeforge-m2-d09f9cb.bundle (local backup) | cd4b4d539986c3cdea1a2cd7cb04a0b8688a7358de90eff317ec9aec4f71a0e5 |
| F:/routeforge-b068390.bundle (local backup) | 92f67a14c0f7db32125926d7a896fc55d90d4ffe07741ac4fdb70c09f71d490f |

## Upstream contribution

[LLMRouter #210](https://github.com/ulab-uiuc/LLMRouter/issues/210): with the owner's approval a deferential comment was posted on December 12, 2026 ([comment](https://github.com/ulab-uiuc/LLMRouter/issues/210#issuecomment-7658869452)) asking whether the reporter still plans a PR and offering the patch and tests. No PR has been opened. Nothing is accepted. Submission candidate: [llmrouter_issue210_rc.patch](contribution/llmrouter_issue210_rc.patch), which is the M3 patch plus a torch import skip. Evidence levels, including a full-dependency upstream suite comparison with no new failures, are in the [maintainer draft](contribution/LLMROUTER_PR.md).

## Remaining issues

**Release blockers.** None known after the follow-up fix, pending its CI as recorded in the PR.

**Nonblocking limitations.**
* The dependency snapshot is derived from Windows and not hash-locked. CI installs it on Ubuntu and Windows.
* The AutoBench retained panel is easier and cheaper than the full benchmark.
* `verify_m2.py` needs Git history when frozen inputs have moved. A Git-free archive of a later release verifies M3 but not M2.
* Docker image not built during verification.
* Raw datasets resolve from Hugging Face. If upstream deletes the pinned commits, acquisition fails rather than changing data.

**Optional future research.** Independent corpus with blinded custody, trusted evaluator, delay versus sparsity separation, real economic mandate. Not part of this release.

**Unsupported production capabilities.** Public exposure, multi-writer or replicated storage, authenticated tenant identity, provider invoice authentication, distributed accounting, automatic policy promotion, untrusted caller-attested route-only usage.

## Owner approvals (December 12, 2026)

Approved: push this branch to the private repository and dispatch the full workflow once; open a PR into `main` and merge it if CI on the head passes, then verify CI on `main`; create an annotated `v0.3.0` tag and a GitHub release in the private repository; post the drafted comment on LLMRouter #210. Not approved: changing repository visibility, a public release, opening an upstream PR or rewriting history.

To make the repository public later (owner action):

~~~bash
gh repo edit AbdelkarimDouadjia/routeforge-ai --visibility public --accept-visibility-change-consequences
~~~
