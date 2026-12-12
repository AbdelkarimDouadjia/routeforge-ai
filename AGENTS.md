# RouteForge working agreement

Read [the handover](docs/PROJECT_HANDOVER.md) and [local setup](docs/LOCAL_SETUP.md) first.
Use a project virtual environment. Preserve historical artifacts and write new runs to fresh directories.
Run the strict dataset checks before experiments. Only open trusted local databases and pinned pickle bytes.
Treat both public benchmark streams and the 60 local templates/variants as development data.
Record the revision, source and manifest hashes, configuration, evaluator, environment and negative findings.
Keep decision, execution and feedback records separate. A model-selection probability is not an execution probability.
Run the complete tests after behavioral edits and the process-exit check after persistence changes.
Do not push, merge, publish, spend money or transmit private code without the owner's approval.

## Continuing development

RouteForge compares fixed, offline and adaptive policies on the same eligible models and objective. Keep model predictions independent of execution and label availability. Work on a local research branch based on the latest verified development revision. Inspect status and fetch before changing branches. Preserve main, v0.2-phase2 and all prior results.

* src/routeforge contains data loaders, features, policies, stream execution, evaluation, API and storage.
* scripts contains acquisition, experiments, audits and the local Ollama launcher. dashboard contains Studio. tests contains the behavioral and data regressions.
* Follow docs/LOCAL_SETUP.md for uv and activation. Run both download scripts with --strict-manifest, then python -m pytest --strict-markers -ra and python scripts/check_crash_recovery.py.
* Read docs/HANDOFF.md for current evidence and blockers. Update it, the experiment registry and claims registry when findings change. Never mix stage artifacts across source or config identities.

## Milestone 2

Read docs/HANDOFF.md for current scope. Keep results/phase3/registered-01 and docs/research/m2_lock.json closed. Use python scripts/verify_m2.py to check archived evidence against the recorded source. Keep future changes in separately identified runs. Both local pilots are development data. Follow docs/research/M2_CORPORA.md before handling external outcomes. Keep research decisions offline, automatic switching disabled and disputed charges reserved. Also run python scripts/check_attempt_crashes.py after persistence changes.

## Milestone 3 release

Read docs/RELEASE.md and docs/research/M3_REVIEW.md. Preserve docs/research/m3_lock.json, the locked sources and results/phase3/m3-arb. Use python scripts/verify_m3.py --recompute for computational reproduction in fresh temporary directories. The primary usefulness screen is impossible under its chosen mask. The later sensitivity is exploratory. All three local pilots and the public AutoBench panel are now previously examined data. Never present committee scores as operational truth. Keep the local demo frozen, offline diagnostics separate and disputed costs reserved.

## v0.3.0 release

Read docs/RELEASE_CHECKLIST.md, docs/RELEASE_NOTES_v0.3.0.md and docs/LICENSING.md. This is a documentation and verification milestone, not a research phase. Keep README figures tied to their source reports and the claims registry. Record remote CI evidence only for the exact commit it ran on. User-facing launchers (routeforge serve, serve_local.py, the Docker app) serve frozen routing on loopback; keep it that way. verify_m2.py reads frozen inputs at d09f9cb when the working tree has moved, so it needs Git history (CI uses fetch-depth 0). Keep llmrouter_issue210_m3.patch unchanged; the submission candidate is llmrouter_issue210_rc.patch. Every push, merge, tag, visibility change, release and upstream comment or PR needs the owner's explicit approval for that action.
