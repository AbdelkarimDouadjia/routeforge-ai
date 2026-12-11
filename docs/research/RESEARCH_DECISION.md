# Decision for Phase 3 — measure the incremental value of updates

Proposed research design, 2026-12-12. This is a decision about what to test. No policy promotion or confirmatory result follows from it.

Use an identical warm-start policy with updates disabled as the paired control. Also require a development-selected fixed model, a price-aware static mixture, a task-only rule where the task is observable, the strongest frozen contextual router and a simple adaptive tracker. Freeze feasible candidate sets, prices, label channels, time horizon and tuning budgets before testing. Compare priors with equal training information. Include a no-label arm and a randomized equal-budget acquisition arm.

Estimate cumulative paired differences in task value less measured serving, feedback and routing costs over a fixed horizon. State the monetary value per quality unit or keep quality and currency separate. Exploration affects actual outcomes and costs already, so do not debit the same loss again. Show the difference both before and after acquisition charges. Keep simulated prices separate from settled bills. Charge failed attempts when billed.

Prefer repricing over retraining when the only change is a known tariff. Test targeted acquisition near disagreements against uniform acquisition under the same spend. Log conditional probabilities for acquisition and action separately. Keep randomized audit data independent of the tuning loop. Where observation depends on unrecorded satisfaction, report sensitivity bounds or decline inference.

The [prior art](RELATED_WORK.md) already covers sparse acquisition, contextual exploration and constrained routing. The practical case for this experiment is to identify **when to leave a strong router frozen**. Require a predeclared minimum gain against both the frozen twin and strongest deployable control, with uncertainty across independent streams, multiplicity control and no unacceptable subgroup or budget regressions. Use a fresh sealed corpus for confirmation. A null result, negative result or unsupported comparison remains reportable.
