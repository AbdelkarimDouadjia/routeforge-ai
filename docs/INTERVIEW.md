# Presenting RouteForge

## Recruiter version

RouteForge tests whether a system choosing between language models should change its behavior. Customers often rate only some answers. In one controlled example a worse model appeared much better because most failures went unreported. The project shows how to measure that bias, when to seek more evidence and how to keep a local inference service running when the first model fails.

**CV description.** Local LLM routing research project combining contextual policies, selective-feedback experiments and a FastAPI/SQLite inference service. Includes reproducible negative results, cost accounting, real Ollama fallback and forced-process recovery tests.

Use personal contribution verbs only for work you performed and can defend. Describe assisted implementation, review and unresolved limitations honestly.

## ML engineering interview

**Why compare fixed strategies?** The best model may dominate, prices can change without quality drift, or prompt features may fail to predict specialization. An oracle knows every answer. A real router knows only prompt and eligible models, prices and prior experience. Measure the gap to a strong simple alternative after paying for feedback.

**How does the bandit learn?** The prompt is context and the selected model is an action. Only a served answer can supply that example's observed reward. Exploration spends traffic to learn about alternatives. Keep full cached matrices inside the evaluator. Log the probability conditional on history and eligibility. A second paired assignment can be deterministic given the first. A fallback chain has a different probability law.

**Walk through an outage.** Keep the intended action immutable. Reserve a ceiling before each attempt. Record failed attempts, including disputed charges. Attribute quality to the responder. An ideal strategy-level evaluation includes the entire chain and a utility for failed service. This release withholds fallback strategy credit rather than inventing that utility. Duplicate requests use a tenant-scoped key. Uncertain exposure remains reserved. Usage settlement does not need a rating.

**What survives a crash?** Commit feedback, budget effects, updated learner state, random state and checkpoints in one SQLite transaction. Compare the durable snapshot and checkpoints after forced exits. The acknowledgment case must advance generation once and reject duplicates. A remote call is outside the transaction. An unknown invoice remains unresolved. The supported boundary is one trusted writer.

**Demonstrate it.** Run the smoke command from [the release notes](RELEASE.md). Point to the original action, second model, usage and delayed update. Open Studio and identify which charts are archived. Never imply these are live customer metrics.

## Applied research discussion

**Derive the reversal.** Out of 1,000 expected challenger outcomes, 350 successes and 65 failures are reported. 350/415 is 84.34%. With 585 unknown outcomes, total success can be 350 to 935. Against a known 50% baseline, the difference can range from −15 to +43.5 percentage points. Those are population identification bounds. A finite experiment also has sampling uncertainty. If the .1 reporting law is actually known, weighting can recover missing mass. Routing propensity alone cannot.

**What does double sampling buy?** Randomly revisit a subset of missing original outcomes and use the known inclusion law. Unanswered revisits retain worst-case endpoints. Pay for requests even if refused. For suspected wrong labels, randomly recheck observed examples too. A second judge with the same systematic mistake provides no independent evidence. Missingness, corrupt labels and a changed user preference require different assumptions.

**Explain the failed external test.** The simulator hid only losses. Every unobserved contribution to win share was zero. The worst-case lower endpoint therefore equaled the actual score. Every genuine winner was already identified. The proposed usefulness test was impossible. This is a design error. A later two-sided sensitivity check is exploratory. The same 73 questions under 500 masks are still 73 questions.

**When should we switch?** Require trusted measurements, a suitable target workload, enough statistical support and a plausible horizon that pays back incremental costs. Keep fixed-look decisions separate from anytime inference. Report credible uncertainty, abstentions, failure modes and opportunity cost. A one-sided quality gain is insufficient if the budget contract fails. A price change typically calls for repricing first.

**How would you reproduce it?** Identify the Git revision, source and dataset hashes, model digests, configuration, seed and metric units. Run strict checks, regrade saved answers, then reproduce paired comparisons in a fresh directory. Compare outputs and retain failed runs. Never describe a previously inspected benchmark as untouched.
