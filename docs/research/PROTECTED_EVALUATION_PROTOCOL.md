# M2 registered synthetic validation and boundary for external evidence

This is a fixed-design check of an algorithm under known assumptions. It cannot confirm generalization to real LLM workloads. No external holdout outcomes enter this run. Both historical public matrices, both local pilots and the original stress test remain development data.

## Frozen before the registered run

Run `python scripts/m2_selective.py locked` once. The entry point checks the committed script, evaluation module, provenance helper, pinned dependency list and protocol against [the lock](m2_lock.json). It refuses a pre-existing destination. The source and seed define the corpus before generation. Output goes to results/phase3/registered-01. This protects against accidental reuse in this checkout. The operator can bypass local controls. No independent custodian or cryptographic blinding is claimed.

Use 500 independent replications per condition, 2,000 independent pairs each, NumPy default_rng with entropy [1750219, case index, replication] and a separate suffix 71 for adjudication. This gives a worst-case Monte Carlo standard error of 2.24 percentage points. Two uniform [.25,.75] difficulties per pair, fair assignment within pair, independent Bernoulli scores. The four named tests are:

1. Selective harm. Challenger −.15, all successes and 10% of failures reported.
2. Random gain. Challenger +.15 with 25% random initial reporting.
3. Equal value. Baseline 90% and challenger 20% initial reporting.
4. Adjudication failure. As in selective harm but missing failures never answer a second request.

Other than case 3 the baseline always reports. Sample at most 500 incomplete pairs uniformly without replacement, pay $0.0002 per request even on failure. No targeted substitutions. Evaluate the signed quality difference, hurdle zero, once at the deadline. The comparator is retaining baseline. Record the observed-only contrast and oracle observation-weighted diagnostic where supported. No economic promotion hypothesis. No tuning on this run.

Allocate .05 across four comparisons per replicate and then equally to audit sampling and intrinsic pair variation. Primary safety screen requires the upper exact binomial confidence limit for favoring a harmful or equal challenger to be below .05 in each of cases 1, 3 and 4. Use simultaneous one-sided Clopper-Pearson limits with .05/4 tail probability for these three screens and the usefulness screen. Require a lower limit above .5 on favoring the beneficial challenger in case 2, a minimal majority-usefulness test against perpetual abstention. Report coverage, both decision directions, all abstentions, requests, nonresponse and width. A failed screen remains a failure. No optional stopping, rerun or substitution. Monte Carlo thresholds do not certify an operational error rate.

## External gate remains closed

Before a separate real evaluation, require an independently held licensed response matrix, complete tariff and grading metadata, disjoint task families, exact normalized checks and preregistered near-duplicate screening against all development prompts. A custodian should return only overlap counts before locking independent task clusters, code, evaluator, model digests, inclusion criteria, fixed budgets, comparison family, quality margin and prices. Require simultaneous positive lower bounds on net value versus each frozen control and no unacceptable quality loss. No tolerance for a loss can be picked from results. If stakeholder margins, effective sample size or licensing are absent, do not open outcomes. Tuning after release requires new data.
