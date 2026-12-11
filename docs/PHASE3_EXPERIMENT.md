# P3-01 · Is it worth buying feedback on disagreements?

This is **development replay**. Earlier iterations repeatedly examined these corpora. Neither reshuffling nor holding back their existing test rows restores independence. No claim here concerns live billing, production safety or an untouched test.

## Findings

The finite pilot **never beat the strongest frozen mean** for either weighting or order type. The strongest comparator here is identified after replay, so this observation does not establish that one fixed policy would win across unknown workloads. The first three static columns reproduce all 24 corresponding Phase 2 CSV entries to six decimals across both orderings. LightGBM was added for this comparison.

| Stream and weights (quality, cost) | HonestBestFixed | PriceAwareFixed | Frozen SGA | Frozen LightGBM | Pilot blocks | Pilot interleaved |
|---|---:|---:|---:|---:|---:|---:|
| xRouteBench (0.8, 0.2) | 0.340651 | 0.346037 | 0.311999 | 0.280101 | 0.318678 | 0.341707 |
| xRouteBench (1, 0) | 0.483094 | 0.483094 | 0.500717 | 0.455884 | 0.487129 | 0.495455 |
| RouterBench (0.8, 0.2) | 0.464306 | 0.455635 | 0.501569 | 0.501073 | 0.498909 | 0.497042 |
| RouterBench (1, 0) | 0.759118 | 0.759118 | 0.759118 | 0.749811 | 0.759118 | 0.759118 |

Entries are mean utility before label fees. The first stream has 4,418 requests and the second has 3,970. Below, ranges describe sensitivity across five orders per mode. They are not confidence intervals.

| Pilot condition | Switches out of 5 | Mean labels | Utility difference from PriceAwareFixed, min to max | Mean net utility at $0.0002 per label |
|---|---:|---:|---:|---:|
| xRouteBench cost-aware, blocks | 4 | 352.8 | −0.03536 to −0.00062 | 0.313291 |
| xRouteBench cost-aware, interleaved | 0 | 458.0 | −0.00679 to −0.00304 | 0.334714 |
| xRouteBench quality, blocks | 1 | 631.8 | −0.00108 to +0.01458 | 0.487129 |
| xRouteBench quality, interleaved | 4 | 630.8 | +0.00053 to +0.01615 | 0.495455 |
| RouterBench cost-aware, blocks | 5 | 290.6 | +0.04264 to +0.04452 | 0.498283 |
| RouterBench cost-aware, interleaved | 5 | 185.6 | +0.03994 to +0.04339 | 0.496641 |
| RouterBench quality, both orders | 0 | 0 | 0 to 0 | 0.759118 |

On xRouteBench, the blocked pilot ends before the first domain change. Four of five cost-aware pilots switched to the contextual model, which lost across the full workload. Interleaving prevented those switches but still incurred probe losses. On RouterBench the cost-aware pilot selected the better frozen policy every time. Its execution cost exceeded PriceAwareFixed by about $0.88 per blocked stream and $0.87 per interleaved stream before feedback. The utility improvement came from quality. Both cost-aware pilots spent more than PriceAwareFixed on average, even with free feedback.

For quality-only xRouteBench, pooled execution savings divided by labels imply cash break-even fees near $0.00042 (blocks) and $0.00140 (interleaved) versus PriceAwareFixed. Frozen SGA already achieved better mean quality with no online labels. The RouterBench quality policies agreed throughout, so probing offered no information. A useful next test would compare a pilot stratified by observable context against the same frozen controls on new workloads.

## Reproduce from the repository root

After both strict dataset downloads, activate the project environment and run the following in PowerShell. Use a clean checkout for each replication. The runner replaces its own two JSON summaries. Preserve earlier runs separately.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/phase3_baselines.py results/v0.3/replication-01
python -m pytest tests/test_phase3_baselines.py
```

See [xRouteBench](../results/v0.3/baselines/xroutebench.json) and [RouterBench](../results/v0.3/baselines/routerbench.json) for model IDs, split settings, stream sizes, manifest and source hashes, package versions, machine details and per-order results. The run started on a dirty checkout at 60eee10. The runner was committed as b48665f. Hashes cover the runner, data, features, registry, two fitted-policy modules and historical comparison CSVs. They do not cover every transitive import. The historical CSVs supply comparison values only. Replayed actions never read them. Verify the pinned RouterBench digest before loading its pickle and use only a trusted source.

## Independent checks

For each historical stream, use the validation means to maximize quality weighted by α minus cost weighted by β and divided by the warm-training 95th percentile cost. HonestBestFixed uses validation costs. PriceAwareFixed uses prompt characters divided by 3.6 with a minimum of one token, warm mean output tokens and registry prices. Both rules are reimplemented directly as matrix operations. Frozen SGA reuses its fitted quality and cost predictor without exploration, guard or online updates. Frozen LightGBM uses the project's batch predictor with seed 42. The oracle sees outcomes and cannot be deployed.

All deterministic policies see the same rows, so ordering has no effect on their aggregate utility. We compare one exhaustive pass to each published five-order mean. We reuse loaders, model fits and feature code, so these checks cannot detect every shared error. The adaptive SGA and Meta numbers in the historical fields come from the original CSVs. They are **not fresh adaptive runs**.

The primary cost convention matches Phase 2's replay using token counts and registry prices. RouterBench reconstructs token counts with clipping, which changes some costs. The JSON also reports the separate dataset cost column. Its placeholder latency is excluded. xRouteBench latency is recorded benchmark latency. Neither measures this machine's serving latency.

## Pilot design

Start with PriceAwareFixed and challenge it with frozen SGA. For the first 20% of requests, flip a fair coin only where they disagree. Purchase a label for the executed model on each disagreement. Freeze the empirical winner for the rest of the stream, retaining the incumbent on ties or missing arms. An additional full-stream randomized arm estimates the expense and performance of continuing probes without deploying a winner. It is an exploration control. Each order starts again with empty evidence. We reshuffle the seed-42 stream within blocks or globally for seeds 42–46. These are fresh permutations of the same rows, not identical orders to Phase 2.

The pilot tests whether early feedback can select an existing policy. It does not update model parameters. Comparing it to PriceAwareFixed measures the combined effect of exploration and selection. The sum of utility differences on probes isolates the former. A global winner can fail under a later domain shift. The rule has no confidence threshold and no deployment authority.

Fees of $0, $0.0002, $0.001 and $0.005 per label are sensitivity assumptions. Total replay expense includes execution on all rows, including probes, plus fees. The utility adjustment charges fees once at the same marginal price as execution. At β = 0 fees affect only cash. Cash break-even per label is savings versus PriceAwareFixed divided by labels purchased. Negative savings preclude break-even for any nonnegative fee. Shared warm data is treated as sunk. The warm training matrix cost is shown separately. Compute, storage, retries, provider failures and human review overhead are unmeasured, so positive savings would be an upper bound before those expenses.

## Future confirmation

Before any independent run, a separate custodian should seal an eligible corpus outside the development checkout and record license, model and evaluator versions, timestamp, hashes, missing cells and task-family boundaries. Reject shared families and exact or near-duplicate prompts across all development corpora. Freeze normalization, similarity thresholds and exclusions before opening outcomes. Reject incomplete paired rows according to the sealed rules. Freeze the code tree, dependency lock, data manifest, order seeds, pricing, fee, sample size, accepted quality loss and analysis in a reviewed commit. Restrict results access until a single run finishes. Publish null and negative comparisons too. Any retuning requires another corpus.

Suggested primary test for that future registration is paired net utility at (0.8, 0.2) with a $0.0002 label fee against **each** prespecified static policy. Require a positive simultaneous lower bound across comparisons and a prespecified quality floor. Use independent deployment streams as sampling units and rerun the entire sequential policy within each unit. Do not bootstrap individual adaptive decisions or treat shuffles as independent workloads. If independent streams are insufficient, keep the result descriptive. No protected corpus or final registration is asserted here.
