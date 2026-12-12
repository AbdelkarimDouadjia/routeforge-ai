# How much were the labels worth?

**Decision.** Keep a strong frozen router active. Updating registry prices and filtering unavailable models require no quality labels. Reserve learning experiments for plausible changes in relative quality with enough future traffic to repay measurement and exploration. No change here enables switching.

## Two comparisons on reused development matrices

[Main replay](../../results/phase3/value-02/result.json) uses the split-42 benchmark streams and frozen predictions from P3-01. The first 20% is an unlabeled pool. Sample 0, 1, 5, 10, 25, 50 or 100% of that pool uniformly, prioritizing disagreements with random fillers, or drawing half uniformly before prioritization. On sampled rows toss a fair coin between PriceAwareFixed and frozen offline SGA. The pilot sees only delivered selected outcomes. On disagreements compare the two observed mean utilities once. Switch from PriceAwareFixed to SGA for the remaining 80% only if both arms are observed and SGA leads. This deliberately simple empirical rule lacks a safety guarantee. It tests buying information for one switch, without refitting parameters. A batch pool and complete return in the primary comparison are optimistic.

Each row scores .8 times benchmark quality minus .2 times execution dollars divided by the warm cost p95. Subtract .2 times total requested-label fees divided by stream length and the same scale. The 80/20 tradeoff preserves the prior benchmark objective. It is not a measured willingness to pay. Count each probe's execution once, no extra counterfactual inference. The change from PriceAwareFixed equals prefix execution effect plus suffix switch effect less fees. Simulated fees are $0, $0.0002, $0.001 and $0.005 per request including nonresponse. Storage, training, local power and operational risk lack defensible dollar rates. This is partial net utility. Compare within each dataset only.

Seeds 91–95 permute within blocks or across all rows. These are five correlated views of the same examples. No population significance test is implied. At 25% of the prefix, interleaved, immediate return, $0.0002 per request, the following are means.

| Matrix and method | Requests | Delivered disagreements | Prefix effect | Suffix effect | Execution USD | Net utility |
|---|---:|---:|---:|---:|---:|---:|
| xRouteBench uniform |221|112.4|−.001247|0|.360539|.341415|
| mixed |221|168|−.001814|0|.361504|.340848|
| targeted |221|221|−.002390|0|.362155|.340272|
| RouterBench uniform |198|39|+.001144|+.036625|8.011684|.492977|
| mixed |198|121.4|+.002983|+.036625|8.058834|.494817|
| targeted |198|184.8|+.004730|+.036625|8.094012|.496563|

All five trials retained on xRouteBench and switched on RouterBench for every method here. The apparent acquisition advantage comes entirely from who served the probes. The full factorial at this budget also includes 50-step delay and 50% independent return. Halving return alone reduced uniform means to .335769 and .485581. Delay alone left these full-return means unchanged. Small samples and order matter. In blocks even full-return xRouteBench switched in 3, 2 and 3 of five trials respectively.

## Matched exploration isolates the information effect

[Follow-up](../../results/phase3/information-01/result.json) was designed after seeing that confound. Hold fixed a fair randomized assignment on **every** prefix row, even at zero purchases. Vary only which labels become visible. At equal purchase count only the suffix can change. Zero purchases here still incur exploration, so use the static controls for a no-exploration comparison.

| Interleaved net at $0.0002 | Uniform | Mixed | Targeted |
|---|---:|---:|---:|
| xRouteBench 1% |.336691|.336691|.341816|
| xRouteBench 25% |.338579|.338579|.338579|
| RouterBench 1% |.467820|.482344|.489745|
| RouterBench 5% |.496904|.496904|.496904|
| RouterBench 25% |.496563|.496563|.496563|

At 1% on interleaved RouterBench the switch counts were 1, 3 and 4 of five. From 5% up all switched in both orderings. Additional fees simply reduce net utility there. On blocked xRouteBench at 1%, uniform led targeting .338427 to .331708. Disagreement sampling can save labels when choices differ, but cannot ensure the prefix represents the suffix.

| Static control | xRouteBench | RouterBench |
|---|---:|---:|
| HonestBestFixed |.340651|.464306|
| PriceAwareFixed |.346037|.455635|
| Frozen SGA |.311999|.501569|
| Frozen LightGBM |.280101|.501073|

Even retrospectively selecting the best positive-budget immediate full-return mean over methods, rates and orders in the main replay gives .345773 and .497485 at $0.0002, or .345910 and .498341 with free labels. Neither design beat the respective static leader. Identifying that leader ahead of time is itself a problem. The earlier P3-02 RouterBench full-feedback result of .529767 at $0.0002 fell to .495524 at $0.001. That separate parameter-learning pilot is historical evidence of price sensitivity. These switches do not reproduce it.

## Operating rule and limits

For a fixed future horizon require a credible lower bound on cumulative benefit over the best available incumbent to exceed incremental acquisition, execution, update and operating costs in compatible units. If exploration already enters measured utility, do not subtract it again. The registered audit bounds a **quality** contrast and cannot certify this economic inequality. Availability changes call for eligibility checks and fallback. Price changes call for repricing. Specialization can justify offline contextual fitting. A new model or sustained residual shift warrants representative shadow measurement before recalibration or retraining. On unreliable labels, unsupported traffic or short horizons retain the incumbent. No automatic drift detector, periodic update comparison, causal fallback gain or universal break-even threshold was validated.

Run python scripts/verify_m2.py for checks. Each result directory contains a manifest with the command, hashes and environment. Use new output directories for further exploration.
