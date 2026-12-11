# Questions left open by the evidence

| Question | Discriminating test | Failure interpretation |
|---|---|---|
| Can feedback change enough future decisions to justify buying it? | Compare matched frozen and updating copies with separately metered acquisition, delay and compute. | If only the warm start wins, serve it frozen. |
| Does apparent drift require model updates? | Change only traffic proportions, only prices, then only conditional quality. Include stationary and recurring controls. | If repricing suffices, spend no new quality labels on that change. |
| Are labels reliable after fallback? | Replay primary failure, secondary success, retries and late duplicate ratings. Audit executed identity, path costs and eligibility for estimation. | Missing path probabilities preclude claims about alternative execution policies. |
| Is robustness purchased by ignoring rare users? | Separate benign minority traffic from injected corruption. Compare rejection rates and utility by predeclared group. | Aggregate gains can conceal disproportionate rejection. |
| Is the headroom reproducible? | Repeat independent generations on a fixed sample and group near-duplicates across splits. | One draw per cell cannot settle this question. |

The [source audit](../contribution/PHASE3_STATUS.md) distinguishes already implemented fallback and evaluation work from gaps. No priority claim follows from a search returning no match.
