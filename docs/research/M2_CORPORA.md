# External candidates for an independent study

Historical M2 gate. The [M3 external panel](M3_EXTERNAL.md) is a separate finite measurement study. Independent deployment validation remains outstanding.

Metadata review on December 12, 2026. The review used public repository metadata, licenses, dataset cards and file inventories. No evaluation rows, answer files, result arrays or holdout scores were opened. A named public archive alone provides neither access control nor a guarantee that a task is new.

## First candidate for independent custody

The [authors' repository](https://github.com/ynulihao/LLMRouterBench#data-download) points to [NPULH/LLMRouterBench at b95870f](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/b95870f9e60c589e82f7972c91ffa8de9ca89f85). The Hugging Face API reports an ungated 1,283,503,080-byte bench-release.tar.gz with LFS SHA-256 b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1. This is the publisher's expected digest. We did not download the archive or recompute it.

[The owner confirmed academic research and reproduction use in August](https://github.com/ynulihao/LLMRouterBench/issues/5#issuecomment-5424501508). The [November license update](https://github.com/ynulihao/LLMRouterBench/commit/811df08b1b37646064eeb8cb6acfd498bf99885a) and the [pinned archive license](https://huggingface.co/datasets/NPULH/LLMRouterBench/blob/b95870f9e60c589e82f7972c91ffa8de9ca89f85/LICENSE) specify MIT for original data and code to the extent of the contributors' rights. Underlying material remains subject to other licenses. Require a family-specific rights inventory. Do not redistribute raw outputs by default. The release describes standardized JSON results. Complete coverage of specific arms, token accounting and grading comparability remain unverified.

## Other candidates screened

| Source and metadata revision | Evidence | Consequence |
|---|---|---|
| [RouteWorks/RouterArena](https://huggingface.co/datasets/RouteWorks/RouterArena/tree/a4a062ce3313b56bb09c042e1bc37b61d34e3bd8) | The card lists 8,400 full, 809 subset and 420 robustness examples. Question, answer, difficulty and domain fields appear in the schema. No candidate-model matrix or data license is declared there. [Code](https://github.com/RouteWorks/RouterArena) has Apache-2.0 metadata. | A possible prompt source after rights review. Requires new executions. Keep related variants together and avoid adding split sizes as independent counts. |
| [TwinRouterBench mirror](https://huggingface.co/datasets/Amorph/TwinRouterBench/tree/c2907f006455d9d3b4bf69472a527536c7baa195) | Apache-2.0 card, question bank, manifest and one Parquet file. [Upstream](https://github.com/CommonstackAI/TwinRouterBench) distinguishes static prefixes and live trajectories. | Verify mirror provenance and upstream task rights. Tier predictions cannot recover episode utility for alternative actions. |
| [R2-Bench derivative](https://huggingface.co/datasets/JiaqiXue/R2-Bench-RouterArena/blob/3c3e133d6061bb391a8a8086c3d780bd22929fb6/LICENSE_NOTE.md) | 113 files including budget sweeps. License note passes responsibility for component terms to users. | Exclude precomputed sweeps and avoid sharing families with RouterArena. |
| [PACE derivative](https://huggingface.co/datasets/Newbeing/PACE-LLMRouterBench/tree/274ce7b1466eee99e239ea948e3e6bf1d39ef468) | MIT card, ID/OOD arrays, embeddings, baselines and performance CSVs. | Derivative of the first candidate. Do not count as a second independent corpus. Avoid loading untrusted serialized objects. |

## Gate before any external run

1. A separate custodian retrieves the pinned bytes, verifies the digest and isolates extraction. Inventory provenance, terms, evaluator version, missing or failed cells, measured usage, candidate revisions and repeated draws. Keep answers and reward columns sealed.
2. On prompt text alone, compare Unicode-normalized, case-folded and whitespace-folded hashes against both public development sets and both local pilots. Group by original task source, parent episode and template. Use character-shingle candidate search followed by blinded review for translations, reformats and near matches. Precommit thresholds, exclusion logic and a minimum number of independent groups before the scan. Drop an entire linked group when overlap occurs.
3. Return only eligibility counts and hashes. Freeze eligible arms, common pricing units, adaptation information sets, hypotheses, error allocation and missing-data rules before release. If coverage cannot support the chosen design, abstain. No exact or approximate overlap result exists yet.

The [registered simulation](PROTECTED_EVALUATION_PROTOCOL.md) answers a separate mechanism question. It provides no external workload confirmation.
