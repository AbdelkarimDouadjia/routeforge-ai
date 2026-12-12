# Matched local inference pilot

The pilot asks whether deterministic feedback changes future decisions on five
known task interfaces. It separates the **live** answer matrix from the
**offline** router comparison. No generated code is executed. No remote model
service, API keys, new weights or third-party evaluation services are required.

## Pilot result

The [live trace](../results/v0.3/local/pilot/answers.jsonl) contains 120
completed responses with no transport failures. The [report](../results/v0.3/local/pilot/report.json)
uses the task and model definitions in the [manifest](../results/v0.3/local/pilot/manifest.json).

| Qwen2.5 | Exact passes | Length stops | Median first content | Median end-to-end | Decode tokens/s |
|---|---:|---:|---:|---:|---:|
| 0.5B | 7/60 | 34 | 3.28 s | 4.63 s | 13.51 |
| 1.5B | 12/60 | 19 | 2.86 s | 4.17 s | 8.46 |

Eighteen of nineteen passes came from French time arithmetic. The remaining
pass came from Arabic ID selection. The short output cap and strict format
requirements left little room for routing gains. On the 40 evaluation prompts,
even selecting a correct answer whenever either model passed would yield 8/40.
The fixed 0.5B scored 5/40. Fixed 1.5B, frozen and online each scored 7/40.
Online feedback changed 14 selections relative to frozen, with zero changes in
per-prompt correctness. This pilot provides no evidence of improved accuracy
from continued learning. A future benchmark should predefine separate
format and content scores and allow sufficient completion space before collection.

## Reproduce

Use Python 3.12 from the repository root. Start a local Ollama daemon with
`qwen2.5:0.5b` and `qwen2.5:1.5b` already installed. Check `ollama list` and
compare full model digests against the pilot manifest. The collector uses only
the loopback API, never pulls models and refuses to reuse an output folder.

```powershell
python scripts/phase3_local.py results/v0.3/local/replicate-01
python -m pytest tests/test_phase3_local.py
```

For offline replay copy just `manifest.json` and `answers.jsonl` into a fresh
folder and pass its path with `--replay`. Replaying rejects missing or duplicate
cells and inconsistent grades. The timing of Python decisions will vary.
Collection began on the Phase 2 parent with uncommitted script bytes recorded
by SHA256 in the manifest. Commit `60eee10` preserves that collector (LF).
The replay was added separately while collection ran.

## Runtime and model choice

This host has an i7-8550U, about 24 GiB RAM and an MX130 with 2 GiB VRAM.
Only about 3 GiB of RAM was free during initial inspection. Use two CPU threads,
one request at a time, 1,024 context tokens and a 24-token completion cap.
The installed quantized GGUF pair permits a size comparison within a family.
The upstream [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
Instruct cards list Apache 2.0. No weights are redistributed. Different model
families, larger models, long contexts and GPU deployments remain untested.

## Protocol and interpretation

* The deterministic shuffle contains 12 variants each of inventory arithmetic,
  Python range tracing, invoice extraction, French train times and Arabic ID
  selection. Every model receives the same 60 prompts with temperature zero
  and seed 41. Exact trimmed strings are required. JSON must contain exactly
  the two expected integer keys and values, in either order. Duplicate keys,
  booleans, prose wrappers and Markdown fences fail. A correct number inside
  an explanation can therefore score zero. This measures instruction compliance
  under a short budget as well as reasoning.
* First-token time starts at request dispatch and ends on the first nonempty
  streamed content. Client latency includes model loading. Decode throughput
  uses the ratio of summed generated tokens to summed Ollama evaluation seconds.
  The first case records Ollama's resident size and VRAM bytes, not peak memory.
  Model batches run sequentially under other system load. Latency differences
  cannot isolate model speed. No monetary cost or energy is inferred.
* In each group, alternate arms on four calibration cases. Compare policies on
  the same remaining eight cases per group. Frozen and online policies choose
  the highest Beta(1,1) posterior mean of exact success, breaking ties in model
  order. Only the online policy updates from its selected answer after each
  subsequent decision. Both fixed-model controls use the same evaluation cases.
  The 20 common calibration calls are excluded from suffix totals. This grants
  no calibration-cost credit to the fixed models.
* Decision time covers the in-process selection logic alone. Summed observed
  latency reuses the matched measurements without simulating model swapping.
  Errors receive zero and remain in the denominator. Fallback is disabled to
  keep provider outcomes separate. This does not test the live API or SGA.
* These variants share five templates and known group metadata. They are
  exploratory and unsuitable for independent significance claims or production
  promotion. Use unseen templates, counterbalanced model order, repeated runs
  and separately metered verifier costs before drawing deployment conclusions.

## Milestone 2 · Regrading and diagnostic design

I regraded the original 120 cells with the archived verifier. The recomputed report matched apart from Python decision timers. It contains **60 distinct prompt strings across five templates**, with one response per model per prompt, no repetitions. Both model digests match the newer collection. Only four of 40 evaluation prompts had different correctness between models. The smaller model alone passed one and the larger alone passed three. Even perfect hindsight could improve on fixed 1.5B by only one success, or 2.5 percentage points. As a sensitivity calculation, a two-sided exact sign test on four discordant binary pairs cannot achieve p below 0.125 even with unanimous wins, assuming independent exchangeable signs. These template variants do not establish that independence. The tie between learned policies says little about performance on other workloads.

### Why change the task interface?

The previous 53 length stops confounded following the format with solving the underlying problem. The [new diagnostic](../scripts/m2_local.py) limits the response to a JSON string containing A or B and includes Python semantics, math, French classification and Arabic extraction. Exact JSON decoding and checking the option key replace answer matching by substring. No generated code is executed. All tasks, correct options and displayed labels were committed at 1346ccc before collection. Each of four groups has four A and four B keys. Both models see all 32 questions once. The smaller model runs first on the first half, the larger first on the second. There are no repeated generations. Seed 413 is used for task and label shuffling and inference. Generation uses temperature 0, 12 tokens, a 1,024-token context, two CPU threads and GPU offload disabled.

The machine remained an i7-8550U with eight logical threads, about 24 GiB RAM and an MX130 with 2 GiB VRAM. A few minutes of CPU inference at the previous pilot’s median 4–5 seconds per call permitted about 64 calls. Eight items per group balance the answer key and allow a first observation from each arm before six later decisions. Even for 32 independent Bernoulli questions the worst-case standard error of one model’s accuracy would be 8.8 percentage points. On the 24-question evaluation subset it would be 10.2 points. This is sized to diagnose gross response collapse and attainable headroom. It cannot resolve modest adaptation gains. Shared tasks and template effects make those illustrative precision calculations optimistic.

The evaluator collects the full matrix. The router sees the current group, chooses an arm and can get only the selected grade through a callback. Two initial cases per group alternate arms. Compare both fixed models with frozen and online Beta(1,1) greedy policies on the remaining 24 decisions. Ties resolve to the smaller model. Only online incorporates later grades. This replay rule was coded separately while collection ran and is exploratory. The fixed policies share the evaluation subset but do not require paid calibration. No learning or observation decision can read the hidden option key. Latencies are observed client times under other concurrent work. Resident sizes are Ollama snapshots at the start of each batch. No peak-memory, energy or monetary inference is implied.

### Reproduce the diagnostic

Follow the [setup checks](LOCAL_SETUP.md), use the same local model digests and run from the project root. Only the Python standard library is needed for collection and analysis. The collector refuses an existing output directory. To regrade without inference, copy only the manifest and answer log into a fresh directory, pass its path and add `--replay`. Model generation need not be bit-identical across machines.

~~~powershell
python scripts/m2_local.py results/phase3/local/choices-02
python -m pytest --strict-markers -ra tests/test_m2_local.py tests/test_phase3_local.py
~~~

The collection command for choices-01 used `python -c "from scripts.m2_local import collect,Path; collect(Path('results/phase3/local/choices-01'))"` followed by a separate `python scripts/m2_local.py results/phase3/local/choices-01 --replay`. The working tree contained unrelated ongoing edits. The [manifest](../results/phase3/local/choices-01/manifest.json) records the source revision, collector and transport hashes with LF normalization, full model digests, configuration hash and Ollama version. The [analysis](../results/phase3/local/choices-01/report.json) records hashes of the evaluator, canonical manifest and [answers](../results/phase3/local/choices-01/answers.jsonl).

### What happened

All 64 responses passed JSON format validation, with zero length stops or transport errors. Yet the models favored B on 59/64 calls even though B was correct on exactly half. That imbalance could reflect prompt wording, decoding constraints or model tendencies. No intervention here isolates which explanation holds. A mirrored-option experiment using the identical questions and a second decoding interface would test this. The collector does not repeat generations. The old and new tasks differ in both interface and content, so their absolute accuracies cannot quantify an improvement from the format change alone.

| Qwen2.5 | Correct | Times choosing B | Median first content | Median end-to-end | Decode tokens/s | Sampled resident bytes |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 15/32 | 29 | 2.30 s | 2.91 s | 12.49 | 404,442,624 |
| 1.5B | 18/32 | 30 | 4.59 s | 5.16 s | 7.37 | 1,009,457,664 |

Both batches of each model reported zero VRAM bytes at the sample times. The 64 measured client durations sum to about 293.4 seconds. The counterbalanced runs used the same two locally installed model digests as the earlier 120-response pilot and Ollama 0.17.7. Collector source hashes matched commit 1346ccc. The separate replay implementation is recorded in 26c0393. Reanalysis reproduced the saved report exactly.

On 24 evaluation cases the smaller fixed model passed 12. The larger, frozen and online policies each passed 13. A diagnostic constant-B classifier also passed 13. Only three prompts had different correctness across models. A hindsight chooser could reach 14. One online selection differed from frozen without changing correctness. Charging for online feedback cannot improve the measured accuracy comparison on this trace. The result is too small and option-sensitive to identify a general adaptation effect. Treat these examples as development data.

## Milestone 3 · Reversing the options reversed the apparent winner

[Live responses](../results/phase3/m3-local-01/answers.jsonl) · [Settings and task keys](../results/phase3/m3-local-01/manifest.json) · [Independent regrade](../results/phase3/m3-local-01/report.json)

**Development diagnostic.** Qwen2.5 1.5B led on the original order of 16 selected questions. The 0.5B model led after reversing their options. The correct answer text stayed fixed. Both models heavily favored the second position. The result gives little reason to train an online router on this interface.

The [collector](../scripts/m3_local.py) at 08af82f selected two A-key and two B-key questions from each of four M2 groups using seed 8029, independently of model outcomes. It swapped the option texts, reversed the keys and kept the original prompt stem and JSON string constraints. This uses the archived first order and a new second order. The machines, model digests, Ollama version, temperature, sampling seed, output schema and token limits matched. Order is confounded with collection session, cache state and batch position. No unchanged same-session control isolates run variability. This diagnoses positional sensitivity in the tested interface. It cannot distinguish prompt bias from grammar constraints or model behavior.

Eight additional prompts required a JSON integer without supplied answer choices. They cover arithmetic, Python output, French and Arabic extraction or reasoning. The [evaluator](../scripts/m3_local_score.py) checks strict integer type and exact value, rejects booleans and trailing text, and treats incomplete responses as failures. No generated code is run. The two models received the same 24 prompts in separate batches. This produced **48 new generations**, including 32 calls on previously studied questions. Only eight new underlying questions were introduced. The 16 pairs per model resolve a gross effect within a few minutes on this CPU. At worst a binomial standard error would be 12.5 points for 16 independent questions and 17.7 points for eight. Shared topics and template effects make those illustrative figures optimistic. No significance, equivalence or protected evaluation claim follows.

| Correct grades | 0.5B | 1.5B | Hindsight oracle |
|---|---:|---:|---:|
| Original subset, out of 16 | 7 | 10 | 10 |
| Reversed subset, out of 16 | 10 | 8 | 10 |
| Correct in both orders, out of 16 | 1 | 2 | 3 |
| Both orders scored, same model per question, out of 32 | 17 | 18 | 19 |
| Numeric controls, out of 8 | 3 | 5 | 5 |

The oracle knows outcomes and is unavailable at decision time. Among 32 model-question pairs, **29 kept the same letter** and thereby selected different answer content. The small model moved B to B 14 times, A to A once and B to A once. The larger moved B to B 14 times and A to B twice. The original full 32-question regrade confirmed 29 and 30 B predictions, respectively. Reconstructing the calibration and subsequent selected-action updates independently matched every historical online and frozen decision and both 13/24 scores. Only one extra success was available with perfect selection on that suffix. The two option permutations are dependent. Treating them as separate routing opportunities can reward matching position artifacts. On numeric controls there were three tied successes, three tied failures and two wins for the larger model. A router could not beat that fixed model on numeric accuracy even with hindsight. This small, same-family portfolio does not justify another live adaptation run or a general conclusion against contextual routing.

The machine reported i7-8550U, 23.9 GiB RAM and an MX130 with 2 GiB VRAM. Ollama 0.17.7 reported GGUF Q4_K_M and Apache 2.0 for both local tags, consistent with the [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) cards. The comparison preserves model identity for the reversal. A much larger unrelated installed model was excluded from this CPU time budget. No model was downloaded or redistributed. Training overlap with these prompts is unknown. Settings used two CPU threads, no GPU offload, context 1,024 and a 12-token cap. All 48 calls yielded valid answers. Total client times summed to 160.8 seconds. Decode rate divides output tokens by total evaluation time. Resident bytes are Ollama samples every eight calls, with zero reported VRAM. They exclude other host memory. No power or monetary efficiency is inferred from these measurements.

| Model | Median first content | Median latency | Decode tokens/s | Sampled bytes |
|---|---:|---:|---:|---:|
| 0.5B | 1.34 s | 1.74 s | 20.15 | 404,442,624 |
| 1.5B | 4.14 s | 4.65 s | 8.63 | 1,009,457,664 |

After [setup and strict checks](LOCAL_SETUP.md), use the first command to regrade the archive without a daemon. The second and third commands require the two installed models on loopback and an unused directory. The report records normalized text hashes. New generation timing and content may vary.

~~~powershell
python scripts/m3_local_score.py results/phase3/m3-local-01
python scripts/m3_local.py results/phase3/m3-local-02
python scripts/m3_local_score.py results/phase3/m3-local-02 --save
~~~
