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
