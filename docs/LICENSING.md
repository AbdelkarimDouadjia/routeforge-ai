# Licensing and third-party notices

Reviewed December 12, 2026 for the 0.3 local research release candidate. This is an engineering inventory, not legal advice.

## RouteForge source

RouteForge code, documentation, tests, Studio and derived result files are under the [MIT License](../LICENSE), copyright Abdelkarim Douadjia. The owner chose MIT at v0.1 and it is already published on `main`. No relicensing is proposed. Changing it requires the owner's decision.

## Python dependencies

The pinned set in `requirements-windows-py312.txt` was read from installed package metadata. All are permissive (MIT, BSD-2/3-Clause, Apache-2.0, PSF-2.0, 0BSD, Zlib) except **certifi** and **hypothesis** (MPL-2.0). MPL-2.0 is file-level copyleft. RouteForge uses both unmodified and does not vendor them, so it remains compatible with MIT distribution. No dependency is copied into this repository. `pip-audit` against the pinned set reported no known vulnerabilities on the review date.

## Bundled third-party files

| File | Origin | License |
|---|---|---|
| `dashboard/studio.css` | Compiled with Tailwind CSS | MIT, notice in `dashboard/TAILWIND-LICENSE.txt` |

Studio loads no CDN script, font or stylesheet.

## Datasets

No raw benchmark file is committed. Scripts download them and check SHA-256 against tracked manifests.

| Dataset | Use here | Declared terms | Redistribution in this repo |
|---|---|---|---|
| [ulab-ai/xRouteBench](https://huggingface.co/datasets/ulab-ai/xRouteBench) | Development replay | No license field on the dataset card on the review date. The card asks for citation of LLMRouter (arXiv:2608.06867). | Manifest and aggregate results only |
| [withmartian/routerbench](https://huggingface.co/datasets/withmartian/routerbench) | Development replay | No license field on the dataset card on the review date | Manifest and aggregate results only |
| [AutoBench/router-benchmark-2026-10](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/tree/fd62968b8c7ef21206098c19ac4f8d3db867c044) | Locked external replay | CC BY 4.0 | Derived statistics and eligible prompt IDs, with attribution. No answer text. |

Because xRouteBench and RouterBench declare no license, treat their contents as all rights reserved. Download them from the source under its terms. The repository does not republish their prompts or model responses. Model responses in any of these datasets were produced by third-party providers whose own terms may apply. Scores, costs and IDs are not the same as answer text. This release redistributes only aggregates and IDs.

Required attribution for the external study: AutoBench, *Do LLM Routers Pay for Themselves?*, 2026, CC BY 4.0. Changes: complete-row selection, overlap exclusion, domain split and simulated reporting masks.

Suggested citation for xRouteBench, from its card:

~~~bibtex
@article{feng2026llmrouter,
  title={LLMRouter: Unified Infrastructure for Developing, Evaluating, and Deploying LLM Routers},
  author={Feng, Tao and Yu, Fangxu and Zhang, Haozhen and others},
  journal={arXiv preprint arXiv:2608.06867},
  year={2026}
}
~~~

## Local models

The local demonstration uses Ollama tags `qwen2.5:0.5b` and `qwen2.5:1.5b`. The upstream [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) cards declare Apache-2.0. No weights are committed. Users pull them through Ollama.

## Upstream contribution patch

`docs/contribution/llmrouter_issue210_m3.patch` modifies [LLMRouter](https://github.com/ulab-uiuc/LLMRouter). Submitting it upstream would place the change under that project's license and contribution terms. It has not been submitted.
