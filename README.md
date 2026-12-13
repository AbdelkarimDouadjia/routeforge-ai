# RouteForge AI

**Auditing cost-aware LLM routing under selective feedback, benchmark artifacts, and distribution shift.**

RouteForge AI is a reproducible ML systems and empirical evaluation project asking two practical questions: *when does live feedback justify changing an LLM routing policy?* and *do cost-aware contextual routers hold up under fair tuning, missing-outcome audits, domain shift, and a frozen external test?*

This public repository holds the completed, audited **`v0.3.0` stable local release**: a frozen-by-default FastAPI and SQLite inference service over real local Ollama models, paired with a reproducible Python audit suite for selective-feedback bias, evaluator corruption, and adaptation economics. A follow-up empirical research track (**RouteForge-X**, archived privately to keep this repository focused on the stable release) is summarized below and in [RouteForge-X: Auditing the Limits of Cost-Aware LLM Routing](docs/research/ROUTEFORGE_X_REPORT.md).

> **Scope & honesty:** RouteForge `v0.3.0` is a trusted single-writer local research-engineering service, not a production multi-tenant gateway. Neither `v0.3.0` nor RouteForge-X claims state-of-the-art routing performance, an official RouterArena ranking, algorithmic novelty, or superiority over CARROT or Avengers-Pro.

[v0.3.0 Release & Report](docs/RELEASE.md) · [RouteForge-X Technical Report](docs/research/ROUTEFORGE_X_REPORT.md) · [Local Setup](docs/LOCAL_SETUP.md) · [Three-Minute Demo](docs/DEMO.md) · [Interview Guide](docs/INTERVIEW.md) · [Claims Registry](docs/claims_registry.json) · [Release Checklist](docs/RELEASE_CHECKLIST.md)

---

## Why It Matters

Routers are often evaluated or tuned on user ratings, and users rate only some answers. In a reproducible RouteForge simulation, a challenger with **35% true accuracy appeared to score 84.34%** when 100% of successes and 10% of failures were reported, winning a randomized comparison in **all 200 trials**. Random assignment happens before feedback selection and cannot undo it. RouteForge measures identification bounds, decides when randomized follow-up audits are worth buying, abstains when evidence cannot settle the sign, and keeps serving stable with frozen routing by default.

---

## Architecture (`v0.3.0` Local Service)

~~~mermaid
flowchart LR
  C[Client] -->|API key, idempotency key| A[FastAPI loopback service]
  A --> P[Frozen routing policy<br/>eligibility and tariffs]
  P -->|intended action + propensity| L[(SQLite single-writer ledger<br/>decisions, attempts, holds)]
  P --> E[Executor]
  E -->|attempt 1| M1[Ollama model A]
  E -->|fallback on outage| M2[Ollama model B]
  E -->|usage and responder| L
  F[Delayed feedback] -->|signed decision token| A
  A -->|quality credited to responder| L
  R[Offline research suite] -.->|replay, audits, bounds| S[Studio: archived research]
~~~

Decision, execution, and feedback are separate records; a model-selection probability is never reused as an execution probability. Feedback, budget effects, learner state, random state, and checkpoints commit in one SQLite transaction, and unknown provider charges remain reserved until reconciled. See [architecture](docs/ARCHITECTURE.md) and [settlement](docs/SETTLEMENT.md).

---

## Core Findings (`v0.3.0` Stable Release)

1. **Selective feedback can reverse a comparison.** With 585 of 1,000 outcomes unreported, observed data are compatible with any true challenger rate from 35% to 93.5%. Against a 50% baseline the sign is unidentified without further assumptions ([identification](docs/research/SELECTIVE_FEEDBACK.md)).
2. **Rechecking missing reports cannot catch correlated grader errors.** Randomized follow-up audits recovered the right decision in synthetic tests, but when the verifier shared the original grading error, the monitor favored harm **399 times in 400 trials**; under undetected label inversion it favored a harmful challenger **141 times in 200** ([corruption study](docs/research/M3_STATS.md), [negative findings](docs/research/NEGATIVE_FINDINGS.md)).
3. **A frozen strategy frequently wins after labeling costs.** Across **1,020** cached development replay comparisons on xRouteBench and RouterBench, neither paid feedback-acquisition design beat the strongest frozen control ([adaptation economics](docs/research/ADAPTATION_VALUE.md)).
4. **External AutoBench replay (`198` retained questions, 20 models, CC BY 4.0).** On the domain-split transfer panel (`74` questions), construction-best fixed routing scored `4.6615` at `$0.1469`, while frozen contextual ridge scored `4.7109` at `$0.9962` (~6.8× cost) and greedy online updates scored `4.7771` at `$1.9356` (~13.2× cost). The registered positive usefulness screen proved structurally impossible under its loss-only mask and is documented as a design error ([external study](docs/research/M3_EXTERNAL.md), [independent recalculation](docs/research/M3_REVIEW.md)).
5. **Real local Ollama inference & fallback.** Running 48 live CPU generations on `qwen2.5:0.5b` and `qwen2.5:1.5b` exposed answer-position bias (29/32 matched questions kept the same option letter when choices were reversed). The local service demonstrates a deliberate primary outage, real fallback inference, and post-restart feedback credited to the responder ([local benchmark](docs/LOCAL_BENCHMARK.md)).

---

## Follow-Up Research Closure: RouteForge-X

After releasing `v0.3.0`, a separate three-round empirical audit (**RouteForge-X**, preserved in a private experimental archive) investigated whether a lightweight CPU cost-aware router could outperform strong public routing baselines at $0 paid API spend. Full figures and statistical intervals are in [RouteForge-X: Auditing the Limits of Cost-Aware LLM Routing](docs/research/ROUTEFORGE_X_REPORT.md):

* **RouterArena feasibility:** Zero-spend competitive submission proved infeasible—the official free cache covers the full 8,400-query split for `gpt-4o-mini` only, while all leaderboard leaders rely on paid 2025–2026 model calls. No official RouterArena score is claimed.
* **LLMRouterBench data audit (161,520 raw records):** Audited the 13-model performance-cost setting and identified **1,574** silent API rate-limit failures (`1,251` on `qwen3-235b-a22b-thinking-2507`), **504** graded responses with unlogged `$0` costs (`499` on `gpt-5` HLE), **112** empty responses, **47** zero-usage rows, **304** adaptor-filled absent cells, and a Windows `cp1252` UTF-8 loader bug. Under equal 8 × 61 tuning budgets, CARROT-kNN (`47.5%`) matched or edged RouteForge-X (`44.3%`; 95% CI `[−27, +27]` pt), and a task-family LP using the dataset label reached `62.8%` CostSave.
* **Generalization & prompt sensitivity:** Frozen contextual routing lost to GPT-5 on **7 of 10** unseen datasets due to quality-level and ranking shift (all three pre-registered fixes failed), and harmless prefixes/suffixes flipped **14–24%** of routing choices (vs. `4–9%` for Avengers-Pro).
* **Protected SPROUT external test (`n = 6,637`, 13 models, 6 families):** Frozen before test access and reproduced identically by independent scratch-built code, RouteForge-X beat a validation-fitted non-contextual model mixture by **`+2.94 pt [+2.71, +3.16]`** cost save at **`−0.68 pt [−2.52, +1.25]`** macro accuracy (inside a 3-point noninferiority margin). However, it **tied CARROT-kNN** (`−0.13 pt`, Holm *p* = 0.88), traded accuracy for cost against **Avengers-Pro** (`+1.21 pt` cost, `−1.90 pt` accuracy), **failed to preserve `gpt-4o` accuracy** (`−1.59 pt [−4.41, +1.16]`), and proved sensitive to price tables, near-duplicates, and a trivial `always-gpt-4o-mini` baseline.
* **Decision:** Algorithm search was closed on this evidence. **Few-shot workload calibration** (with full labeling-cost accounting) is documented as untested future work.

---

## Reliability & Verification

| Suite / Scope | Verified Evidence |
|---|---|
| **Stable `v0.3.0` release (this public repo)** | **97/97** automated tests passing locally and in GitHub Actions CI on Ubuntu 24.04 & Windows; **9/9** learner and **4/4** settlement forced-process-exit crash recovery stages; **15/15** strict SHA-256 dataset files from pinned upstream revisions; `verify_m2.py` and full `verify_m3.py --recompute` passed; `pip-audit` reported zero known vulnerabilities. |
| **RouteForge-X research archive (separate private repo)** | **137/137** automated tests (the 97 stable tests plus 40 isolated arena-boundary, LLMRouterBench, SPROUT, and synthetic-reproduction tests), verified locally and archived privately. |

Exact commits, hashes, and CI run links for `v0.3.0` are recorded in [RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).

---

## Quick Install & Reproduce (`v0.3.0`)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). PowerShell commands below (on Linux/macOS omit `-r requirements-windows-py312.txt` and activate `.venv/bin` instead; see [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md)):

~~~powershell
uv venv --python 3.12
uv pip install -r requirements-windows-py312.txt -e ".[dev]"
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PYTHONUTF8 = "1"
python scripts/download_xroutebench.py --strict-manifest
python scripts/download_routerbench.py --strict-manifest
~~~

**Quick verification (97 stable tests + archive checks):**
~~~powershell
python -m pytest --strict-markers -ra
python scripts/verify_m2.py
python scripts/verify_m3.py
~~~

**Full verification (forced-exit crash harnesses + M3 recomputation):**
~~~powershell
python scripts/check_crash_recovery.py
python scripts/check_attempt_crashes.py
python scripts/verify_m3.py --recompute
~~~

**Run the local service or three-minute Ollama demo:**
* Offline dry-run service (frozen loopback default, no paid providers): `routeforge serve` (`--research` opts into learner updates; non-loopback hosts are refused without `--allow-non-loopback`).
* Live local Ollama demo (requires `qwen2.5:0.5b` and `qwen2.5:1.5b` in Ollama): `python scripts/serve_local.py --smoke` runs the deliberate outage, fallback, and post-restart attribution check; `python scripts/serve_local.py` launches the frozen loopback service with [Studio](http://127.0.0.1:8000/studio/) and [API docs](http://127.0.0.1:8000/docs). Follow [docs/DEMO.md](docs/DEMO.md) for the complete 3-minute walkthrough.

---

## Limitations

* Supported boundary: **one trusted writer on loopback** with a fresh SQLite file. Demo API keys are public in source; do not expose the service publicly or use it for paid invoices.
* Automatic policy switching is disabled in serving; no safe-switching guarantee is claimed.
* Evidence comes from synthetic simulations, cached benchmark replay, one locked external replay, a small live CPU benchmark, and the archived RouteForge-X studies—not commercial production traffic.
* Provider invoice authentication, distributed accounting, and multi-tenant production security are out of scope.

---

## Authorship, License & Attribution

Developed by **Abdelkarim Douadjia** with AI coding assistance; problem framing, experimental integrity rules, verification gates, and scientific conclusions (including closing algorithm development on negative evidence) are the author's decisions.

Code and documentation: [MIT](LICENSE). External AutoBench study derived from AutoBench, *Do LLM Routers Pay for Themselves?* (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No raw benchmark datasets or model weights are redistributed; see [docs/LICENSING.md](docs/LICENSING.md).
