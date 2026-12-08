# RouteForge AI — Competitive Intelligence Report

**Date**: 2026-12-08  
**Evidence Legend**:
- **Verified in code**: Directly inspected in repository source files via GitHub API / clone.
- **Independently reproduced**: Executed and numerically verified on local data.
- **Documented**: Explicitly described in official README, release notes, or docs.
- **Claimed experimentally**: Reported in paper or PR without independent reproduction here.
- **In progress**: Open PR / active epic.
- **Not found**: Searched in repo/docs and not located (not claimed absent from private forks).
- **Unknown**: Commercial/closed-source component or unverified.

---

## 1. Master Competitive Matrix

| Project (Stars, License, Last Push) | Main Use Case | Routing Mechanism | Offline / Online Learning | Bandit / Delayed / Missing Feedback | Drift Adaptation & Safe Fallback | Cost / Budget / Latency | Uncertainty & Abstention | Production & Security | RouteForge Decision |
|---|---|---|---|---|---|---|---|---|---|
| **ulab-uiuc/LLMRouter** (3,109★, MIT, 2026-12-02) | Research library (16+ routers) + `xRouteBench` | kNN, MLP, MF, SVM, Elo, RouterDC, GraphRouter (*Verified in code*) | Offline (*Verified*); incremental online PR #208 (*In progress*) | Full-info only in PR #209; bandit/delayed/missing *Not found* | PR #209 drift eval (*In progress*); adaptive routers trail fixed baseline (*Claimed experimentally*) | Composite reward `α·perf - β·cost` (*Verified in code*) | *Not found* in standard routers | Research CLI; fallback (#164), concurrency (#163) open | **Primary baseline & upstream PR target**; reuse `xRouteBench` dataset |
| **vllm-project/semantic-router** (6,653★, Apache-2.0, 2026-12-07) | Production programmable decision layer (v0.5 Ariadne) | System One Decision Models (`d3`, `Vela`), signal rules, Router Replay (*Documented / Verified*) | Offline decision-model training; Recipe Learning (#5354) (*In progress*) | Authenticated outcome ingestion (#1452 closed/fixed); delayed/censored replay in closed PR #3503 | Decision-drift reset (#5499 open); safe exploration (#2338) | Cost accounting, prefix-cache & KV-tier awareness (*Verified*) | Signal probability cutoffs & escalation (*Documented*) | Strong: auth, principal rate-limits, idempotency keys (#1452) | **Upstream contribution target** (decision-level eval harness for Epic #2333) |
| **ynulihao/LLMRouterBench** (140★, MIT/NOASSERTION, 2026-11-02) | 400K-instance benchmark (33 models, 21 datasets) | 10 baseline adapters (EmbedLLM, GraphRouter, Avengers, etc.) (*Verified*) | Offline only (*Verified*) | *Not found* (static matrix) | *Not found* | Perf-only & Perf-Cost settings + latency (*Documented*) | *Not found* | Benchmark framework only | **Reference benchmark & literature baseline** |
| **LAMDA-Model-Reuse/SaveRouter** (26★, MIT, 2026-10-14) | Supervision-economical offline routing (`arXiv:2609.37402`) | Sparse active acquisition + hierarchical group-model prior + residual predictor (*Claimed experimentally*) | Offline active acquisition (*Documented*) | Sparse offline matrix acquisition; online delayed bandit *Not found* | *Not found* | SA-BEP & SA-CR supervision-amortized economics (*Documented*) | Acquisition uncertainty (*Documented*) | Research package on PyPI (`saverouter`) | **Adopt SA-BEP / SA-CR economic metrics** & extend to online partial feedback |
| **LAMDA-Model-Reuse/ORBIT** (21★, MIT, 2026-11-07) | Unified multimodal & budget-aware routing toolbox | Multiple offline/budget-aware routers (*Documented*) | Offline (*Documented*) | *Not found* | *Not found* | Budget-aware routing (*Documented*) | *Not found* | Research toolbox | **Reference baseline** |
| **Continuum-AI-Corp/OrcaRouter-Lite** (4,137★, MIT, 2026-12-04) | Self-hosted coding-agent gateway + budget caps; hosted OrcaRouter (`arXiv:2605.30736`) | Lite: BYOK gateway/budget safety net (*Verified*). Hosted: hybrid offline-online contextual bandit (*Claimed experimentally*) | Hosted: offline warmup + online bandit (*Claimed*) | Hosted: selected-action bandit (*Claimed*); Lite: *Not found* | RouterArena robustness only **22.62%** (*Documented on leaderboard*); paper flags shift fragility | Daily budget caps (*Verified in Lite*); `$0.83/1K` (*RouterArena*) | *Unknown* (hosted) | Local privacy-first BYOK (*Verified*) | **Competitive product reference** (separate OSS Lite vs. commercial Hosted) |
| **tensorzero/tensorzero** (11,701★, Apache-2.0, 2026-06-11) | Production LLMOps gateway + adaptive experimentation | Rust gateway (<1ms p99), variant A/B & adaptive bandit experimentation (*Documented*) | Offline fine-tuning + online non-contextual/variant adaptive tests (*Documented*) | Explicit feedback ingestion API (*Documented*) | Experimentation guardrails; per-query contextual OOD routing *Not found* | Observability & cost tracking (*Documented*) | Bayesian variant uncertainty (*Documented*) | Production-hardened Rust gateway | **Production architecture reference** (feedback & experimentation lifecycle) |
| **RouteWorks/RouterArena** (164★, Apache-2.0, 2026-11-16) | Competitive router leaderboard & standardized eval | Evaluation harness only (*Verified*) | N/A | N/A | Perturbation Robustness metric (*Verified*) | Acc-Cost Arena score, Cost/1K (*Verified*) | N/A | Public leaderboard rules (no training on eval set) | **Benchmark protocol reference** (never train on leaderboard test set) |
| **CommonstackAI/TwinRouterBench** (37★, Apache-2.0, 2026-11-19) | Per-step coding agent routing benchmark | 970 static labels + 100 live SWE-bench cases (*Verified*) | Offline static + live eval (*Documented*) | N/A | Prefix-aware per-step routing | 53.1% cost reduction vs. all-Opus (*Claimed experimentally*) | N/A | Open data pipeline | **Future workflow extension reference** |
| **lm-sys/RouteLLM** (5,753★, Apache-2.0, 2024-08-10) | Foundational binary strong/weak router | Matrix factorization, SW ranking, BERT, causal LLM (*Verified*) | Offline only (*Verified*) | *Not found* | *Not found* | Threshold cost-quality slider (*Verified*) | *Not found* | **Effectively unmaintained** since Aug 2024 (#23, #62, #81, #91 open) | **Reject as foundation** (obsolete binary-only design) |
| **NVIDIA-AI-Blueprints/llm-router** (362★, Apache-2.0, 2026-11-03) | Enterprise blueprint (**DEPRECATED** → `NVIDIA-NeMo/Switchyard`) | v1 BERT+Triton; v2 Qwen 1.7B / CLIP+NN (*Verified*) | Offline (*Documented*) | *Not found* | *Not found* | *Not found* | *Not found* | OpenAI-compatible API; deprecated | **Reject as foundation** (deprecated) |
| **BerriAI/litellm** (64,689★, NOASSERTION/MIT-Enterprise split, 2026-12-08) | Unified 100+ provider proxy & load balancer | Rule/latency/cost/usage load balancing (*Documented*) | No ML routing core (*Documented*) | *Not found* | Provider failover & retries (*Documented*) | Spend tracking, budgets (*Documented*) | *Not found* | Enterprise RBAC/guardrails (commercial tier) | **Optional downstream provider adapter** (RouteForge sits *above* gateways) |

---

## 2. Strategic Positioning of RouteForge AI

- **Not another provider proxy**: LiteLLM, TensorZero, and OrcaRouter-Lite already own commodity multi-provider proxying.
- **Not another static offline prompt classifier**: LLMRouter, LLMRouterBench, and vLLM-SR v0.5 already cover offline supervised routing and static decision models.
- **RouteForge AI's distinct niche**: An **evidence-driven, uncertainty-gated adaptive decision & evaluation engine** that sits cleanly above provider gateways and solves the *unsolved online reality*:
  1. **Tie-free, decoupled quality & cost prediction** (eliminating winner-label collapse and surviving dynamic price changes without retraining),
  2. **Discounted hierarchical contextual bandit learning** from **selected-action, sparse, delayed, and noisy feedback**,
  3. **Safe policy arbitration (`ForgeGuard`)** that explicitly detects when contextual routing hurts under shift or sparse feedback and shrinks/falls back to non-contextual tracking or a validated fixed policy, and
  4. **Honest total-economics accounting** (inference cost + exploration regret + feedback/judge cost + CPU routing overhead).
