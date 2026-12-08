# RouteForge AI — Roadmap

## Completed in v0.1.0
- Deep GitHub & literature audit across 12 repositories and 2025–2026 routing papers.
- Leak-free `ulab-ai/xRouteBench` data pipeline with SHA256 manifest verification.
- `RouteForge-SGA`: decoupled tie-free quality/cost modeling, vectorized BLAS discounted hierarchical Bayesian residual bandit, plausible-set UCB exploration, model-free canary `ForgeGuard` arbitration, poison quarantine, and versioned checkpoint rollback.
- Full frozen 5-seed evaluation suite (`E01–E16`) + independent adversarial audit script.
- FastAPI OpenAI-compatible routing, authenticated HMAC-bound feedback, replay, and telemetry API + RouteForge Studio UI.
- Local upstream contribution artifacts for `ulab-uiuc/LLMRouter` and `vllm-project/semantic-router` v0.5.

## Near-Term (v0.2.0)
1. **Upstream PR Submission (Pending Owner Authorization)**: Submit Issue #210 tie-fix & bandit-drift PR to `ulab-uiuc/LLMRouter` and decision-level evaluation RFC/PR to `vllm-project/semantic-router` Epic #2333.
2. **Additional Benchmarks**: Add adapters for `NPULH/LLMRouterBench` (33 models, 21 datasets) and `CommonstackAI/TwinRouterBench` (prefix-aware per-step coding-agent routing).
3. **Persistent Production Storage**: Optional PostgreSQL/SQLite persistence for decision logs, idempotency keys, and versioned policy checkpoints across restarts.

## Medium-Term (v0.3.0)
1. **Optional BYOK Provider Adapters**: Plug-in LiteLLM / OpenAI / Anthropic / vLLM adapters with circuit breakers, retry budgets, and streaming SSE support.
2. **Calibrated Conformal Selective Escalation**: Two-stage pre-call route + post-call verifier cascade when latency SLA allows.
3. **Workflow-Level Admission Routing**: Multi-turn trajectory consistency and KV-cache prefix-affinity awareness for coding agents.
