# RouteForge AI — Original Project Brief

> Saved verbatim from the owner's initial brief on 2026-12-07 (local VM time; brief dated 8 December 2026).

## Project 03 — RouteForge AI
**Self-learning, cost-aware and uncertainty-aware LLM routing infrastructure**  
Priority: 10/10 | Target: ML Engineer, AI Engineer, Applied AI Researcher, LLM Infrastructure Engineer

I would keep RouteForge AI among your highest-priority portfolio projects. However, after researching the current ecosystem on 8 December 2026, I would significantly upgrade the original idea.

Simply building a classifier that selects between ChatGPT, Claude, Gemini and Mistral is no longer sufficiently impressive. Universities, research laboratories and AI infrastructure startups have already developed much more advanced solutions.

Your opportunity is to identify where those systems fail, reproduce their limitations, and develop a better solution with measurable evidence. Ideally, RouteForge becomes both a standalone product and an opportunity to contribute to established open-source projects.

The architecture below should be treated as suggestions, not mandatory technical decisions. Your agent should have the freedom to discover a stronger research direction.

## 1. Existing projects to investigate

| Project | Main strength | Recommended usage | Priority |
|---|---|---|---|
| [LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | Research infrastructure with 16+ routing methods | Primary research foundation and upstream contributions | 10/10 |
| [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) | Production-grade intelligent routing infrastructure | Advanced integration and research contributions | 10/10 |
| [LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) | Over 400,000 instances, 33 models and 21 datasets | Training, evaluation and baseline comparisons | 10/10 |
| [ORBIT](https://github.com/LAMDA-Model-Reuse/ORBIT) | Unified research evaluation and budget-aware routing | Reproducible experiments and newer algorithms | 9.5/10 |
| [RouterArena](https://github.com/RouteWorks/RouterArena) | Public competitive leaderboard | Independent final evaluation | 9.5/10 |
| [TensorZero](https://github.com/tensorzero/tensorzero) | Feedback, optimization and adaptive experimentation | Production learning architecture | 9/10 |
| [OrcaRouter Lite](https://github.com/Continuum-AI-Corp/OrcaRouter-Lite) | Self-hosted multi-provider gateway | Product architecture and competitive analysis | 9/10 |
| [RouteLLM](https://github.com/lm-sys/RouteLLM) | Berkeley/LMSYS preference-based routing | Foundational research and reproducible baselines | 8.5/10 |
| [SaveRouter](https://github.com/LAMDA-Model-Reuse/SaveRouter) | Economical acquisition of training feedback | Learning-cost optimization | 9/10 |
| [LiteLLM](https://github.com/BerriAI/litellm) | Unified provider abstraction | Optional infrastructure component | 8/10 |
| [TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench) | Agentic routing evaluation | Advanced evaluation of coding agents | 8.5/10 |
| [NVIDIA LLM Router](https://github.com/NVIDIA-AI-Blueprints/llm-router) | Model selection infrastructure | Enterprise architecture reference | 8/10 |

## 2. Important discoveries from existing issues and pull requests

### Opportunity A — LLMRouter's continual learning problem (10/10)
- PR #208: Incremental updates for kNN, MLP, MF and Elo
- PR #209: Evaluation under changing query distributions (reported adaptive routers below best fixed model in tested settings, full-information feedback rather than selected-model feedback)
- Issue #210: Problems caused by how tied model scores are converted into training labels (93.6% of 4,487 generic training queries had ties; row ordering influences winner labels)
- Issue #164: Model fallback mechanism
- Issue #155: A/B testing infrastructure

### Opportunity B — vLLM Semantic Router's closed research contribution (10/10)
- v0.5 Ariadne released 2 December 2026
- Issue #2346 (Router Learning Benchmark) & PR #3503 (closed after architectural changes; maintainer indicated a new benchmark for decision-model routing would be welcome)
- Issue #1140, Issue #2975, Issue #1512, Issue #1452

### Opportunity C — Existing routing algorithms do not always beat simple baselines (10/10)
- LLMRouterBench (Jan 2026): sophisticated routing methods delivered similar performance, some failed to reliably outperform simple baselines, large gap to oracle.
- Key research question: Can RouteForge determine not only which model to select, but also whether intelligent routing is worth using for a particular request or workload?

### Opportunity D — Adaptive routing is already a competitive research field
- MixLLM (NAACL 2025), OrcaRouter (arXiv:2605.30736), WISERouter (arXiv:2607.23765), SaveRouter (arXiv:2609.37402), Online Learning with LLM Experts from Limited Feedback (arXiv:2609.05820), TRACE-Router (arXiv:2607.22465), TensorZero adaptive experimentation.
- Need a narrower, defensible contribution rather than combining existing features and claiming novelty.

## 3. Master Prompt Summary & Constraints
- **Owner**: Abdelkarim Douadjia
- **Budget**: Default paid API and infrastructure spending authorization is **zero**. Use open-source datasets, cached model outcomes, local CPU-compatible experiments.
- **External actions**: Do not publish repositories, submit public PRs, contact maintainers, or make irreversible external changes without owner authorization. Prepare local contribution branches/patches/PR drafts.
- **Workflow**: Stage 0 (Env) → Stage 1 (Research & Competitive Intelligence) → Stage 2 (Minimal Reproductions & Baselines) → Stage 3 (Primary Research Contribution) → Stage 4 (Research Expansion & Ablations) → Stage 5 (Product Integration) → Stage 6 (Reliability & Deployment) → Stage 7 (Frozen Evaluation) → Stage 8 (Independent Adversarial Audit) → Stage 9 (Final Release Preparation).
- **Non-negotiable standards**: No fabricated metrics/citations/traffic, no data leakage, no fake intelligence via hardcoded rules, full honest reporting including negative findings, strict statistical rigor.
