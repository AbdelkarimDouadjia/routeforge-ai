# RouteForge AI — System Architecture & Architectural Decision Records

## Current local release

1. Eligibility and a pricing snapshot constrain the intended action. The Ollama launcher freezes PriceAwareFixed. The general factory also supports research mode.
2. SQLite stores the immutable decision and its conditional selection law. A separate attempt ledger authorizes the ceiling before any managed I/O. Calls occur outside the transaction. Retry, cancellation, fallback and settlement follow the [single-writer contract](SETTLEMENT.md).
3. Usage is distinct from optional quality. Feedback authenticates the tenant and executed model. Research updates and checkpoints share one transaction. Frozen decisions stay excluded after restart. See [process boundaries](PHASE3_SAFETY.md).
4. Research scripts consume matrices and logs offline. The evaluator owns counterfactual rows. The greedy learner receives selected outcomes only. Neither simulation recommendations nor Studio can alter the serving policy. Studio now ships local CSS.

The following earlier architecture notes are historical.

> For Phase 3 the [execution and recovery contract](PHASE3_SAFETY.md) supersedes the earlier storage, replay and strategy descriptions below.

## 1. High-Level Architecture

RouteForge AI is an **evidence-driven, uncertainty-gated adaptive decision and evaluation layer** designed to sit cleanly *above* existing LLM inference gateways (vLLM, LiteLLM, TensorZero, OrcaRouter-Lite, or direct provider SDKs).

```mermaid
flowchart TD
    REQ["Incoming Request (Prompt + Preferences + Constraints)"] --> SEC["Security Guard (Auth, Rate Limit, Size Check, Secret Redaction)"]
    SEC --> FEAT["PreDecisionFeaturizer (TF-IDF + SVD-48 + 12 Structural Signals + Exact Length Token Proxy)"]
    FEAT --> REG["ModelRegistry (Live Pricing, Availability, Local-Only, Provider & Budget Eligibility)"]
    REG --> SGA["RouteForge-SGA Core (Decoupled Quality + Duan-Smeared Output Cost + Discounted Hierarchical Bandit)"]
    SGA --> GUARD["ForgeGuard Arbitration (Model-Free Canary Welch Gate + Poison Quarantine + Checkpoints)"]
    GUARD -->|"CONTEXTUAL_SGA / SAFE_FIXED"| EXEC["Provider / Replay Execution + HMAC Decision Token"]
    EXEC --> LOG["Immutable Decision Log (SHA256 Prompt Fingerprint, Propensity, Predictions)"]
    FB["Authenticated Delayed/Sparse Feedback (HMAC + Idempotency Key)"] --> GUARD
    GUARD -->|"Accepted Non-Poisoned Update"| SGA
    LOG --> REPLAY["Historical Replay & Counterfactual SNDR Audit"]
```

## 2. Key Architectural Decision Records (ADRs)

### ADR-001: Decouple Quality Estimation from Token/Price Cost Modeling
- **Decision**: Predict per-model quality $\hat{q}_k(x) \in [0, 1]$ separately from expected output tokens $\widehat{\text{out}}_k(x)$ (Duan-smeared online log-linear regression), and multiply exact pre-decision prompt token count (`len(query)/3.6`) + $\widehat{\text{out}}_k(x)$ by **live** `ModelRegistry` pricing at decision time.
- **Rationale**: (1) Eliminates the 93.54% `idxmax` winner-label tie bias (`ulab-uiuc/LLMRouter` Issue #210); (2) Prevents 5×–9× OOD prompt-length cost underestimation on long-context domains (`memory_longmemeval`, `timeseries`); (3) Survives provider price changes instantly with zero quality-model retraining (verified in E10).

### ADR-002: Precision-Weighted Hierarchical Contextual Shrinkage
- **Decision**: Decompose quality prediction into a fast-adapting discounted non-contextual arm prior $\hat{\mu}_{k,t}$ plus an epistemic-variance-shrunk contextual residual $w_{k,t}(x) \, x^\top \hat{\theta}_{k,t}$, where $w_{k,t}(x) = \tau^2 / (\tau^2 + x^\top A_{k,t}^{-1} x)$, implemented in vectorized BLAS `(K, d, d)` tensors.
- **Rationale**: Automatically dampens wild OOD linear extrapolation while preserving <1ms CPU routing latency on a 2-core devbox (verified in E15).

### ADR-003: Model-Free Canary-Backed `ForgeGuard` Arbitration
- **Decision**: Allocate a small canary probe rate (`4%`) to the validation-selected `SAFE_FIXED` champion so `ForgeGuard` performs an unbiased Welch sequential test on **realized** utilities rather than letting the contextual model grade its own predictions.
- **Rationale**: Pilot diagnostics proved that self-graded doubly-robust arbitration was blind to OOD cost miscalibration. Canary-backed realized arbitration cuts bandit regret under narrow headroom by 50%–78% while preserving automatic recovery probes.

### ADR-004: Zero-Dependency CPU-First Stack Without Premature Distributed Complexity
- **Decision**: Use Python 3.12, NumPy/SciPy/scikit-learn/LightGBM, FastAPI, Pydantic, and PyArrow/Parquet. Deliberately omit Kubernetes, Kafka, Redis, and GPU-dependent serving stacks.
- **Rationale**: Matches single-developer zero-budget operational constraints while delivering >1,000 QPS policy selection throughput on 2 CPU cores.
