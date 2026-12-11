# RouteForge AI — Honest Limitations & Negative Findings (v0.1 & v0.2)

> Phase 3 supersedes claims of general safety and complete retention. Read the [stress tests](PHASE3_SAFETY.md) and [remaining work](PROJECT_HANDOVER.md).

In strict adherence to scientific integrity, we explicitly document both what Phase 2 (`v0.2`) resolved from v0.1 and every boundary condition or unfavorable empirical finding that remains:

## What Phase 2 (`v0.2`) Resolved vs. v0.1
- **Resolved**: Failing clean-environment GitHub Actions CI (both `xRouteBench` and `RouterBench` are now downloaded, cached, and SHA256-verified before `pytest`).
- **Resolved**: Critical `ForgeGuard` delayed-feedback misattribution (`_last_decision_arm_source`) and selection-bias (`chosen_idx == safe_fix`) bugs (replaced with immutable `DecisionEvent`/`FeedbackEvent` + time-paired randomized blocks).
- **Simulation only**: Uncalibrated repeated Welch `z=1.96` peeking (`37.5%` FPR in v0.1 → `0.0%` FPR & `100%` power with Waudby-Smith & Ramdas `EmpiricalBernsteinCS`).
- **Measured improvement**: Retention on generic-heavy `frozen_test` after OOD bandit streams (cumulative decoupled Bayesian ridge improved post-stream accuracy `65.4% → 70.3%` on `xRouteBench (1.0,0.0)` and `75.0%` on `RouterBench (0.8,0.2)`).
- **Resolved**: Zero detection of binary `{0,1}` label-flip poisoning in v0.1 (`0.0` quarantined → `132.7` quarantined by `RouteForge-Meta` and `49.7` by `RouteForge-SGA v0.2` via Bernoulli-LLR CUSUM with `0.0` clean false positives).
- **Resolved**: Single-benchmark scope (`RouterBench` external 11-LLM validation added), in-memory API persistence (WAL SQLite added), and dry-run-only execution (live 2-model local `llama-server` CPU demo + live outage fallback verified).

## Remaining Limitations & Honest Negative Findings in v0.2
1. **Safety-vs-Upside Tradeoff on Medium-Headroom Streams (`P2_02`, `P2_03`)**:
   - `RouteForge-Meta v0.2` uses a preregistered `warm_val` paired-lift gate (`lcb95 > +0.030`) to guarantee minimax safety across all 8 benchmark regimes (worst-case $\Delta = -0.0007$ vs. `honest_best_fixed`). On `xRouteBench (1.0, 0.0)`, where `warm_val` lift is below `+0.030`, it conservatively stays near `honest_best_fixed` (`0.4830`), leaving `+0.0165` contextual upside on the table compared to `RouteForge-SGA v0.2` (`0.4995`) and `OrcaRouter` (`0.5083`).
   - On high-headroom `RouterBench (0.8, 0.2)`, `OrcaRouter` (`0.5380`/`0.5432`) and `ConservativeLinUCB` (`0.5391`/`0.5389`) slightly outperform `RouteForge-Meta v0.2` (`0.5323`/`0.5282`) by `~0.006–0.015` because they omit the ongoing time-paired safety canary tax (while taking `14×–16×` larger worst-case losses on `xRouteBench (0.8, 0.2)`).
2. **Information-Theoretic Boundary of Binary Bernoulli-LLR CUSUM (`P2_06`)**:
   - When an arm's predicted accuracy $\hat{p}_k(x) \approx 0.50$, flipping a binary label $y \mapsto 1-y$ leaves the marginal distribution nearly unchanged ($\text{KL}(\text{Bern}(1-p) \| \text{Bern}(p)) \to 0$ as $p \to 0.5$). Consequently, detection recall scales with prediction sharpness $|\hat{p} - 0.5|$ (`RouteForge-Meta` quarantines `132.7/500` flips vs. `49.7/500` for `RouteForge-SGA v0.2`, both at `0.0` clean false positives).
3. **Price Shock Attribution vs. `PriceAwareFixed` (`P2_07`)**:
   - Introducing `PriceAwareFixed` (`0.3252` post-shock, `$0.0575/1k`) shows that live registry price decoupling — rather than online bandit adaptation — accounts for the bulk of the `+0.105` utility advantage over a stale fixed model (`0.2206`). `RouteForge-Meta v0.2` (`0.3237`, `$0.0605/1k`) matches `PriceAwareFixed` within `0.0015`.
4. **Finite Cold-Start Exploration Cost Under Strict Zero-Leakage Masking (`P2_08`)**:
   - When historical token/cost statistics are strictly hidden for a newly onboarded model, exploring the unknown model incurs a real finite exploration cost (`RouteForge-SGA v0.2`: `0.2519` vs. never-onboarding fixed `0.2771`, while outperforming `DiscountedTracker` `0.2236` by `+0.0283`).
5. **Continuous Expensive LLM-as-a-Judge Evaluation Remains Net-Negative (`P2_09`)**:
   - Even at `10%` sparse sampling on real per-rate trajectories, a `$0.005`/eval frontier LLM judge yields ongoing `SA-CR = 1.279 > 1.0` (`ongoing_bep = None`). Online adaptation is only profitable with free behavioral/verifiable signals, cheap judges (`$0.0002`/eval → `34.2K` ongoing BEP at `25%` sampling), or bounded adaptation windows.
6. **Offline Cached Replay vs. Live Commercial Traffic**:
   - All `P2_01–P2_10` multi-seed benchmarks replay real cached LLM outputs/costs from `xRouteBench` and `RouterBench` with simulated operational shocks; `results/live_local_inference_demo.json` executes real open-weights local CPU models (`SmolLM2-135M`, `Qwen2.5-0.5B`) on 10 tasks + 1 live outage fallback. Neither constitutes measurements from a live commercial multi-tenant SaaS deployment.
7. **Single-Node SQLite Persistence**:
   - WAL-mode SQLite (`SQLiteStateStore`) ensures single-node crash recovery, atomic per-tenant budgets, and restart-safe idempotency, but horizontally scaled multi-replica deployments still require PostgreSQL/Redis and KMS-backed secret rotation.
