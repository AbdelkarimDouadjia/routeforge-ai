# RouteForge AI — Honest Limitations & Negative Findings

In strict adherence to scientific integrity, we explicitly report every limitation, boundary condition, and unfavorable empirical finding observed during E01–E16 and the Stage 8 independent audit:

1. **No Online Bandit Beats an Ultra-Strong Cheap Fixed Model Under Narrow Headroom (`E06`, `(0.8, 0.2)`)**:
   - On `xRouteBench` at `(\alpha=0.8, \beta=0.2)`, `honest_best_fixed` (`gpt-oss-120b`, `$0.1188/1k`, 47.6% acc) sits within `0.0160` of the **Domain Oracle** (`0.3567`). Under single-action bandit feedback, *no* online policy beat `0.3407`.
   - `RouteForge-SGA` achieved `0.3335` on `blocks` (`-0.0072` vs fixed, slashing regret by 82% vs un-gated `DiscountedLinUCB` at `0.3007`) and `0.3202` on `interleaved` (`-0.0204` vs fixed, beating `LinUCB` at `0.2991` by `+0.0212`). This validates our core thesis: **detecting when NOT to route contextually is as important as contextual routing itself.**

2. **Canary Probe Overhead When Contextual Bandit Already Wins (`E06`, `(1.0, 0.0)`)**:
   - At `(\alpha=1.0, \beta=0.0)`, `ForgeGuard`'s 4% `SAFE_FIXED` canary allocation costs a small ~0.002–0.003 utility tax compared to un-gated `DiscountedLinUCB` (`0.4775` vs `0.4805` on interleaved), while saving 38.3% cost vs `honest_best_fixed`.

3. **Binary Label-Flip Poisoning Detection Sensitivity (`E09`)**:
   - Our single-point residual threshold (`|y - q_hat| > 0.78`) reliably blocks out-of-range corrupted rewards (verified in unit tests), but recorded **`0.0` quarantines** on binary `{0, 1}` label-flip attacks in E09 because calibrated model predictions lie primarily in `[0.45, 0.75]`. Detecting subtle binary reward flipping in production requires **arm-level CUSUM / Page-Hinkley rate-shift detectors** rather than single-point residual thresholding.

4. **Catastrophic Forgetting on Generic-Heavy Frozen Test After OOD-Dominated Bandit Streams (`E16`)**:
   - The `xRouteBench` adaptation stream is 77.4% non-generic (`P1–P3`), whereas `frozen_test` is 79.5% generic (`P0`). Consequently, post-stream bandit checkpoints (`sga_post_bandit_stream = 0.6536`, `linucb_post_bandit_stream = 0.6416`) score lower on `frozen_test` than the warm-start checkpoint (`sga_warm_only = 0.7179`). This empirically motivates RouteForge's **versioned checkpointing, shadow evaluation, and rollback API (`/v1/policies/rollback`)** plus future replay-buffer anchoring.

5. **Continuous Expensive LLM-as-a-Judge Evaluation Is Economically Net-Negative (`E14`)**:
   - At `$0.005`/feedback (frontier LLM judge) evaluated on 100% of traffic, continuous judge spend (`$5.00/1k`) dwarfs serving savings (`$0.49/1k`). Online learning is only profitable when feedback comes from **free behavioral/unit-test signals**, **cheap small judges (`< $0.0004/eval`)**, or **sparse active sampling (`<= 10%`)**.

6. **Single Benchmark Corpus & Offline Replay Scope**:
   - All experiments use real cached LLM responses/tokens/latencies from `ulab-ai/xRouteBench` (18 open-weight models, 6 scenarios) with zero paid live API calls. Results should be cross-validated on `NPULH/LLMRouterBench` (proprietary frontier models) and `TwinRouterBench` (multi-step agent trajectories) before generalizing to frontier closed-API fleets.

7. **In-Memory API Persistence**:
   - The reference FastAPI server stores decisions, idempotency keys, and checkpoints in memory; multi-worker deployment requires an external database/KV backend.
