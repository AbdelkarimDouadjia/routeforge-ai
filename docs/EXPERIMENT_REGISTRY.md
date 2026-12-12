# RouteForge AI — Complete Experiment Registry (E01–E16)

## Milestone 3 · 12 December 2026

All paths below are under results/phase3. [Reproduction commands](RELEASE.md) · [Decision protocol](research/M3_PROTOCOL.md)

| Study | Source | Evidence | Scope |
|---|---|---|---|
| M3-01 | 24c28b4 | m3-stats-01 | 3,200 synthetic trials plus independent M2 inversion check |
| M3-02 | 08af82f, f98f206 | m3-local-01 | 48 CPU calls. 16 question reversals and 8 numeric controls per model |
| M3-03 | bba32ff, 88a2535 | m3-arb/screen.json and first | Locked finite panel. Primary failed by design. Independent review a213e2e |
| M3-04 | 9eb8ea1 | m3-arb/sensitivity | Exploratory after disclosure, nine cells of 500 masks |
| M3-05 | 5d4209c | m3-headroom-01 | Refit static controls, development headroom and paired deltas |
| M3-06 | f203311 | [Settlement](SETTLEMENT.md) | Local accounting and failure tests |
| M3-07 | 672b9a7 | [Patch report](contribution/PHASE3_STATUS.md) | Pinned upstream integration under doubles |

## Phase 3 milestone 2

All paths below are under results/phase3. See manifests and [verification](research/NEGATIVE_FINDINGS.md) for fingerprints, commands and scope.

| ID | Evidence | Interpretation |
|---|---|---|
| M2-01 | reproduction/original.json | b068390 exact six-scenario rerun |
| M2-02 | selective-dev-02 | Development stresses including undetected corruption |
| M2-03 | registered-01 | Closed synthetic study under 1579923 lock, four screens passed |
| M2-04 | value-02 | 600 exploratory acquisition and delay cells |
| M2-05 | information-01 | 420 follow-up cells with identical prefix executions |
| M2-06 | local/choices-01 | 32 paired local prompts, 64 actual generations |

> Phase 3 adds [P3-01 static controls and pilot](PHASE3_EXPERIMENT.md), [P3-02 adaptation and replay](PROJECT_HANDOVER.md), [P3-03 monitoring stress](PHASE3_SAFETY.md) and [P3-04 local inference](LOCAL_BENCHMARK.md). All are exploratory.

**Protocol**: `v1.0-frozen` | **Dataset**: `ulab-ai/xRouteBench` | **Evidence File**: `results/experiment_results.json` | **Independent Audit**: `results/independent_audit_report.json` (`audit_passed: true`)

| ID | Experiment | Seeds / N | Key Verified Outcome | Status | Reproduction Command |
|---|---|---:|---|---|---|
| **E01** | Integrity & Leakage Audit | 14 files, 212K rows | 14/14 SHA256 verified; **0** cross-split text overlaps; 2 exact train duplicates safely grouped | **PASS** | `python -m routeforge.experiments.run_all --phase 1a` |
| **E02** | Specialization & Tie Rates | 7 splits | **93.54%** train / **96.03%** test ties (reproduces LLMRouter #210); 4 different domain winners (`cogito`, `deepseek`, `llama-3.3`, `llama-4-maverick`) | **VERIFIED** | `python -m routeforge.experiments.run_all --phase 1a` |
| **E03** | Tie Bias vs Tie-Free Offline | `N=3,432` test | `winner_knn_repo` drops `-0.1562`; `routeforge_sga_offline` achieves **`+0.0121 [+0.0023,+0.0218]`** at 16.6% lower cost | **PASS** | `python -m routeforge.experiments.run_all --phase 1a` |
| **E04** | Offline Cost-Quality Pareto | 5 $\beta$ values | `routeforge_sga_offline` achieves **#1 utility at all 5 $\beta \in \{0.0, 0.1, 0.2, 0.4, 0.6\}$** (e.g., $\beta=0.4$: 42.4% cost cut at higher acc) | **PASS** | `python -m routeforge.experiments.run_all --phase 1a` |
| **E05** | Full-Info Drift (PR #209) | 3 seeds × 4,418 | `(1.0,0.0)`: `RouteForge-SGA` #1 on both `blocks` (**0.5341**, ~DomainOracle 0.5362) & `interleaved` (**0.5152**) | **PASS** | `python -m routeforge.experiments.run_all --phase 1a` |
| **E06** | **PRIMARY: Bandit Feedback** | **5 seeds (`df=4`)** | `(0.8,0.2)`: `RouteForge-SGA` beats un-gated `LinUCB` by **`+0.0328`** (`blocks`, 82% regret cut) & **`+0.0212`** (`interleaved`); `(1.0,0.0)`: within 0.6% of fixed at **38.3% lower cost** (honestly notes `LinUCB` +0.003 at `(1.0,0.0)`) | **VERIFIED (NUANCED)** | `python -m routeforge.experiments.run_all --phase 1b` |
| **E07** | Sparse Feedback (10%–100%) | 3 seeds × 4 rates | `RouteForge-SGA` **#1 at all 4 rates** (`10%`: `0.3264` vs `0.3172` LinUCB / `0.3024` Tracker) and lowest spend (`$0.116–0.127/1k`) | **PASS** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E08** | Delayed Feedback (0–500) | 3 seeds × 4 delays | Zero future leakage; `RouteForge-SGA` degrades <0.004 up to 500-request delay (`0.4747` vs `0.4724` LinUCB at D=500) | **PASS** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E09** | Noise (15%) & Poisoning | 3 seeds × 2 attacks | Protected SGA stays stable (`0.4741` vs `0.4714` unprotected under burst attack), **honest negative finding**: binary `{0,1}` flips did not trigger single-point `>0.78` quarantine (`0.0` quarantined) | **PARTIAL / HONEST FINDING** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E10** | Dynamic Price Shift & Outage | 3 seeds × 2 events | 3×–4× price hike: decoupled SGA beats `honest_best_fixed` by **`+0.0697`** post-event (`0.2904` vs `0.2206`) with **65.8% lower cost**; **0** eligibility violations in outages | **PASS** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E11** | Cold-Start Model Onboarding | 3 seeds | **0** pre-onboard violations; `RouteForge-SGA` (`0.2659`) beats `DiscountedTracker` (`0.2248`, `+0.0411`) post-onboarding with 6.3% safe adoption | **PASS** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E12** | Calibration & Abstention | `N=3,432` test | Brier `0.1886`, ECE `0.0973`; abstaining top 20% uncertain requests cuts selective error `33.5% → 27.4%` | **PASS** | `python -m routeforge.experiments.run_all --phase 2a` |
| **E13** | Component Ablations | **5 seeds (`df=4`)** | Removing `ForgeGuard` drops utility `-0.0092` (`blocks`) & `-0.0081` (`interleaved`); coupled cost slightly edges decoupled on stationary interleaved (`0.3254` vs `0.3202`) | **VERIFIED** | `python -m routeforge.experiments.run_all --phase 2b` |
| **E14** | Online Total Economics | 9 judge × rate cells | Upfront warm cost `$10.89`; 47.6% serving savings (`$0.538/1k` vs `$1.028/1k`); break-even **22.4K–24.0K** queries at `$0.0002`/eval; `$0.005`/eval continuous judge is **net-negative** | **VERIFIED** | `python -m routeforge.experiments.run_all --phase 2b` |
| **E15** | CPU Latency & Throughput | 500 live queries | Policy select **0.559 ms P50 / 0.955 ms P99**; end-to-end **3.38 ms P50 / 5.85 ms P99** (**279.5 QPS**); update **0.396 ms P50** | **PASS** | `python -m routeforge.experiments.run_all --phase 2b` |
| **E16** | Frozen Test + SNDR + vLLM-SR | `N=3,432`, 5 seeds | Warm SGA beats fixed (`+0.0121` at `b=0`, `+0.0080` at `b=0.2`); post-OOD-stream bandit loses on generic-heavy test (forgetting finding); SNDR err `0.0198` (`ESS=436.8`); vLLM-SR harness sealed (`60 cases × 5 seeds`) | **VERIFIED** | `python -m routeforge.experiments.run_all --phase 2b` |

---

## Phase 2 Confirmatory Suite (`P2_01`–`P2_11`, Branch `v0.2-phase2`)

**Protocol**: `v2.0-phase2` (`run_id=p2_confirmatory_v020`) | **Datasets**: `ulab-ai/xRouteBench` + `withmartian/routerbench` (both SHA256-verified, 0 cross-split leakage) | **Evidence**: `results/phase2_results.json`, `results/P2_xroutebench_5seeds.csv`, `results/P2_routerbench_5seeds.csv`, `results/live_local_inference_demo.json` | **Verification**: `results/phase2_audit_report.json` (`23/23` checks passed, `audit_passed: true`)

| ID | Experiment | Seeds / N | Key Verified Outcome | Status | Reproduction Command |
|---|---|---:|---|---|---|
| **P2_01** | Anytime-Valid CS vs. Welch Peeking | 200 null + 100 shift (`T=400`) | v0.1 Welch `z=1.96` FPR **`37.5%`**; v0.2 `EmpiricalBernsteinCS` FPR **`0.0%`**, shift power **`100.0%`** (median `130` pairs) | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 1a` |
| **P2_02** | `xRouteBench` 12-Policy Bandit | **5 seeds (`df=4`)** | `(0.8,0.2)`: `RouteForge-Meta v0.2` beats `honest_best_fixed` (`+0.0042` blocks / `+0.0020` interleaved, ~30% cost cut, #1 adaptive); `(1.0,0.0)`: `RouteForge-SGA v0.2` beats fixed (`+0.0165`/`+0.0157`, `-43%` cost, `70.3%` post-test acc — zero forgetting) | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 1` |
| **P2_03** | External `RouterBench` 12-Policy Bandit | **5 seeds (`df=4`)** | `(0.8,0.2)`: `RouteForge-Meta v0.2` beats fixed by **`+0.0680`** (blocks) & **`+0.0639`** (interleaved, `75.0%` post-test acc); `(1.0,0.0)`: `RouteForge-Meta v0.2` **#1 adaptive** (`0.7584`/`0.7586`, `<0.0008` regret vs. GPT-4) | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 2` |
| **P2_04** | True 2D Pareto Hypervolume | 7 $\beta$ × 2 corpora | `RouteForge-SGA` #1 2D HV on **`xRouteBench` (`0.6693` vs `0.6516` LGBM / `0.6366` fixed)** AND **`RouterBench` (`0.7021` vs `0.6519` LGBM / `0.6291` fixed)** | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 2b` |
| **P2_05** | Delayed & Jittered Attribution | 3 seeds × 4 delays | Up to `delay=500, jitter=60`: `RouteForge-Meta v0.2` degrades `-0.0004` (`0.3427→0.3423`) vs `-0.0178` `OrcaRouter`; exact `DecisionEvent` joins | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_06** | Binary `{0,1}` Poison CUSUM | 3 seeds × 3 scenarios | Attack `1200–1700`: `RouteForge-Meta` quarantines **`132.7`**, `RouteForge-SGA v0.2` quarantines **`49.7`** (vs `0.0` in v0.1), both **`0.0` clean FP** | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_07** | Price Shock & Outage (`PriceAwareFixed`) | 3 seeds × 2 events | `RouteForge-Meta v0.2` (`0.3237`, `$0.0605/1k`) beats `honest_best_fixed` (`0.2206`, `-87.3%` spend), `OrcaRouter` (`0.3193`), & `ConservativeLinUCB` (`0.3222`), matching `PriceAwareFixed` (`0.3252`); `0` violations | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_08** | True Zero-Leakage Cold-Start | 3 seeds (`step 1200`) | Historical tokens/costs masked; `RouteForge-SGA v0.2` (`0.2519`, `11.5%` adoption) beats `DiscountedTracker` (`0.2236`, `+0.0283`) | **VERIFIED (NUANCED)** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_09** | Corrected Online Economics | 12 rate × judge cells | Actual per-rate trajectories; `25%` sampling + `$0.0002`/eval = **`34.2K` ongoing BEP** (`35.98%` cost cut); `$0.005`/eval LLM judge net-negative at every rate | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_10** | Off-Policy SNDR & Positivity | 2 corpora | Strict positivity (`min_p > 0`); `xRouteBench` `ESS=580.8` (`err=0.0358`), `RouterBench` `ESS=1063.5` (`err=0.0314`) | **PASS** | `python -m routeforge.experiments.run_phase2 --stage 3` |
| **P2_11** | v0.1 → v0.2 Delta Tracking | 5 seeds | Preserved `results/v0.1/`; `(0.8,0.2)` blocks `0.3335 → 0.3448` (`+0.0113`), interleaved `0.3202 → 0.3427` (`+0.0225`) | **PASS** | `python scripts/verify_phase2.py` |
| **LIVE** | Real Local 2-LLM Execution | 10 tasks + 1 outage | `SmolLM2-135M` + `Qwen2.5-0.5B` via `llama-server` (`live_openai_compatible`): **9/10 (90%)** quality, `3.30ms` routing, SQLite persisted, live outage fallback succeeded | **PASS** | `python scripts/run_live_local_demo.py` |

