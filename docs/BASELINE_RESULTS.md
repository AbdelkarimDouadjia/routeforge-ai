# RouteForge AI — Verified Baseline Reproduction Results (Stage 2)

**Dataset**: `ulab-ai/xRouteBench` (SHA256-verified; 0 cross-split query overlap)  
**Cost Scale**: Fixed from `warm_train` 95th percentile (`$0.00059268`/query)  
**Evaluation Splits**: `warm_val` (`N=898`), Stream (`N=4,418`), Untouched `frozen_test` (`N=3,432`).

---

## 1. Independent Reproduction of `ulab-uiuc/LLMRouter` Issue #210 (Winner-Label Tie Bias)

| Split | Queries | Multi-Model Top-Score Tie Rate | All-Zero Rate | All-One Rate | Best Single Model | Best Acc | Per-Query Oracle | Oracle Gap |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `warm_train` | 3,591 | **93.34%** | 4.65% | 11.42% | `cogito-v2-1-671b` | 0.7448 | 0.9468 | 0.2020 |
| `warm_val` | 898 | **94.32%** | 4.79% | 10.91% | `cogito-v2-1-671b` | 0.7559 | 0.9465 | 0.1906 |
| `P0_generic_stream` | 1,000 | **95.30%** | 5.70% | 11.70% | `cogito-v2-1-671b` | 0.8138 | 0.9330 | 0.1192 |
| `P1_memory_stream` | 1,162 | **66.87%** | 20.48% | 0.52% | `deepseek-v3.1` | 0.3310 | 0.4800 | 0.1490 |
| `P2_timeseries_stream` | 976 | **93.95%** | 1.64% | 1.54% | `llama-3.3-70b-turbo` | 0.6055 | 0.9836 | 0.3781 |
| `P3_multimodal_stream` | 1,280 | **91.88%** | 37.19% | 0.94% | `llama-4-maverick` | 0.4477 | 0.6188 | 0.1711 |
| `frozen_test_all` | 3,432 | **92.34%** | 9.64% | 9.53% | `cogito-v2-1-671b` | 0.7057 | 0.8708 | 0.1651 |

Independent raw-Parquet audit (`scripts/independent_audit.py`) confirms `llmrouter_generic/train` tie rate = **93.54%**, exactly matching `ulab-uiuc/LLMRouter` Issue #210.

---

## 2. Offline Baseline Comparison on Untouched `frozen_test` (`N = 3,432`, E03)

| Setting | Policy | Val Utility | Test Utility | Test Acc | Test Cost/1K | Paired Bootstrap Δ vs `honest_best_fixed` [95% CI] |
|---|---|---:|---:|---:|---:|---|
| `(1.0, 0.0)` | `honest_best_fixed` (`cogito-v2-1-671b`) | 0.7559 | 0.7057 | 0.7057 | `$0.5996` | `0.0000` (reference) |
| `(1.0, 0.0)` | `winner_knn_repo_static` (Issue #210) | 0.6739 | 0.5496 | 0.5496 | `$0.0589` | **`-0.1562 [-0.1723, -0.1397]`** |
| `(1.0, 0.0)` | `winner_knn_cheapest_static` | 0.7332 | 0.6257 | 0.6257 | `$0.0207` | `-0.0801 [-0.0930, -0.0663]` |
| `(1.0, 0.0)` | `reward_knn_static` | 0.7672 | 0.6744 | 0.6744 | `$0.2652` | `-0.0314 [-0.0424, -0.0192]` |
| `(1.0, 0.0)` | `lgbm_decoupled_static` | 0.8014 | 0.6865 | 0.6865 | `$0.3982` | `-0.0193 [-0.0307, -0.0083]` |
| `(1.0, 0.0)` | **`routeforge_sga_offline`** | 0.7995 | **0.7179** | **0.7179** | **`$0.5002`** | **`+0.0121 [+0.0023, +0.0218]`** |
| `(0.8, 0.2)` | `honest_best_fixed` (`gpt-oss-120b`) | 0.5721 | 0.5035 | 0.6588 | `$0.0698` | `0.0000` (reference) |
| `(0.8, 0.2)` | `winner_knn_repo_static` | 0.5820 | 0.4934 | 0.6255 | `$0.0207` | `-0.0101 [-0.0193, +0.0001]` |
| `(0.8, 0.2)` | `reward_knn_static` | 0.5883 | 0.5023 | 0.6588 | `$0.0732` | `-0.0011 [-0.0108, +0.0102]` |
| `(0.8, 0.2)` | `lgbm_decoupled_static` | 0.6032 | 0.5081 | 0.6763 | `$0.0978` | `+0.0046 [-0.0044, +0.0139]` |
| `(0.8, 0.2)` | **`routeforge_sga_offline`** | **0.6084** | **0.5115** | 0.6649 | **`$0.0606`** | **`+0.0080 [-0.0001, +0.0159]`** |

**Key Takeaway**: Winner-label `idxmax` collapses catastrophically on `frozen_test` (`-0.1562`), whereas tie-free hierarchical `RouteForge-SGA (offline)` outperforms every baseline (including LightGBM!) at **13%–17% lower cost** than `honest_best_fixed`.

---

## 3. Full-Information Drift Reproduction (`E05`, 3 Seeds, PR #209 Comparison)

| Setting | Stream | `honest_best_fixed` | `winner_knn_repo_inc` | `reward_knn_inc` | `discounted_tracker` | `discounted_linucb` | **`routeforge_sga`** |
|---|---|---:|---:|---:|---:|---:|---:|
| `(1.0, 0.0)` | `blocks` | 0.4831 | 0.4226 | 0.5066 | 0.5225 | 0.5339 | **0.5341** (`$0.5355/1k`) |
| `(1.0, 0.0)` | `interleaved` | 0.4831 | 0.4245 | 0.5099 | 0.4787 | 0.5034 | **0.5152** (`$0.6399/1k`) |
| `(0.8, 0.2)` | `blocks` | 0.3407 | 0.3423 | 0.3339 | 0.3439 | **0.3458** | 0.3392 (acc 0.5051) |
| `(0.8, 0.2)` | `interleaved` | 0.3407 | **0.3418** | 0.3346 | 0.3412 | 0.3347 | 0.3358 (acc 0.4817) |
