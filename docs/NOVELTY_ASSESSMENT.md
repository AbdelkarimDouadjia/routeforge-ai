# RouteForge AI — Novelty Assessment & Scientific Positioning

**Date**: 2026-12-08

## What RouteForge AI Does NOT Claim as Novel
To maintain strict scientific honesty (brief Section 2, Opportunity D & Section 34):
1. RouteForge does **not** claim to invent LLM routing, contextual bandits for LLM selection (explored by MixLLM, OrcaRouter, WISERouter, BaRP, Wei et al. `arXiv:2609.05820`), or supervision-cost break-even metrics (introduced as SA-BEP/SA-CR by SaveRouter `arXiv:2609.37402`).
2. RouteForge does **not** claim to invent multi-provider OpenAI-compatible gateways (LiteLLM, TensorZero, OrcaRouter-Lite) or programmable decision-model routing (vLLM Semantic Router v0.5).

## What RouteForge AI's Narrow, Defensible Contribution Actually Is
1. **Empirical Diagnosis & Realistic Partial-Feedback Benchmark Extension**:
   - Independently reproduces `ulab-uiuc/LLMRouter` Issue #210 (93.54% train / 96.03% test ties on `xRouteBench`) and PR #209's failure modes, then closes PR #209's explicitly acknowledged evaluation gap by benchmarking adaptive routers under **realistic selected-action (bandit), sparse (10–100%), delayed, noisy, and price-shifted streams** with strict leak-free splits and paired bootstrap inference.
2. **Uncertainty-Gated Hierarchical Bandit Routing (`RouteForge-SGA`)**:
   - A lightweight, CPU-native (<2ms decision latency) formulation combining:
     - **Decoupled tie-free quality & cost modeling** (so provider price changes require zero quality-model retraining and 93.5% tie-order bias is eliminated),
     - **Precision-weighted hierarchical shrinkage** of a discounted Bayesian contextual residual model onto a fast-adapting discounted non-contextual arm prior (automatically falling back from contextual to non-contextual behavior under OOD query shift where epistemic variance spikes), and
     - **Sequential safe policy arbitration (`ForgeGuard`)** using logged-propensity / prequential risk bounds to detect when adaptive contextual routing provides no statistically defensible gain over simpler baselines, triggering controlled fallback and rollback.
3. **End-to-End Online Economic & Reliability Accountability**:
   - Extends SaveRouter's offline SA-BEP / SA-CR framing to **online serving + exploration regret + partial feedback/judge acquisition cost + router CPU latency**, showing quantitatively when online learning pays for itself vs. when a fixed or non-contextual policy is economically optimal.
4. **Targeted Upstream Open-Source Artifacts**:
   - Complementary local patch & PR draft for `ulab-uiuc/LLMRouter` (bandit feedback drift evaluation + tie-free regression trainer).
   - Verified Decision-Model Evaluation Harness & RFC aligned with `vllm-project/semantic-router` v0.5 Epic #2333 that resolves the exact review blockers from closed PR #3503.
