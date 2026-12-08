# RouteForge AI — Threat Model & Security Controls

**Scope**: Routing API (`/v1/route`, `/v1/chat/completions`), Online Feedback Ingestion (`/v1/feedback`), Policy Governance (`/v1/policies/rollback`, `/v1/admin/models/update`), and Historical Decision Logs.

| Threat ID | Attack Vector | Impact | Implemented Mitigation | Verification Test |
|---|---|---|---|---|
| **T1** | Unauthenticated or low-privilege user submitting fake feedback to steer global routing | Global policy hijacking / cost amplification | Role-separated API keys (`user` vs `feedback_writer` vs `admin`); `user` role receives HTTP 401 on `/v1/feedback` | `test_auth_and_security_regressions` |
| **T2** | Feedback spoofing against arbitrary or fabricated decision IDs / wrong model | Silent corruption of arm reward estimates | Every `/v1/route` issues an HMAC-SHA256 `decision_token` binding `(decision_id, selected_model, tenant_id)`; mismatched tokens or models rejected with HTTP 403 | `test_auth_and_security_regressions` |
| **T3** | Feedback replay amplification (submitting same feedback 1,000×) | Weight explosion / artificial arm dominance | Required unique `idempotency_key` deduplicated server-side; duplicates rejected with HTTP 409 | `test_auth_and_security_regressions` |
| **T4** | Compromised evaluator injecting bursty inverted/poisoned rewards | Severe quality collapse in online bandit | `RouteForge-SGA` EWMA residual z-score anomaly detector + range bounds quarantine poisoned observations and trigger `SAFE_FIXED` fallback on burst (`>=5`), plus admin checkpoint rollback | `test_poison_guard_quarantines_invalid_and_extreme_feedback` & Experiment E09 |
| **T5** | Prompt privacy leakage & secret logging | PII/credential exposure in traces | Raw prompts are never persisted in decision records (only SHA256 fingerprints + 12 numeric structural scalars); `redact_text` scrubs `sk-*`, `ghp_*`, Bearer tokens, and emails | `test_auth_and_security_regressions`, `test_secret_redaction` |
| **T6** | Budget / DoS exhaustion via oversized prompts or request flooding | High latency or runaway API spend | `max_prompt_chars` limit (HTTP 413), per-principal sliding-window rate limiter (HTTP 429), hard `max_estimated_cost_usd` & `local_only` pre-routing enforcement (HTTP 422 if none eligible) | `test_hard_constraints_enforced`, `SecurityManager` |
| **T7** | Unknown pricing or offline provider routed accidentally | Unaccounted spend or request failures | `ModelRegistry` strictly rejects `pricing=None` (never treated as `$0`) and `available=False` before policy scoring | `test_unknown_pricing_never_treated_as_zero`, `test_unavailable_model_never_selected_in_outage` |

## Honest Security Limitations
- The reference service uses in-memory stores for API keys, idempotency keys, and rate-limit buckets suitable for single-node local deployment; multi-replica production deployment requires persistent backing (e.g., PostgreSQL / Redis) and KMS-managed HMAC keys.
- RouteForge does **not** claim GDPR, SOC 2, or enterprise security certification.
