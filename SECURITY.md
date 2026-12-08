# Security Policy — RouteForge AI

## Security Model
RouteForge treats routing and feedback ingestion as security-sensitive infrastructure:
1. **Authentication & Role Separation**: Routing (`user`), feedback submission (`feedback_writer`), and policy rollback/registry mutation (`admin`) use separate API keys and role checks.
2. **Signed Decision-Bound Feedback**: Every `/v1/route` response issues an HMAC-SHA256 `decision_token` bound to `(decision_id, selected_model, tenant_id)`. Feedback cannot mutate routing policy unless signed, model-matched, tenant-matched, and accompanied by a unique `idempotency_key`.
3. **Feedback Poisoning Quarantine**: `RouteForge-SGA` monitors sustained residual anomalies and out-of-range scores, quarantining suspect updates and triggering safe fallback if a poisoning burst is detected.
4. **Prompt Privacy**: Raw prompt strings are not persisted in decision logs by default; only privacy-preserving SHA256 fingerprints and aggregate structural feature vectors are stored, and secret patterns (API keys, emails, bearer tokens) are scrubbed via `redact_text`.

## Reporting Vulnerabilities
Please report security issues privately to the repository maintainer before public disclosure. Do not submit live API keys or sensitive prompts in issue reports.
