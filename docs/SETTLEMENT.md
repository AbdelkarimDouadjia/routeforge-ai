# Single-writer settlement and fallback

## Milestone 3 release boundary

Use one trusted local process, a private database directory, loopback and local models. The persistent Ollama demo in `scripts/serve_local.py` now starts frozen. Its `--smoke` check explicitly uses temporary research mode to exercise fallback and one learner update. The generic Python factory keeps research mode for existing experiments. Select `frozen=True` explicitly when embedding it. The frozen policy can respond to prices and availability. It never trains from submitted labels. A change to research mode requires a deliberate restart. Keep a separate research database and revert to the untouched frozen database to roll back that experiment. Do not fork financial history across databases for real billable work.

The local demo credentials are public. The database includes executable pickle state and signing material. Do not expose the demo, load an untrusted database, use multiple workers, or configure a paid provider for this release. A loopback-only process still requires a trusted local machine. Provider acknowledgments, genuine invoices, vendor retries and independent authentication of administrator claims were not tested. No hard financial guarantee follows.

### Counterexamples found during review

The original d09f9cb service counted zero dollars against a newly activated tenant budget even with an outstanding $0.0064512 estimated-usage authorization in the test fixture. It also replaced a standalone route's hold with a synthetic charge when feedback omitted either or both usage counts. All four new regression cases failed before the corrections.

* Budget activation now adopts previously unaccounted open charges in the same transaction. Metered rows use their recorded registry cost. Other open rows use the original authorization. Startup repairs these open rows for already-budgeted tenants as well. Repeating activation or reopening does not debit twice. Closed historical invoices are excluded. Existing obligations may exceed a new cap, blocking further paid attempts. Configure budgets before traffic when possible.
* A standalone route needs **both** explicit token counts to meter from feedback. Missing counts keep the hold unresolved. An administrator may reconcile a verified invoice without waiting for labels. For compatibility the exploratory learner still imputes 250 input and 120 output tokens for missing fields. Feedback responses flag estimated usage. Legacy observed-cost fields, learner utility and replay may include imputation and must never be treated as invoices. Existing pre-ledger decisions cannot be repaired automatically. Start with a new database for release use.
* Cancellation before dispatch must prevent I/O and reject a second dispatch under the same key. An invoice above the original ceiling still debits the confirmed amount, and a receipt cannot be reapplied to another decision of that tenant. The regression tests exercise both cases. The learner process-exit fixture now explicitly supplies usage counts to exercise the reconciliation boundary.

The service uses the same trusted SQLite database and generation-checked learner transactions as the [Phase 3 contract](PHASE3_SAFETY.md). Provider calls run outside transactions. No remote or paid backend is configured by default. Existing clients can keep using the routing API. For a fixed policy set `create_app(..., frozen=True)`. This forces PriceAwareFixed, disables exploration, rejects other policy overrides, and records feedback without updating learners. A frozen decision remains excluded from training after reopening in research mode. The normal research configuration updates model estimates but locks automatic arbiter switching off. Neither mode accepts promotion commands from experimental monitors.

## Accounting contract

Send a stable opaque **Idempotency-Key** on chat requests. It is hashed, scoped by tenant and committed with the initial reservation. A repeat receives HTTP 409 with the existing decision ID. Look up the decision instead of redispatching. This is at-most-once dispatch per attempt within the same database. It cannot replay response text or reconstruct a lost token. Omitting the header submits an independent request. A standalone route call has no managed provider dispatch.

The API keeps the unrounded policy estimate, decision-time tariffs, per-attempt authorization, accounted amount against a configured budget, registry cost and verified invoice amount separate. For managed live calls each attempt holds the configured context window at the input rate plus requested maximum output tokens at the output rate, divided by one million. A 128K window can overreserve for a small request. A request may set **max_authorized_cost_usd** for the sum of attempted ceilings, including failures. **max_estimated_cost_usd** continues to filter on policy predictions only. Initial reservation and decision commit together. The next eligible fallback must obtain its own authorization. An authorization denial blocks provider I/O. A zero-cost registry entry assumes local execution with no per-token bill.

| Status | Meaning and valid transitions |
|---|---|
| reserved | Primary authorized before dispatch. Cancel or expire after 60 seconds only while still undispatched. |
| dispatched | Committed before entering the backend. A stale dispatch remains a liability until a verified receipt arrives. |
| unreconciled | Failed or timed out with unknown billing, or missing provider token counts. Keep the existing hold. |
| metered | Provider counts priced using decision-time rates. Replaces the hold when execution is saved. Quality feedback does not charge it again. |
| external | A standalone route reserves an estimate. Caller-attested feedback may meter usage, which is supported only under the trusted local threat model: an untrusted feedback writer could understate usage and free budget. Admin settlement is independent of feedback and wins if supplied first. |
| settled | An administrator has reconciled the charge against a verified receipt. This may include a zero invoice for a timeout. |
| released, canceled, expired | No billable attempt was sent. Dry completion after failed live attempts never cancels their holds. |

The administrator calls GET /v1/admin/charges to list unresolved liabilities including metered rows, POST /v1/admin/charges/expire to sweep unissued holds, or POST /v1/admin/charges/{decision_id}/cancel before dispatch. Expiry is also checked at startup and when routing. After timeout plus 60 seconds a dispatched charge can be reconciled, never automatically refunded. POST /v1/admin/charges/settle accepts a decision ID, zero-based attempt, opaque unique receipt and nonnegative amount_usd. Replaying the same tuple returns applied=false. Conflicting replacements and reuse of a receipt within a tenant fail. The administrator must authenticate invoices out of band. Do not send sensitive invoice contents. Inspect **charges** on the tenant-bound decision endpoint. The spend counter represents budget exposure including holds. Process-local feedback metrics are not a ledger.

## Limits and failure tests

A crash between dispatch and durable result cannot prove provider execution or recover usage automatically. Retry with the same key never sends a second request. No liability is forgiven merely because a timeout or crash occurred. The ledger records a confirmed charge even when it exceeds the authorization. Provider prices, tool fees, retries inside a provider, prompt accounting and delayed back-billing can exceed modeled ceilings. Later requests then face the updated exposure. SQLite REAL amounts are approximate. Provider verification, invoice ingestion, financial rounding, a multi-writer protocol and production authentication remain out of scope. An old pre-ledger DB cannot reconstruct historical attempts. Existing route-only records keep their prior feedback reconciliation path. Use a fresh DB for this protocol.

Run from the root after [setup](LOCAL_SETUP.md).

~~~powershell
python -m pytest --strict-markers -ra tests/test_settlement.py
python scripts/check_attempt_crashes.py
python scripts/check_crash_recovery.py
~~~

The first two use fake providers. The new subprocess harness kills workers before dispatch, immediately after dispatch authorization, within the execution and metering transaction, and after acknowledgment. It checks budget exposure, pending status, decision replay resistance, registry pricing, the monitor-only flag and checkpoint presence. The original nine boundaries cover learner ingestion and checkpointing. They do not prove provider settlement. The API tests add two timed-out attempts before success, late feedback after restart, competing reservations and receipts, explicit ceilings, dry runs and fixed routing. No paid call is needed.
