"""Durable per-attempt authorization. Provider I/O is outside every transaction."""
from __future__ import annotations

import math
import time


class SettlementConflict(ValueError):
    """The caller must inspect the existing authorization before proceeding."""


class Ledger:
    def __init__(self, store):
        self.store = store
        self.db = store._conn
        with store.transaction():
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS charges (
                    decision_id TEXT NOT NULL REFERENCES decisions(decision_id),
                    attempt INTEGER NOT NULL,
                    tenant TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    authorized_usd REAL NOT NULL,
                    accounted_usd REAL NOT NULL,
                    registry_usd REAL,
                    invoiced_usd REAL,
                    error TEXT,
                    deadline REAL,
                    request_key TEXT,
                    receipt TEXT,
                    PRIMARY KEY(decision_id, attempt),
                    UNIQUE(tenant, request_key),
                    UNIQUE(tenant, receipt)
                )
            """)
            self.db.execute("CREATE INDEX IF NOT EXISTS unresolved ON charges(status, deadline)")
            # Repair open pre-budget charges from earlier single-writer releases.
            for row in self.db.execute("SELECT tenant_id FROM tenant_budgets").fetchall():
                self.adopt_outstanding(store, row[0])

    @staticmethod
    def adopt_outstanding(store, tenant):
        """Attach unaccounted open obligations inside the budget transaction."""
        db = store._conn
        rows = db.execute("""
            SELECT decision_id, attempt,
                   CASE WHEN status='metered' THEN registry_usd ELSE authorized_usd END AS exposure
            FROM charges
            WHERE tenant=? AND accounted_usd=0 AND
                  status IN ('reserved','external','dispatched','unreconciled','metered')
        """, (tenant,)).fetchall()
        for row in rows:
            if row["exposure"] > 0:
                store.reconcile_budget_delta(tenant, 0., row["exposure"])
                db.execute("UPDATE charges SET accounted_usd=? WHERE decision_id=? AND attempt=?",
                           (row["exposure"], row["decision_id"], row["attempt"]))

    def lookup(self, tenant, key):
        with self.store.transaction():
            row = self.db.execute(
                "SELECT decision_id FROM charges WHERE tenant=? AND request_key=?", (tenant, key)
            ).fetchone()
            return row[0] if row else None

    def open(self, record, authorization, key=None):
        """Called inside the decision transaction, after the initial budget debit."""
        self.db.execute("""
            INSERT INTO charges(decision_id, attempt, tenant, model, status, authorized_usd,
                                accounted_usd, deadline, request_key)
            VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?)
        """, (record["decision_id"], record["tenant_id"], record["selected_model"],
              "reserved" if record["requires_execution"] else "external", authorization,
              record["reserved_usd"], time.time()+60 if record["requires_execution"] else None, key))

    def _row(self, did, attempt):
        row = self.db.execute(
            "SELECT * FROM charges WHERE decision_id=? AND attempt=?", (did, attempt)
        ).fetchone()
        if row is None:
            raise SettlementConflict("unknown_charge")
        return row

    def dispatch(self, did, attempt, model, ceiling, maximum, timeout):
        """Commit a hold before sending. A fallback never spends the primary's hold."""
        with self.store.transaction():
            first = self._row(did, 0)
            if attempt == 0:
                if first["status"] != "reserved" or first["deadline"] <= time.time() or first["model"] != model:
                    raise SettlementConflict("authorization_inactive")
            else:
                previous = self._row(did, attempt-1)
                if previous["status"] not in ("unreconciled", "settled") or not previous["error"]:
                    raise SettlementConflict("previous_attempt_not_failed")
                total = self.db.execute(
                    "SELECT SUM(authorized_usd) FROM charges WHERE decision_id=?", (did,)
                ).fetchone()[0]
                if maximum is not None and total + ceiling > maximum:
                    raise SettlementConflict("request_authorization_exhausted")
                ok, info = self.store.check_and_reserve_budget(first["tenant"], ceiling)
                if not ok:
                    raise SettlementConflict("tenant_budget_exceeded")
                self.db.execute("""
                    INSERT INTO charges(decision_id, attempt, tenant, model, status, authorized_usd, accounted_usd)
                    VALUES (?, ?, ?, ?, 'reserved', ?, ?)
                """, (did, attempt, first["tenant"], model, ceiling, ceiling if info else 0.0))
            self.db.execute("""
                UPDATE charges SET status='dispatched', deadline=? WHERE decision_id=? AND attempt=?
            """, (time.time()+timeout+60, did, attempt))

    def failure(self, did, attempt, error):
        with self.store.transaction():
            self.db.execute("""
                UPDATE charges SET status='unreconciled', error=?
                WHERE decision_id=? AND attempt=? AND status='dispatched'
            """, (error, did, attempt))

    def _adjust(self, row, amount):
        if not math.isfinite(amount) or amount < 0:
            raise SettlementConflict("invalid_charge")
        # No debit exists when a tenant budget was not configured at observation time.
        if self.store.get_tenant_budget(row["tenant"]) is None:
            return 0.0
        self.store.reconcile_budget_delta(row["tenant"], row["accounted_usd"], amount)
        return amount

    def meter(self, did, attempt, amount, estimated=False, dry=False):
        """One commit with the response trace. Estimates never discharge a hold."""
        with self.store.transaction():
            row = self._row(did, attempt)
            if row["status"] == "settled":
                # A verified external receipt can arrive before optional quality feedback.
                return
            if row["status"] not in ("external", "dispatched"):
                raise SettlementConflict("attempt_not_billable")
            status = "released" if dry else ("unreconciled" if estimated else "metered")
            debit = row["accounted_usd"] if estimated and not dry else self._adjust(row, amount)
            self.db.execute("""
                UPDATE charges SET status=?, registry_usd=?, accounted_usd=? WHERE decision_id=? AND attempt=?
            """, (status, amount, debit, did, attempt))

    def settle(self, did, attempt, receipt, amount):
        """Reconcile a verified invoice, including zero-cost timeout receipts."""
        with self.store.transaction():
            row = self._row(did, attempt)
            if row["receipt"] == receipt and row["invoiced_usd"] == amount:
                return False
            stale = row["status"] == "dispatched" and row["deadline"] <= time.time()
            if row["status"] not in ("external", "metered", "unreconciled") and not stale:
                raise SettlementConflict("not_settleable")
            if self.db.execute("SELECT 1 FROM charges WHERE tenant=? AND receipt=?",
                               (row["tenant"], receipt)).fetchone():
                raise SettlementConflict("receipt_already_applied")
            debit = self._adjust(row, amount)
            self.db.execute("""
                UPDATE charges SET status='settled', receipt=?, invoiced_usd=?, accounted_usd=?
                WHERE decision_id=? AND attempt=?
            """, (receipt, amount, debit, did, attempt))
            return True

    def cancel(self, did, expired=False):
        with self.store.transaction():
            row = self._row(did, 0)
            if row["status"] != "reserved":
                raise SettlementConflict("dispatch_not_excluded")
            if expired and row["deadline"] > time.time():
                raise SettlementConflict("not_expired")
            self._adjust(row, 0)
            self.db.execute("""
                UPDATE charges SET status=?, accounted_usd=0 WHERE decision_id=? AND attempt=0
            """, ("expired" if expired else "canceled", did))

    def expire(self):
        with self.store.transaction():
            stale = self.db.execute(
                "SELECT decision_id FROM charges WHERE status='reserved' AND deadline<=?", (time.time(),)
            ).fetchall()
            for row in stale:
                self.cancel(row[0], expired=True)
            return len(stale)

    def report(self, did=None):
        with self.store.transaction():
            query = """SELECT decision_id, attempt, tenant, model, status, authorized_usd,
                        accounted_usd, registry_usd, invoiced_usd, error, deadline FROM charges """
            if did is not None:
                rows = self.db.execute(query+"WHERE decision_id=? ORDER BY attempt", (did,))
            else:
                rows = self.db.execute(query+"""WHERE status NOT IN ('settled','released','expired','canceled')
                                                ORDER BY decision_id, attempt""")
            return [dict(row) for row in rows]
