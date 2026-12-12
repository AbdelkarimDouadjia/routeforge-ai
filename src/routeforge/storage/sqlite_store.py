"""Durable SQLite (WAL) persistence for RouteForge decisions, exactly-once feedback,
versioned policy checkpoints, and per-tenant spend budgets.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import pickle
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from routeforge.policies.base import DecisionEvent
from routeforge.storage.settlement import Ledger


class SQLiteRouteForgeStore:
    """Thread-safe SQLite WAL persistence backend with atomic exactly-once feedback guarantees."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    @contextmanager
    def transaction(self):
        """Nested operations share one commit boundary under the connection lock."""
        with self._lock:
            if self._conn.in_transaction:
                yield
                return
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                yield

    def load_runtime(self):
        with self._lock:
            row = self._conn.execute("SELECT generation, payload FROM runtime WHERE id=1").fetchone()
            return tuple(row) if row else (0, None)

    def save_runtime(self, generation, payload):
        with self.transaction():
            if generation == 0:
                self._conn.execute("INSERT INTO runtime VALUES (1, 1, ?)", (payload,))
            else:
                changed = self._conn.execute(
                    "UPDATE runtime SET payload=?, generation=generation+1 WHERE id=1 AND generation=?",
                    (payload, generation),
                )
                if changed.rowcount != 1:
                    raise RuntimeError("Stale learner state. Reopen with one writer.")

    def record_execution(self, decision_id, execution):
        with self.transaction():
            self._conn.execute("INSERT INTO executions VALUES (?, ?)", (decision_id, json.dumps(execution)))

    def mark_quarantined(self, decision_id):
        with self.transaction():
            self._conn.execute("UPDATE feedback_events SET quarantined=1 WHERE decision_id=?", (decision_id,))
            self._conn.execute("UPDATE decisions SET feedback_quarantined=1 WHERE decision_id=?", (decision_id,))

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    decision_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    prompt_sha256 TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    model_index INTEGER NOT NULL,
                    propensity REAL NOT NULL,
                    policy_name TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_mode TEXT NOT NULL,
                    assigned_strategy TEXT NOT NULL,
                    strategy_propensity REAL NOT NULL,
                    pricing_snapshot_json TEXT NOT NULL,
                    objective_weights_json TEXT NOT NULL,
                    predicted_quality_chosen REAL NOT NULL,
                    predicted_cost_chosen REAL NOT NULL,
                    predicted_utility_chosen REAL NOT NULL,
                    feature_blob BLOB NOT NULL,
                    record_json TEXT NOT NULL,
                    feedback_received INTEGER NOT NULL DEFAULT 0,
                    observed_quality REAL,
                    observed_cost_usd REAL,
                    feedback_quarantined INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_tenant ON decisions(tenant_id, created_at);

                CREATE TABLE IF NOT EXISTS runtime (
                    id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL, payload BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS executions (
                    decision_id TEXT PRIMARY KEY REFERENCES decisions(decision_id), payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    tenant_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL,
                    observed_quality REAL NOT NULL,
                    observed_input_tokens REAL NOT NULL,
                    observed_output_tokens REAL NOT NULL,
                    observed_cost_usd REAL NOT NULL,
                    feedback_source TEXT NOT NULL,
                    quarantined INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(decision_id) REFERENCES decisions(decision_id)
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    version_id TEXT PRIMARY KEY,
                    policy_name TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    state_blob BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tenant_budgets (
                    tenant_id TEXT PRIMARY KEY,
                    max_spend_usd REAL NOT NULL,
                    spent_usd REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Tenant Budgets ----------

    def set_tenant_budget(self, tenant_id: str, max_spend_usd: float) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO tenant_budgets (tenant_id, max_spend_usd, spent_usd, updated_at)
                VALUES (?, ?, 0.0, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET max_spend_usd = excluded.max_spend_usd, updated_at = excluded.updated_at
                """,
                (tenant_id, float(max_spend_usd), time.time()),
            )
            # Standalone stores used for historical replays may have no ledger.
            if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='charges'").fetchone():
                Ledger.adopt_outstanding(self, tenant_id)

    def get_tenant_budget(self, tenant_id: str) -> Optional[Dict[str, float]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT max_spend_usd, spent_usd FROM tenant_budgets WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "max_spend_usd": float(row["max_spend_usd"]),
                "spent_usd": float(row["spent_usd"]),
                "remaining_usd": max(0.0, float(row["max_spend_usd"]) - float(row["spent_usd"])),
            }

    def check_and_reserve_budget(self, tenant_id: str, estimated_cost_usd: float) -> Tuple[bool, Optional[Dict[str, float]]]:
        """Atomically verify tenant remaining budget and reserve estimated cost."""
        with self.transaction():
            row = self._conn.execute(
                "SELECT max_spend_usd, spent_usd FROM tenant_budgets WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            if row is None:
                return True, None
            max_b = float(row["max_spend_usd"])
            spent = float(row["spent_usd"])
            if spent + estimated_cost_usd > max_b + 1e-12:
                return False, {
                    "max_spend_usd": max_b,
                    "spent_usd": spent,
                    "remaining_usd": max(0.0, max_b - spent),
                    "requested_usd": float(estimated_cost_usd),
                }
            self._conn.execute(
                "UPDATE tenant_budgets SET spent_usd = spent_usd + ?, updated_at = ? WHERE tenant_id = ?",
                (float(estimated_cost_usd), time.time(), tenant_id),
            )
            return True, {"max_spend_usd": max_b, "spent_usd": spent + estimated_cost_usd}

    def reconcile_budget_delta(self, tenant_id: str, estimated_cost_usd: float, actual_cost_usd: float) -> None:
        delta = float(actual_cost_usd - estimated_cost_usd)
        with self.transaction():
            self._conn.execute(
                "UPDATE tenant_budgets SET spent_usd = MAX(0.0, spent_usd + ?), updated_at = ? WHERE tenant_id = ?",
                (delta, time.time(), tenant_id),
            )

    # ---------- Decisions ----------

    def save_decision(
        self,
        record: Dict[str, Any],
        feature_vec: np.ndarray,
        event: DecisionEvent,
    ) -> None:
        clean_rec = {k: v for k, v in record.items() if not k.startswith("_")}
        feat_blob = np.asarray(feature_vec, dtype=np.float64).tobytes()
        snap_json = json.dumps({k: [v[0], v[1]] for k, v in event.pricing_snapshot.items()})
        weights_json = json.dumps(list(event.objective_weights))
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO decisions (
                    decision_id, tenant_id, trace_id, created_at, prompt_sha256,
                    selected_model, model_index, propensity, policy_name, policy_version,
                    policy_mode, assigned_strategy, strategy_propensity, pricing_snapshot_json,
                    objective_weights_json, predicted_quality_chosen, predicted_cost_chosen,
                    predicted_utility_chosen, feature_blob, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.decision_id,
                    event.tenant_id,
                    str(clean_rec["trace_id"]),
                    float(event.decision_timestamp),
                    str(clean_rec["prompt_sha256"]),
                    event.selected_model_name,
                    int(event.selected_model_index),
                    float(event.model_propensity),
                    event.policy_name,
                    event.policy_version,
                    str(clean_rec["policy_mode"]),
                    event.assigned_strategy,
                    float(event.strategy_propensity),
                    snap_json,
                    weights_json,
                    float(event.predicted_quality_chosen),
                    float(event.predicted_cost_chosen),
                    float(event.predicted_utility_chosen),
                    feat_blob,
                    json.dumps(clean_rec),
                ),
            )

    def get_decision(self, decision_id: str) -> Optional[Tuple[Dict[str, Any], np.ndarray, DecisionEvent]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if row is None:
                return None
            rec = json.loads(row["record_json"])
            execution = self._conn.execute(
                "SELECT payload FROM executions WHERE decision_id=?", (decision_id,)
            ).fetchone()
            if execution:
                rec["execution"] = json.loads(execution[0])
            rec["feedback_received"] = bool(row["feedback_received"])
            rec["observed_quality"] = row["observed_quality"]
            rec["observed_cost_usd"] = row["observed_cost_usd"]
            rec["feedback_quarantined"] = bool(row["feedback_quarantined"])
            feat = np.frombuffer(row["feature_blob"], dtype=np.float64).copy()
            snap_raw = json.loads(row["pricing_snapshot_json"])
            snap = {k: (float(v[0]), float(v[1])) for k, v in snap_raw.items()}
            w = json.loads(row["objective_weights_json"])
            ev = DecisionEvent(
                decision_id=row["decision_id"],
                tenant_id=row["tenant_id"],
                decision_timestamp=float(row["created_at"]),
                policy_name=row["policy_name"],
                policy_version=row["policy_version"],
                assigned_strategy=row["assigned_strategy"],
                strategy_propensity=float(row["strategy_propensity"]),
                selected_model_index=int(row["model_index"]),
                selected_model_name=row["selected_model"],
                model_propensity=float(row["propensity"]),
                conditional_model_propensity=float(rec.get("conditional_model_propensity", row["propensity"])),
                eligible_indices=tuple(rec.get("eligible_indices", [])),
                pricing_snapshot=snap,
                objective_weights=(float(w[0]), float(w[1]), float(w[2])),
                predicted_quality_chosen=float(row["predicted_quality_chosen"]),
                predicted_cost_chosen=float(row["predicted_cost_chosen"]),
                predicted_utility_chosen=float(row["predicted_utility_chosen"]),
            )
            return rec, feat, ev

    def record_feedback_atomic(
        self,
        decision_id: str,
        tenant_id: str,
        idempotency_key: str,
        observed_quality: float,
        observed_input_tokens: float,
        observed_output_tokens: float,
        observed_cost_usd: float,
        feedback_source: str,
        quarantined: bool,
    ) -> Tuple[bool, str]:
        """Atomically insert feedback enforcing exactly-once per decision_id AND idempotency_key."""
        with self._lock:
            try:
                with self.transaction():
                    self._conn.execute(
                        """
                        INSERT INTO feedback_events (
                            decision_id, tenant_id, idempotency_key, created_at,
                            observed_quality, observed_input_tokens, observed_output_tokens,
                            observed_cost_usd, feedback_source, quarantined
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            decision_id,
                            tenant_id,
                            idempotency_key,
                            time.time(),
                            float(observed_quality),
                            float(observed_input_tokens),
                            float(observed_output_tokens),
                            float(observed_cost_usd),
                            feedback_source,
                            int(quarantined),
                        ),
                    )
                    self._conn.execute(
                        """
                        UPDATE decisions
                        SET feedback_received = 1,
                            observed_quality = ?,
                            observed_cost_usd = ?,
                            feedback_quarantined = ?
                        WHERE decision_id = ?
                        """,
                        (float(observed_quality), float(observed_cost_usd), int(quarantined), decision_id),
                    )
                return True, "ok"
            except sqlite3.IntegrityError as exc:
                msg = str(exc).lower()
                if "idempotency_key" in msg:
                    return False, "duplicate_idempotency_key"
                if "decision_id" in msg:
                    return False, "duplicate_decision_feedback"
                return False, f"integrity_error:{msg}"

    def count_feedback(self):
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM feedback_events").fetchone()[0]

    def count_decisions(self, tenant_id: Optional[str] = None) -> int:
        with self._lock:
            if tenant_id:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM decisions WHERE tenant_id = ?", (tenant_id,)).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM decisions").fetchone()
            return int(row["c"])

    # ---------- Durable Checkpoints ----------

    def save_checkpoint(self, version_id: str, policy_name: str, step: int, mode: str, state: Dict[str, object]) -> None:
        blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        with self.transaction():
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (version_id, policy_name, step, mode, created_at, state_blob)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (version_id, policy_name, int(step), mode, time.time(), blob),
            )

    def load_checkpoint(self, version_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_blob FROM checkpoints WHERE version_id = ?",
                (version_id,),
            ).fetchone()
            if row is None:
                return None
            return pickle.loads(row["state_blob"])

    def list_checkpoints(self) -> List[Dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT version_id, policy_name, step, mode, created_at FROM checkpoints ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]
