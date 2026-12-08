"""Security, authentication, signed feedback binding, idempotency, rate limiting & redaction.

Adopts production lessons from vLLM Semantic Router Issue #1452/#2753:
  - Feedback ingestion MUST be authenticated and bound to genuine, signed decision IDs.
  - Idempotency keys prevent duplicate feedback replay amplification.
  - Per-principal sliding-window rate limits prevent feedback flooding / DoS.
  - Raw prompts are redacted / hashed by default; secrets (API keys, tokens) are scrubbed.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Set, Tuple


_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{16,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{20,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\.\-_]{16,})", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}['\"]?)", re.IGNORECASE),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
]


def redact_text(text: str) -> str:
    """Scrub potential credentials, bearer tokens, and emails from log/audit strings."""
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def prompt_fingerprint(text: str) -> str:
    """Privacy-preserving SHA256 digest of a prompt (avoids storing raw prompt text by default)."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:24]


@dataclass
class AuthPrincipal:
    principal_id: str
    role: str  # "user" | "feedback_writer" | "admin"
    tenant_id: str = "default"


class SecurityManager:
    """In-memory security gate for API auth, signed decision tokens, idempotency & rate limits."""

    def __init__(
        self,
        signing_secret: str = "routeforge-local-dev-secret-change-in-prod",
        api_keys: Optional[Dict[str, AuthPrincipal]] = None,
        rate_limit_per_minute: int = 120,
        max_prompt_chars: int = 64_000,
    ) -> None:
        self._secret = signing_secret.encode("utf-8")
        self._api_keys: Dict[str, AuthPrincipal] = api_keys or {
            "rf-demo-user-key": AuthPrincipal("demo-user", "user", "default"),
            "rf-demo-feedback-key": AuthPrincipal("demo-evaluator", "feedback_writer", "default"),
            "rf-demo-admin-key": AuthPrincipal("demo-admin", "admin", "default"),
        }
        self.rate_limit_per_minute = rate_limit_per_minute
        self.max_prompt_chars = max_prompt_chars

        self._rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._seen_idempotency_keys: Set[str] = set()
        self._issued_decisions: Dict[str, Dict[str, str]] = {}

    def authenticate(self, api_key: Optional[str], required_roles: Optional[Set[str]] = None) -> AuthPrincipal:
        if not api_key or api_key not in self._api_keys:
            raise PermissionError("Invalid or missing API key.")
        principal = self._api_keys[api_key]
        if required_roles and principal.role not in required_roles:
            raise PermissionError(f"Role '{principal.role}' is not authorized for this action.")
        return principal

    def check_rate_limit(self, principal_id: str, now: Optional[float] = None) -> None:
        t = now if now is not None else time.monotonic()
        bucket = self._rate_buckets[principal_id]
        cutoff = t - 60.0
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.rate_limit_per_minute:
            raise RuntimeError(f"Rate limit exceeded for principal '{principal_id}'.")
        bucket.append(t)

    def validate_prompt_size(self, text: str) -> None:
        if len(text) > self.max_prompt_chars:
            raise ValueError(f"Prompt length {len(text)} exceeds limit {self.max_prompt_chars}.")

    def issue_decision_token(self, decision_id: str, model_name: str, tenant_id: str) -> str:
        """Bind a genuine decision ID + selected model + tenant with an HMAC-SHA256 signature."""
        self._issued_decisions[decision_id] = {"model_name": model_name, "tenant_id": tenant_id}
        msg = f"{decision_id}:{model_name}:{tenant_id}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_feedback_binding(
        self,
        decision_id: str,
        model_name: str,
        tenant_id: str,
        decision_token: str,
        idempotency_key: str,
    ) -> Tuple[bool, str]:
        """Verify feedback is bound to a real decision, matches model/tenant, and is non-duplicate."""
        if not idempotency_key or len(idempotency_key) < 4:
            return False, "missing_or_short_idempotency_key"
        if idempotency_key in self._seen_idempotency_keys:
            return False, "duplicate_idempotency_key"
        rec = self._issued_decisions.get(decision_id)
        if rec is None:
            return False, "unknown_decision_id"
        if rec["model_name"] != model_name:
            return False, "model_binding_mismatch"
        if rec["tenant_id"] != tenant_id:
            return False, "tenant_isolation_violation"
        expected = hmac.new(
            self._secret, f"{decision_id}:{model_name}:{tenant_id}".encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, decision_token):
            return False, "invalid_decision_token"
        self._seen_idempotency_keys.add(idempotency_key)
        return True, "ok"
