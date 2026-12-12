"""Real multi-backend LLM inference execution with timeout recovery and automatic fallback.

Clearly distinguishes:
  - `live_local_ollama`       : Real local open-weights LLM inference via Ollama HTTP API
  - `live_openai_compatible`  : Real HTTP inference via local vLLM/llama-server/LiteLLM or opt-in BYOK
  - `offline_dry_run`         : Explicit deterministic routing-only dry-run stub (never disguised as live)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Any, Dict, List, Optional, Sequence


@dataclass
class InferenceResult:
    model_name: str
    backend_model_id: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    execution_mode: str  # "live_local_ollama" | "live_openai_compatible" | "offline_dry_run"
    usage_estimated: bool = False
    finish_reason: str = "stop"
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    attempts: List[Dict[str, Any]] = field(default_factory=list)


class InferenceBackend(ABC):
    execution_mode: str = "offline_dry_run"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend is reachable/configured."""

    @abstractmethod
    def generate(
        self,
        model_name: str,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        timeout_s: float = 30.0,
    ) -> InferenceResult:
        """Execute a chat completion and return real text, tokens, and latency."""


class OllamaBackend(InferenceBackend):
    """Local Ollama inference backend (http://127.0.0.1:11434) supporting multi-model mapping."""

    execution_mode = "live_local_ollama"

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_map: Optional[Dict[str, str]] = None,
        timeout_s: float = 45.0,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.options = dict(options or {})
        self.base_url = (base_url or os.environ.get("ROUTEFORGE_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model_map = dict(model_map or {})
        self.timeout_s = float(timeout_s)

    def list_installed_models(self) -> List[str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    def is_available(self) -> bool:
        return len(self.list_installed_models()) > 0

    def resolve_model_id(self, model_name: str) -> str:
        if model_name in self.model_map:
            return self.model_map[model_name]
        return model_name

    def generate(
        self,
        model_name: str,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        timeout_s: float = 45.0,
    ) -> InferenceResult:
        backend_id = self.resolve_model_id(model_name)
        payload = json.dumps(
            {
                "model": backend_id,
                "messages": list(messages),
                "stream": False,
                "options": {
                    **self.options,
                    "num_predict": int(max_tokens),
                    "temperature": float(temperature),
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        content = str(body.get("message", {}).get("content", ""))
        prompt_count, output_count = body.get("prompt_eval_count"), body.get("eval_count")
        p_tok = int(prompt_count) if prompt_count is not None else max(1, sum(len(m["content"]) for m in messages) // 4)
        c_tok = int(output_count) if output_count is not None else max(1, len(content) // 4)
        if min(p_tok, c_tok) < 0:
            raise ValueError("Invalid negative token usage")
        return InferenceResult(
            usage_estimated=prompt_count is None or output_count is None,
            model_name=model_name,
            backend_model_id=backend_id,
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=round(dt_ms, 2),
            execution_mode=self.execution_mode,
            finish_reason=str(body.get("done_reason", "stop")),
        )


class OpenAICompatibleBackend(InferenceBackend):
    """Generic OpenAI-compatible HTTP backend (local vLLM, llama-server, LiteLLM, or opt-in BYOK)."""

    execution_mode = "live_openai_compatible"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_map: Optional[Dict[str, str]] = None,
        timeout_s: float = 45.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("ROUTEFORGE_OPENAI_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("ROUTEFORGE_OPENAI_API_KEY", "")
        self.model_map = dict(model_map or {})
        self.timeout_s = float(timeout_s)

    def is_available(self) -> bool:
        return bool(self.base_url)

    def generate(
        self,
        model_name: str,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        timeout_s: float = 45.0,
    ) -> InferenceResult:
        if not self.base_url:
            raise RuntimeError("OpenAI-compatible base_url is not configured")
        backend_id = self.model_map.get(model_name, model_name)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps(
            {
                "model": backend_id,
                "messages": list(messages),
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        choice = body["choices"][0]
        content = str(choice["message"]["content"])
        usage = body.get("usage", {})
        prompt_count, output_count = usage.get("prompt_tokens"), usage.get("completion_tokens")
        p_tok = int(prompt_count) if prompt_count is not None else max(1, sum(len(m["content"]) for m in messages) // 4)
        c_tok = int(output_count) if output_count is not None else max(1, len(content) // 4)
        if min(p_tok, c_tok) < 0:
            raise ValueError("Invalid negative token usage")
        return InferenceResult(
            usage_estimated=prompt_count is None or output_count is None,
            model_name=model_name,
            backend_model_id=backend_id,
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=round(dt_ms, 2),
            execution_mode=self.execution_mode,
            finish_reason=str(choice.get("finish_reason", "stop")),
        )


class OfflineDryRunBackend(InferenceBackend):
    """Explicit offline routing-only stub (never disguised as live model execution)."""

    execution_mode = "offline_dry_run"

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        model_name: str,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        timeout_s: float = 1.0,
    ) -> InferenceResult:
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        p_tok = max(1, len(prompt_text) // 4)
        content = (
            f"[RouteForge Offline Dry-Run | Selected Model: {model_name}]. "
            "No live LLM backend configured; attach OllamaBackend or OpenAICompatibleBackend for real execution."
        )
        return InferenceResult(
            model_name=model_name,
            backend_model_id=model_name,
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=36,
            total_tokens=p_tok + 36,
            latency_ms=0.1,
            execution_mode=self.execution_mode,
            finish_reason="stop",
        )


class InferenceFailure(RuntimeError):
    def __init__(self, attempts):
        super().__init__("All routed backends failed")
        self.attempts = attempts


class RoutedInferenceExecutor:
    """Dispatches routed models to registered live backends with automatic fallback on timeout/outage."""

    def __init__(
        self,
        model_backends: Optional[Dict[str, InferenceBackend]] = None,
        default_backend: Optional[InferenceBackend] = None,
        fallback_to_dry_run: bool = False,
    ) -> None:
        self.model_backends: Dict[str, InferenceBackend] = dict(model_backends or {})
        self.default_backend: InferenceBackend = default_backend or OfflineDryRunBackend()
        self.fallback_to_dry_run = bool(fallback_to_dry_run)

    def register_backend(self, model_name: str, backend: InferenceBackend) -> None:
        self.model_backends[model_name] = backend

    def has_live_backend(self, model_name: str) -> bool:
        b = self.model_backends.get(model_name, self.default_backend)
        return b.execution_mode != "offline_dry_run"

    def execute_with_fallback(
        self,
        ranked_models: Sequence[str],
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        timeout_s: float = 45.0,
        force_dry_run: bool = False,
        authorize: Optional[Callable[[int, str], None]] = None,
        on_failure: Optional[Callable[[int, str], None]] = None,
    ) -> InferenceResult:
        if not ranked_models:
            raise ValueError("ranked_models must be non-empty")

        if force_dry_run:
            if authorize:
                authorize(0, ranked_models[0])
            return OfflineDryRunBackend().generate(ranked_models[0], messages, max_tokens, temperature)

        attempts: List[Dict[str, Any]] = []
        primary = ranked_models[0]
        last_err: Optional[str] = None

        for idx, m in enumerate(ranked_models):
            backend = self.model_backends.get(m, self.default_backend)
            # Ledger failures must abort the chain, never masquerade as provider failures.
            if authorize:
                authorize(idx, m)
            try:
                res = backend.generate(m, messages, max_tokens=max_tokens, temperature=temperature, timeout_s=timeout_s)
                if res.model_name != m or min(res.prompt_tokens, res.completion_tokens) < 0:
                    raise ValueError("Invalid response identity or usage")
                attempts.append({"model": m, "execution_mode": res.execution_mode, "ok": True, "latency_ms": res.latency_ms})
                res.attempts = attempts
                if idx > 0:
                    res.fallback_used = True
                    res.fallback_reason = f"primary_{primary}_failed:{last_err}"
                return res
            except Exception as exc:
                last_err = type(exc).__name__
                if on_failure:
                    on_failure(idx, last_err)
                attempts.append({"model": m, "execution_mode": backend.execution_mode, "ok": False, "error": last_err})

        if self.fallback_to_dry_run:
            res = OfflineDryRunBackend().generate(primary, messages, max_tokens, temperature)
            res.fallback_used = True
            res.fallback_reason = f"all_live_backends_failed:{last_err}"
            res.attempts = attempts
            return res

        raise InferenceFailure(attempts)
