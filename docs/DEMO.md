# Three-minute local walkthrough

Verified December 12, 2026 with `v0.3.0`, Ollama 0.17.7, and both Qwen2.5 tags (`qwen2.5:0.5b` and `qwen2.5:1.5b`) on CPU: the frozen server answered `4` from `qwen2.5:1.5b` without fallback, and the smoke test showed an `HTTPError` on `qwen2.5:0.5b`, a correct `4` from the fallback, and delayed feedback credited to `qwen2.5:1.5b` after restart. Your outputs and latencies may differ; show what actually happens.

Run [local setup](LOCAL_SETUP.md) first. Use PowerShell from the repository root with the project environment on `PATH` in both terminals, Ollama running on loopback, and only a disposable local database. No download is part of the demo.

### 0:00–0:35 · Start frozen serving

~~~powershell
ollama list
python scripts/serve_local.py --db demo-recording.sqlite3
~~~

In the second terminal:

~~~powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/ready"
(Invoke-RestMethod "$base/v1/models").data | Select-Object id,available,live_backend_attached
~~~

Show the installed Qwen2.5 0.5B and 1.5B tags, the frozen routing mode, and `automatic_switching: false`. Explain that the launcher uses a synthetic warm start and zero registry tariffs, and that frozen routing respects current eligibility and prices without mutating learned parameters.

### 0:35–1:10 · Execute a real request

~~~powershell
$headers = @{"X-API-Key"="rf-demo-user-key"; "Idempotency-Key"=[guid]::NewGuid().ToString()}
$body = @{
  messages = @(@{role="user"; content="What is 2 + 2? Return only the integer."})
  local_only = $true
  temperature = 0
  max_tokens = 16
  timeout_s = 120
} | ConvertTo-Json -Depth 4
$r = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $headers -ContentType "application/json" -Body $body
$r.choices[0].message.content
$r.routeforge | Select-Object executed_model,execution_mode,fallback_used
$r.routeforge.attempts
$r.usage
~~~

Point out the selected attempt, actual responder, and real token usage. Keep signed decision tokens off screen.

### 1:10–2:00 · Exercise fallback and restart

~~~powershell
python scripts/serve_local.py --smoke
~~~

This separate smoke test runs in **research mode** on a temporary database so it demonstrates one transactional learner update (the frozen server above never updates). It maps the first model to an intentionally absent backend ID, falls back to real Ollama inference on `qwen2.5:1.5b`, closes the store, restarts against the same SQLite file, and submits signed feedback credited strictly to the responder. Separate process harnesses (`check_crash_recovery.py` and `check_attempt_crashes.py`) test 13 forced-process-exit crash stages.

### 2:00–3:00 · Explain the audit findings and honest scope

Open [Studio](http://127.0.0.1:8000/studio/) and explicitly label it as **archived research**, not live telemetry:
* Out of 1,000 expected challenger results, 350 wins and only 65 losses are reported (`84.34%` apparent vs. `35%` true accuracy). The sharp identification interval crosses zero, so RouteForge abstains rather than switching blindly.
* Across 1,020 cached replay comparisons, paid adaptation did not beat the strongest frozen control, and on the external AutoBench panel greedy updates cost ~13× more than fixed routing.
* Close by pointing to [RouteForge-X](research/ROUTEFORGE_X_REPORT.md): a follow-up external audit on SPROUT and LLMRouterBench confirmed modest savings over a fixed model mixture but no superiority over CARROT-kNN or Avengers-Pro and 7/10 unseen-dataset transfer failures—justifying stopping algorithm search rather than overclaiming.

Stop the local server with `Ctrl+C`. Never use public demo credentials for real tenants or expose them off `127.0.0.1`.
