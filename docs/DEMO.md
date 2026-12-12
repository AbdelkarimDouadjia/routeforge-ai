# Three-minute local walkthrough

Verified December 12, 2026 with v0.3.0, Ollama 0.17.7 and both Qwen2.5 tags on CPU: the frozen server answered `4` from `qwen2.5:1.5b` without fallback, the smoke test showed an HTTPError on `qwen2.5:0.5b`, a correct `4` from the fallback and feedback credited to `qwen2.5:1.5b` after restart. Your outputs and latencies may differ. Show what actually happens.

Run [setup](LOCAL_SETUP.md) first. Use PowerShell from the repository root with the project environment on PATH in both terminals. Start Ollama on loopback. Check the two installed models and rehearse before recording. Use only a disposable local database. No download is part of the demo.

### 0:00–0:35 · Start frozen serving

~~~powershell
ollama list
python scripts/serve_local.py --db demo-recording.sqlite3
~~~

In the second terminal run the following.

~~~powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/ready"
(Invoke-RestMethod "$base/v1/models").data | Select-Object id,available,live_backend_attached
~~~

Show the installed Qwen2.5 0.5B and 1.5B tags. Read the actual routing mode and automatic switching flag. Explain that the launcher uses a synthetic warm start and zero registry tariffs. Inference still consumes CPU time. The frozen policy uses current eligibility and price estimates without changing its learned parameters.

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

Point out the selected attempt, actual responder and usage. Keep signed decision tokens off screen. Do not claim a particular answer until the request finishes.

### 1:10–2:05 · Exercise fallback and restart

~~~powershell
python scripts/serve_local.py --smoke
~~~

This separate smoke test runs in **research mode** on a temporary database, so it shows one learner update. The frozen server above never updates. It maps the first model to an intentionally absent backend ID. The second answer is real Ollama inference. Show the failed and successful attempts, actual output and exact-match score. The harness closes the store, creates another application against the same file and submits signed feedback. Compare the evaluated model with the executed model. A failed model receives no answer-quality label. Explain that this tests application restart, while the independent crash harnesses terminate processes. The frozen server remains unchanged. If a call fails, show the error and check model tags, free memory and loopback connectivity.

### 2:05–3:00 · Explain the decision

Open [Studio](http://127.0.0.1:8000/studio/). Clearly label this view as archived research. Out of 1,000 expected challenger results, 350 wins and only 65 losses are reported. The apparent 84.34% beats a 50% comparator while true quality is 35%. The identification range crosses zero. Abstain because the sign is unknown without additional assumptions. An independent audit can help, but repeated biased grades can agree and still be wrong.

Close with the failed external screen and the cost of the greedy policy. No automated change follows. Stop the local server with Ctrl+C. Never use public demo credentials for real tenants.
