# Windows recovery and local operation

The recovery machine ran Windows 11 Pro build 26300, an i7-8550U with eight logical threads, about 24 GiB RAM and an MX130 with 2 GiB VRAM. Initial free space was about 34 GiB on F and 11 GiB on C. Use CPU inference. Default Ollama loading failed here with runner exit status 2. Two threads, no GPU offload and a 1,024-token context worked.

From the repository root in PowerShell, with Python 3.12 and uv on PATH, run the following. The Windows dependency snapshot records the installed versions. It is not hash-locked. CI installs the same snapshot on Ubuntu 24.04 and Windows with Python 3.12.1, so it is verified on both. On Linux or macOS use `source .venv/bin/activate` and `export` for the environment variables. The download scripts fetch fixed upstream commits and check every file against the tracked SHA-256 manifests.

~~~powershell
uv venv --python 3.12
uv pip install -r requirements-windows-py312.txt -e ".[dev]"
uv pip check
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
python scripts/download_xroutebench.py --strict-manifest
python scripts/download_routerbench.py --strict-manifest
python -m pytest --strict-markers -ra
python scripts/check_crash_recovery.py
python scripts/check_attempt_crashes.py
python scripts/verify_m2.py
python scripts/verify_m3.py
~~~

Both [xRouteBench](https://huggingface.co/datasets/ulab-ai/xRouteBench) and [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) came from the publishers' Hugging Face repositories. The tracked manifests pin 14 files and one file respectively. RouterBench deserialization also checks an independent in-code digest on the open file. Checksums establish byte identity only. Never substitute an untrusted pickle or database. No blanket redistribution permission was established for the underlying tasks. Raw downloads remain ignored.

## Serving

* For benchmark routing with offline chat responses run `routeforge serve --db demo.sqlite3`. Since 0.3.0 it serves **frozen** price-aware routing by default. Pass `--research` to let learners update model estimates from feedback. Automatic strategy switching stays disabled in both modes, and the launcher prints which mode is active. It binds 127.0.0.1 and refuses any non-loopback `--host` unless `--allow-non-loopback` is given, which is unsupported because the demo keys are public. No paid provider is attached: chat responses come from an offline dry-run backend. Omitting the DB uses transient memory.
* Docker (`docker/docker-compose.yml`) runs the same frozen service with offline dry-run responses, published on 127.0.0.1:8000 only. It has no Ollama connection and mounts data read-only. With plain `docker run`, use `-p 127.0.0.1:8000:8000`.
* For end-to-end Ollama inference use `ollama list` to check for qwen2.5:0.5b and qwen2.5:1.5b, then run `python scripts/serve_local.py --smoke` or `python scripts/serve_local.py`. No model is downloaded. The smoke case maps the first model to an intentionally absent backend ID, checks the live second answer, reopens SQLite and submits feedback. The persistent demo defaults to frozen routing and uses both real models with a synthetic warm start and zero registry tariffs. Never reuse a benchmark DB for it.
* Visit [Studio](http://127.0.0.1:8000/studio/) or [API docs](http://127.0.0.1:8000/docs) on the Ollama server. Studio shows archived charts and a browser simulator. Its compiled stylesheet is bundled locally. Do not treat it as service telemetry.
* Local demo credentials are public in source. Use one process and an access-controlled folder. The database contains signing material, feature vectors, learned state and Python pickles. Do not expose this service or load a shared DB. Retain the DB together with its WAL across abnormal termination. A legacy DB containing decisions without a runtime snapshot is rejected. Preserve it for audit and start with a new filename.

## Optional historical artifacts

The cloud virtualenv, scratch memory, raw logo JPEG, llama.cpp build, GGUF files, caches and original service DB were not present in the checkout. The PNG and generated assets are tracked. For optional regeneration install Pillow in an isolated environment and use ROUTEFORGE_LOGO_SOURCE. For the historical demo supply ROUTEFORGE_LLAMA_SERVER and ROUTEFORGE_MODELS_DIR or a llama-server on PATH and local models directory. The old demo and audit scripts can overwrite archived results. Run them in a disposable copy. No attempt was made to synthesize missing cloud state.
