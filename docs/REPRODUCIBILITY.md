# RouteForge AI — Reproducibility Guide

> Use [Windows setup](LOCAL_SETUP.md) for the current branch. Run the archived instructions below only in a disposable checkout of 9ad4bbb.

## 1. Environment Requirements
- **Hardware**: Verified on a 2-vCPU, 7.8 GiB RAM Linux VM with **zero GPU** and **zero paid API calls**.
- **Software**: Python 3.12+, `git`, standard scientific Python packages specified in `pyproject.toml`.

## 2. Exact Clean-Environment Reproduction Steps

```bash
# 1. Create virtual environment and install package + dev tools
python3 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install -e ".[dev]"

# 2. Download ulab-ai/xRouteBench Parquet splits & verify SHA256 checksums
.venv/bin/python scripts/download_xroutebench.py

# 3. Run behavioral, anti-leakage, property, security, API, and vLLM-SR harness tests
.venv/bin/pytest -v

# 4. Run the complete frozen E01–E16 multi-seed experiment suite
.venv/bin/python -u -m routeforge.experiments.run_all

# 5. Run the independent adversarial audit directly against raw Parquet files
.venv/bin/python scripts/independent_audit.py

# 6. Start the local FastAPI routing, feedback & replay server
.venv/bin/python -m routeforge.cli serve --host 0.0.0.0 --port 8000
```

## 3. Determinism & Provenance Controls
- Every experiment records `protocol_version`, `timestamp_utc`, `git_rev`, and exact `seeds = [42, 43, 44, 45, 46]` in `results/experiment_results.json`.
- Raw Parquet files are verified against SHA256 hashes in `data/xroutebench/manifest.json` before loading.
- All train/val/stream/test splits assert zero normalized query-text overlap on every run.
- Statistical confidence intervals report exact canonical estimator IDs (`student-t-95-df4`, `paired-bootstrap-95-B1000`).
