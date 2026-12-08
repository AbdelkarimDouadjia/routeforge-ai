# Contributing to RouteForge AI

Thank you for your interest in RouteForge AI!

## Standards
1. **No Data Leakage**: Never fit featurizers, scalers, normalizers, or baselines on held-out test splits. Every PR touching data or policies must pass `tests/test_data_and_leakage.py`.
2. **Honest Evaluation**: Report paired bootstrap 95% CIs across multiple seeds, label estimator IDs accurately (e.g., `student-t-95-df4`, `paired-bootstrap-95`), and include negative findings honestly.
3. **Behavioral Tests**: Add targeted unit/property/security regression tests for any new policy, constraint, or API endpoint.
4. **Upstream Attribution**: Preserve SPDX licenses and cite upstream datasets (`ulab-ai/xRouteBench`) and baselines accurately.

## Development Workflow
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```
