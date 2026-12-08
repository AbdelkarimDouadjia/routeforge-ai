.PHONY: test download-data experiments audit serve

PYTHON := .venv/bin/python

download-data:
	$(PYTHON) scripts/download_xroutebench.py

test:
	.venv/bin/pytest -v

experiments:
	$(PYTHON) -u -m routeforge.experiments.run_all

audit:
	$(PYTHON) scripts/independent_audit.py

serve:
	$(PYTHON) -m routeforge.cli serve --host 0.0.0.0 --port 8000
