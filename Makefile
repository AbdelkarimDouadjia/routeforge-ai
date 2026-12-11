.PHONY: test download-data download-routerbench experiments phase2 audit verify-phase2 live-demo serve

PYTHON := .venv/bin/python

download-data:
	$(PYTHON) scripts/download_xroutebench.py --strict-manifest

download-routerbench:
	$(PYTHON) scripts/download_routerbench.py --strict-manifest

test:
	.venv/bin/pytest -v

experiments:
	$(PYTHON) -u -m routeforge.experiments.run_all

phase2:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -u -m routeforge.experiments.run_phase2 --stage all --run-id p2_confirmatory_v020

audit:
	$(PYTHON) scripts/independent_audit.py

verify-phase2:
	$(PYTHON) scripts/verify_phase2.py

live-demo:
	$(PYTHON) scripts/run_live_local_demo.py

serve:
	$(PYTHON) -m routeforge.cli serve --host 127.0.0.1 --port 8000

