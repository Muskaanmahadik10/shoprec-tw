PY ?= python
TORCH_CPU = --extra-index-url https://download.pytorch.org/whl/cpu

.PHONY: install data reproduce smoke search recsys abtest train loadtest report check lint test api docker
install:    ## dependencies (CPU torch) + package
	$(PY) -m pip install -r requirements-dev.txt $(TORCH_CPU) && $(PY) -m pip install -e .
data:       ## download UCI Online Retail II, verify SHA-256, clean
	$(PY) -m shoprec.data
reproduce:  ## every README number from raw data (~40 min on 2 cores)
	$(PY) -m shoprec.reproduce
smoke:      ## small real-data run of every step (what CI runs)
	$(PY) -m shoprec.reproduce --smoke
search:
	$(PY) -m shoprec.search_eval
recsys:
	$(PY) -m shoprec.recsys_eval
abtest:
	$(PY) -m shoprec.abtest
train:      ## rebuild serving artifacts from results/recsys.json and check them against the experiment
	$(PY) -m shoprec.train --check
loadtest:
	$(PY) -m shoprec.loadtest --users 5 --seconds 60
report:     ## rewrite generated README / docs sections from results/*.json
	$(PY) -m shoprec.report
check:      ## fail if a generated section is stale
	$(PY) -m shoprec.report --check
lint:
	ruff check shoprec tests loadtest && ruff format --check shoprec tests loadtest && mypy shoprec
test:
	$(PY) -m pytest --cov --cov-report=term
api:
	uvicorn shoprec.api:app --port 8000
docker:
	docker build -t shoprec-tw . && docker run --rm -p 8000:8000 shoprec-tw
