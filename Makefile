PY ?= python
MODEL ?= minilm

.PHONY: install test lint baseline train export benchmark analysis serve docker

install:
	$(PY) -m pip install -e ".[train,serve,dev]"

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .

baseline:
	$(PY) -m intentlite.baseline

train:
	$(PY) -m intentlite.train --config configs/$(MODEL).yaml

export:
	$(PY) -m intentlite.export --name $(MODEL)

benchmark:
	$(PY) -m intentlite.benchmark --names minilm distilbert
	$(PY) scripts/plot_benchmark.py

analysis:
	$(PY) scripts/threshold_analysis.py --name $(MODEL) --write-threshold

serve:
	INTENTLITE_BUNDLE=artifacts/$(MODEL)/onnx uvicorn intentlite.serve:app --port 8000

docker:
	docker build --build-arg MODEL=$(MODEL) -t intentlite .
