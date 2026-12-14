PYTHON ?= python3
export PYTHONPATH := src

.PHONY: download train preview test clean

download:
	$(PYTHON) scripts/download_data.py data

train:
	$(PYTHON) -u -m mlp.cli train --data-dir data --epochs 15 --out examples/metrics.json

preview:
	$(PYTHON) scripts/make_preview.py --metrics examples/metrics.json --data-dir data --out assets/preview.png

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
