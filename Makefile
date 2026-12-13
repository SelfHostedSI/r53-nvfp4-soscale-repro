PYTHON ?= python3

.PHONY: reproduce reproduce-strict self-test test

## Recompute every published R53 number from data/MASTER_METRICS.json (CPU, ~1 s)
reproduce:
	$(PYTHON) -B reproduce.py

## Same, but fail if NumPy is missing (exact bootstrap replay required)
reproduce-strict:
	$(PYTHON) -B reproduce.py --require-numpy

## Synthetic CPU self-test of the statistics code (standard library only)
self-test:
	$(PYTHON) -B reproduce.py --self-test

## Release hygiene tests plus self-test and full reproduction
test:
	$(PYTHON) -B -m unittest -v test_p07_repro
