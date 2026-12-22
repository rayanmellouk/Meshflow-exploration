# CPU-only reproduction of the tables, figures and checks.
# Usage: make all   (or: make tables | figures | test)
PYTHON ?= python3

.PHONY: all tables figures test

all: tables figures test

tables:
	$(PYTHON) -m analysis.make_tables

figures:
	$(PYTHON) -m analysis.make_figures

test:
	$(PYTHON) -m pytest -q
