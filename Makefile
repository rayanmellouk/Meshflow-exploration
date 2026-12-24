# CPU-only reproduction of the tables, figures and checks.
# Usage: make all   (or: make tables | figures | test | report)
PYTHON ?= python3

.PHONY: all tables figures test report

all: tables figures test

tables:
	$(PYTHON) -m analysis.make_tables

figures:
	$(PYTHON) -m analysis.make_figures

test:
	$(PYTHON) -m pytest -q

report:
	$(PYTHON) -m analysis.report_numbers
	cd report && latexmk -pdf -interaction=nonstopmode report.tex
