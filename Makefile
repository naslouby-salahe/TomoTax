SEMGREP = --python 3.12 semgrep@1.188.0
RUN = uv run --locked tomotax
FILTERS = $(if $(DATASET),--dataset $(DATASET)) $(if $(LABELS),--labels $(LABELS))

.PHONY: setup data check fast format test smoke build doctor experiment campaign results

setup:
	uv sync --locked --compile-bytecode
	uv run --locked pre-commit install

data:
	$(RUN) data $(if $(DATASET),--dataset $(DATASET))

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked basedpyright
	uvx $(SEMGREP) --config tests/architecture/semgrep.yml --error --no-git-ignore src
	uv run --locked lint-imports --cache-dir .cache/import-linter
	uv run --locked vulture src --min-confidence 80
	uv run --locked deptry src
	uv run --locked complexipy
	uv run --locked pip-audit --skip-editable --timeout 60 --ignore-vuln CVE-2026-92786 --ignore-vuln CVE-2026-137940
	uv run --locked pytest

fast:
	uv run --locked ruff check .
	uv run --locked basedpyright
	uv run --locked pytest -x -q --no-cov

format:
	uv run --locked ruff format .

test:
	uv run --locked pytest

smoke:
	uv run --locked pytest tests/e2e -q --no-cov

build:
	uv build

doctor:
	$(RUN) doctor

experiment:
	$(if $(EXP),,$(error Select one study with EXP=name))
	$(RUN) experiment $(EXP) $(FILTERS)

campaign:
	$(RUN) campaign

results:
	$(RUN) results $(if $(STUDY),--study $(STUDY))
