SEMGREP = --python 3.12 semgrep@1.188.0

.PHONY: setup check fast format test build doctor prepare detection robustness components label_shift taxonomies prevalence experiments results

setup:
	uv sync --locked --compile-bytecode
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked basedpyright
	uvx $(SEMGREP) --config tests/architecture/semgrep.yml --error --no-git-ignore src
	uv run --locked lint-imports --cache-dir .cache/import-linter
	uv run --locked vulture src --min-confidence 80
	uv run --locked deptry src
	uv run --locked complexipy
	uv run --locked pip-audit --skip-editable --timeout 60 --ignore-vuln CVE-2026-92786
	uv run --locked pytest

fast:
	uv run --locked ruff check .
	uv run --locked basedpyright
	uv run --locked pytest -x -q --no-cov

format:
	uv run --locked ruff format .

test:
	uv run --locked pytest

build:
	uv build

RUN = uv run --locked tomotax

doctor:
	$(RUN) doctor

prepare:
	$(RUN) prepare $(if $(DATASET),--dataset $(DATASET))

detection:
	$(RUN) detection $(if $(DATASET),--dataset $(DATASET)) $(if $(LABELS),--labels $(LABELS))

robustness:
	$(RUN) robustness $(if $(DATASET),--dataset $(DATASET))

components label_shift taxonomies prevalence:
	$(RUN) $(subst _,-,$@) $(if $(DATASET),--dataset $(DATASET)) $(if $(LABELS),--labels $(LABELS))

STUDIES := detection robustness components label_shift taxonomies prevalence

ifneq ($(filter experiments $(STUDIES),$(MAKECMDGOALS)),)
ifneq ($(strip $(SEED)),)
$(error SEED is unsupported. Select seed_group in configs/study.yaml)
endif
ifneq ($(strip $(LABELS)),)
ifneq ($(filter robustness,$(MAKECMDGOALS) $(EXP)),)
$(error robustness does not accept LABELS)
endif
endif
endif

ifneq ($(filter experiments,$(MAKECMDGOALS)),)
ifeq ($(origin EXP),undefined)
ifneq ($(strip $(DATASET) $(LABELS)),)
$(error Select EXP before filtering)
endif
experiments:
	$(RUN) experiments
else
ifneq ($(words $(EXP)),1)
$(error Select one study)
endif
ifeq ($(filter $(STUDIES),$(EXP)),)
$(error Unknown EXP. Choose from $(STUDIES))
endif
experiments: $(EXP)
endif
endif

results:
	$(RUN) results $(if $(STUDY),--study $(STUDY)) --figures vector
