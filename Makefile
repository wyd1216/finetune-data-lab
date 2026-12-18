.PHONY: setup setup-engines test demo doctor
setup:
	uv sync --locked
setup-engines:
	uv sync --locked --extra engines
test:
	uv run --locked pytest
demo:
	uv run --locked finetune-data demo
doctor:
	uv run --locked finetune-data doctor --config configs/default.yaml

# Quarto may also be installed as a user-local official distribution.
QUARTO ?= $(or $(shell command -v quarto),$(wildcard $(HOME)/.local/opt/quarto/bin/quarto),quarto)
export QUARTO
.PHONY: docs docs-preview
docs:
	"$(QUARTO)" render docs
	python3 docs/_assets/check_book.py

docs-preview:
	"$(QUARTO)" preview docs --host 127.0.0.1 --no-browser
