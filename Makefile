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
