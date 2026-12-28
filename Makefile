.PHONY: fixtures gate test lint build

fixtures:
	uv run python experiments/generate_fixtures.py

gate:
	uv run python experiments/generate_fixtures.py --check
	uv run python experiments/run_experiments.py
	uv run python experiments/render_findings.py
	uv run python experiments/check_gate.py
	uv run python experiments/check_gate.py --check

test:
	uv run pytest -q

lint:
	uv run ruff check .

build:
	uv build
