.PHONY: help install format lint test train eval infer clean

help:  ## Show this help message
	@echo "NMT-GPT-2 Makefile"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install package and dependencies
	pip install -e ".[all]"
	@echo "✓ Installation complete"

install-dev:  ## Install development dependencies only
	pip install -e ".[dev]"
	@echo "✓ Development dependencies installed"

format:  ## Format code with black and ruff
	black src/
	ruff check --fix src/
	@echo "✓ Code formatted"

lint:  ## Lint code with ruff
	ruff check src/
	@echo "✓ Linting complete"

type-check:  ## Type check with mypy
	mypy src/nmt_gpt2/
	@echo "✓ Type checking complete"

test:  ## Run tests
	pytest tests/ -v
	@echo "✓ Tests complete"

train:  ## Run training (requires --config)
	python -m nmt_gpt2.train

eval:  ## Run evaluation (requires --model_path)
	python -m nmt_gpt2.eval

infer:  ## Run inference (requires --model_path)
	python -m nmt_gpt2.infer

validate-config:  ## Validate a config file
	python -c "from nmt_gpt2.config import Config; Config.from_yaml('${CONFIG}')" && echo "✓ Config valid"

clean:  ## Clean output directories
	rm -rf outputs/ checkpoints/ runs/ wandb/
	@echo "✓ Cleaned output directories"

clean-all: clean  ## Clean everything including caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache/
	@echo "✓ Deep clean complete"