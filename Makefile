COMPOSE ?= docker compose

PYTHON_BIN := .venv/bin/python
PYTEST_BIN := .venv/bin/pytest
ifeq ($(OS),Windows_NT)
PYTHON_BIN := .venv-win\Scripts\python.exe
PYTEST_BIN := .venv-win\Scripts\pytest.exe
endif

.PHONY: up down rebuild models status logs
.PHONY: train-smoke test-pytorch

up:
	$(COMPOSE) up -d

# stop and remove containers, keeping volumes intact
# usage: make down
# note: uses docker compose down --remove-orphans for cleanliness
down:
	$(COMPOSE) down --remove-orphans

rebuild:
	$(COMPOSE) build

models:
	./scripts/register_ollama_models.sh

status:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f

train-smoke:
	PYSUICIDE_TRAINING__EPOCHS=3 PYSUICIDE_TRAINING__DEVICE=cpu PYSUICIDE_DATA__BATCH_SIZE=128 PYSUICIDE_DATA__NUM_WORKERS=0 $(PYTHON_BIN) -m models.pytorch_suicide.cli train

test-pytorch:
	$(PYTEST_BIN) tests/test_data_pipeline.py tests/test_model_forward.py tests/test_cli_inference.py -q
