# =============================================================================
# Fraud Ring Detection System - Makefile
# =============================================================================
#
# Common tasks for development, testing, and deployment.
#
# Usage:
#   make help          - Show this help message
#   make install       - Install Python dependencies
#   make dev           - Install development dependencies
#   make docker-up     - Start all services (Kafka, Redis, Triton, etc.)
#   make docker-down   - Stop all services
#   make docker-logs   - Tail logs from services
#   make api           - Run the scoring API server
#   make ingest        - Run the ingestion consumer
#   make dlq-replay    - Run DLQ replay orchestrator
#   make rebuild       - Run graph rebuild tool from compacted topic
#   make test          - Run tests
#   make lint          - Run linters (black, isort, flake8)
#   make format        - Auto-format code
#   make clean         - Remove temporary files and caches
#   make clean-all     - Remove virtual environment, docker volumes, etc.
# =============================================================================

# -----------------------------------------------------------------------------
# Variables
# -----------------------------------------------------------------------------
PYTHON = $(VENV_BIN)/python3
VENV = venv
VENV_BIN = $(VENV)/bin
PIP = $(VENV_BIN)/pip
PYTEST = $(VENV_BIN)/pytest
BLACK = $(VENV_BIN)/black
ISORT = $(VENV_BIN)/isort
FLAKE8 = $(VENV_BIN)/flake8
MYPY = $(VENV_BIN)/mypy
UVICORN = $(VENV_BIN)/uvicorn

# Docker Compose file
DOCKER_COMPOSE = docker-compose.yml
DOCKER_COMPOSE_CMD = docker-compose -f $(DOCKER_COMPOSE)

# Environment variables
ifneq (,$(wildcard .env))
    include .env
    export
endif

# -----------------------------------------------------------------------------
# Help target
# -----------------------------------------------------------------------------
.PHONY: help
help:
	@echo "Fraud Ring Detection System - Makefile"
	@echo ""
	@echo "Usage:"
	@echo "  make install        - Install production dependencies"
	@echo "  make dev            - Install development dependencies"
	@echo "  make docker-up      - Start all services (Kafka, Redis, Triton, etc.)"
	@echo "  make docker-down    - Stop all services"
	@echo "  make docker-logs    - Tail logs from services"
	@echo "  make api            - Run the scoring API server"
	@echo "  make ingest         - Run the ingestion consumer"
	@echo "  make dlq-replay     - Run DLQ replay orchestrator"
	@echo "  make rebuild        - Run graph rebuild tool"
	@echo "  make test           - Run tests"
	@echo "  make lint           - Run linters (black, isort, flake8, mypy)"
	@echo "  make format         - Auto-format code"
	@echo "  make clean          - Remove temporary files and caches"
	@echo "  make clean-all      - Remove virtual environment and Docker volumes"
	@echo ""

# -----------------------------------------------------------------------------
# Python environment setup
# -----------------------------------------------------------------------------
$(VENV):
	$(PYTHON) -m venv $(VENV)

.PHONY: install
install: $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .[cpu]  # Use cpu version of FAISS by default

.PHONY: dev
dev: $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .[all]

# -----------------------------------------------------------------------------
# Docker services
# -----------------------------------------------------------------------------
.PHONY: docker-up
docker-up:
	$(DOCKER_COMPOSE_CMD) up -d

.PHONY: docker-down
docker-down:
	$(DOCKER_COMPOSE_CMD) down

.PHONY: docker-logs
docker-logs:
	$(DOCKER_COMPOSE_CMD) logs -f

.PHONY: docker-clean
docker-clean:
	$(DOCKER_COMPOSE_CMD) down -v

# -----------------------------------------------------------------------------
# Application services
# -----------------------------------------------------------------------------
.PHONY: api
api:
	$(UVICORN) fraud_ring.inference.api:app --host $(API_HOST) --port $(API_PORT) --reload

.PHONY: ingest
ingest:
	$(PYTHON) -m fraud_ring.ingestion.kafka_consumer

.PHONY: dlq-replay
dlq-replay:
	$(PYTHON) -m fraud_ring.streaming.dlq_replay_orchestrator

.PHONY: rebuild
rebuild:
	$(PYTHON) -m fraud_ring.utils.graph_rebuild_tool

# -----------------------------------------------------------------------------
# Testing
# -----------------------------------------------------------------------------
.PHONY: test
test: $(VENV)
	$(PYTEST) tests/ -v

.PHONY: test-cov
test-cov: $(VENV)
	$(PYTEST) tests/ --cov=fraud_ring --cov-report=html --cov-report=term

# -----------------------------------------------------------------------------
# Code quality
# -----------------------------------------------------------------------------
.PHONY: lint
lint: $(VENV)
	$(BLACK) --check fraud_ring/ tests/
	$(ISORT) --check-only fraud_ring/ tests/
	$(FLAKE8) fraud_ring/ tests/
	$(MYPY) fraud_ring/ --ignore-missing-imports

.PHONY: format
format: $(VENV)
	$(BLACK) fraud_ring/ tests/
	$(ISORT) fraud_ring/ tests/

# -----------------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------------
.PHONY: clean
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".coverage" -delete 2>/dev/null || true
	rm -rf htmlcov/ 2>/dev/null || true

.PHONY: clean-all
clean-all: clean
	rm -rf $(VENV)
	$(DOCKER_COMPOSE_CMD) down -v