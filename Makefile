# Makefile for Computer Vision Pipeline

.PHONY: help install test lint format clean docker-build docker-run benchmark

help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make lint          - Run linters"
	@echo "  make format        - Format code"
	@echo "  make clean         - Clean generated files"
	@echo "  make docker-build  - Build Docker images"
	@echo "  make docker-run    - Run with Docker Compose"
	@echo "  make benchmark     - Run performance benchmarks"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

lint:
	flake8 src/ tests/
	pylint src/ tests/

format:
	black src/ tests/
	isort src/ tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage
	rm -rf dist
	rm -rf build

docker-build:
	docker build -f docker/Dockerfile.inference -t cv-pipeline:latest .
	docker build -f docker/Dockerfile.train -t cv-pipeline-train:latest .

docker-run:
	cd docker && docker-compose up -d

docker-stop:
	cd docker && docker-compose down

benchmark:
	python scripts/benchmark.py --device cuda --iterations 100

api-dev:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

train-yolo:
	python scripts/train_yolo.py --data $(DATA) --epochs $(EPOCHS)

export-onnx:
	python scripts/export_onnx.py --model-type $(MODEL) --model-path $(WEIGHTS)
