#!/bin/bash

# Setup script for Computer Vision Pipeline

set -e

echo "Setting up Computer Vision Pipeline..."

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/raw data/processed data/annotations data/datasets
mkdir -p models logs

# Download sample models (optional)
echo "Setup can download sample models. Do you want to download them? (y/n)"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo "Downloading YOLOv8 models..."
    python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8m.pt')"
    echo "Models downloaded to ~/.cache/ultralytics/"
fi

# Create .env file from example
if [ ! -f .env ]; then
    echo "Creating .env file..."
    cp .env.example .env
    echo "Please edit .env file with your configuration"
fi

# Run tests
echo "Do you want to run tests? (y/n)"
read -r response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    echo "Running tests..."
    pytest tests/ -v
fi

echo ""
echo "Setup complete!"
echo ""
echo "To get started:"
echo "  1. Activate the virtual environment: source venv/bin/activate"
echo "  2. Edit .env file with your configuration"
echo "  3. Start the API server: uvicorn src.api.main:app --reload"
echo "  4. Visit http://localhost:8000 for the API"
echo ""
echo "For training:"
echo "  python scripts/train_yolo.py --data <dataset.yaml>"
echo ""
