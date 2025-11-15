# Computer Vision Pipeline - Quick Start Guide

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd computer-vision-pipeline
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Quick Examples

### 1. Object Detection with YOLO

```python
from src.models.detection import YOLODetector

# Initialize detector
detector = YOLODetector(model_path='yolov8m.pt', device='cuda')

# Detect objects in image
detections = detector.detect('image.jpg', conf=0.5)

# Print results
for det in detections:
    print(f"{det['class']}: {det['confidence']:.2f}")
```

### 2. Image Classification

```python
from src.models.classification import EfficientNetClassifier

# Initialize classifier
classifier = EfficientNetClassifier(model_name='efficientnet_b3')

# Classify image
result = classifier.predict('image.jpg', top_k=5)

# Print top prediction
print(f"Class: {result['top_prediction']['class_id']}")
print(f"Confidence: {result['top_prediction']['confidence']:.2f}")
```

### 3. Content Moderation

```python
from src.content_moderation import ContentModerationPipeline

# Initialize pipeline
moderator = ContentModerationPipeline()

# Moderate content
result = moderator.moderate('image.jpg')

if result['flagged']:
    print("Content flagged for moderation")
    print(f"NSFW: {result['nsfw']['is_nsfw']}")
    print(f"Violence: {result['violence']['is_violent']}")
```

### 4. Image Search with CLIP

```python
from src.models.embeddings import CLIPEncoder

# Initialize encoder
encoder = CLIPEncoder()

# Encode images
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
image_embeddings = encoder.encode_images(image_paths)

# Search with text query
results = encoder.search_images(
    query="a cat sitting on a couch",
    image_embeddings=image_embeddings,
    top_k=3
)

for result in results:
    print(f"Image {result['index']}: {result['similarity']:.3f}")
```

## API Usage

### Start the API server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Test the API

```bash
# Object detection
curl -X POST "http://localhost:8000/detect/yolo" \
  -F "file=@image.jpg" \
  -F "confidence=0.5"

# Image classification
curl -X POST "http://localhost:8000/classify/efficientnet" \
  -F "file=@image.jpg"

# Content moderation
curl -X POST "http://localhost:8000/moderate" \
  -F "file=@image.jpg"
```

## Training Custom Models

### Train YOLOv8 on custom dataset

```bash
python scripts/train_yolo.py \
  --data custom_data.yaml \
  --model yolov8m.pt \
  --epochs 100 \
  --batch-size 16
```

### Dataset format (YAML)

```yaml
# custom_data.yaml
train: ./data/datasets/custom/train
val: ./data/datasets/custom/val
test: ./data/datasets/custom/test

nc: 3  # number of classes
names: ['class1', 'class2', 'class3']
```

## Docker Deployment

### Build and run with Docker Compose

```bash
cd docker
docker-compose up -d
```

This starts:
- CV Pipeline API on port 8000
- Redis on port 6379
- PostgreSQL on port 5432
- Prometheus on port 9090
- Grafana on port 3000

## Performance Benchmarking

```bash
python scripts/benchmark.py --device cuda --iterations 100
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_models.py -v
```

## Common Issues

### CUDA out of memory
- Reduce batch size
- Use smaller model (e.g., yolov8n instead of yolov8m)
- Use `device='cpu'` for testing

### Model download issues
- Models are automatically downloaded on first use
- Manually download: `python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"`

### Import errors
- Ensure PYTHONPATH includes src directory
- Install all requirements: `pip install -r requirements.txt`

## Next Steps

1. **Explore notebooks**: Check `notebooks/` for detailed examples
2. **Read documentation**: See main README.md for comprehensive guide
3. **Join community**: Contribute on GitHub
4. **Deploy to production**: Use Kubernetes configs in `k8s/`

## Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [docs-url]
- Email: support@example.com
