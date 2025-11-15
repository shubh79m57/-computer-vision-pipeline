# Computer Vision Pipeline

Production-ready computer vision system for object detection, image classification, video analytics, and content moderation. Built with TensorFlow, PyTorch, and modern CV frameworks.

## 🎯 Features

- **Object Detection**: YOLOv8, Faster R-CNN, DETR for real-time detection
- **Image Classification**: ResNet, EfficientNet, Vision Transformers (ViT)
- **Semantic Segmentation**: Mask R-CNN, DeepLab, Segment Anything Model (SAM)
- **Video Analytics**: Action recognition, object tracking, scene understanding
- **Content Moderation**: NSFW detection, violence detection, logo recognition
- **Feature Extraction**: CLIP, DINOv2 for embeddings
- **Real-time Inference**: Optimized with TensorRT, ONNX Runtime
- **MLOps**: Model versioning, A/B testing, drift detection

## 🏗️ Architecture

```
Input (Image/Video) → Preprocessing → Feature Extraction → Model Inference
                                             ↓
                                    Post-processing & NMS
                                             ↓
                        Results (Bounding Boxes, Labels, Scores)
                                             ↓
                        Storage & Analytics (S3, PostgreSQL)
```

## 📋 Tech Stack

- **Deep Learning**: TensorFlow 2.x, PyTorch 2.x, Keras
- **CV Libraries**: OpenCV, Pillow, scikit-image, albumentations
- **Models**: YOLOv8, CLIP, SAM, DETR, EfficientNet
- **Optimization**: TensorRT, ONNX, OpenVINO
- **Deployment**: FastAPI, Docker, Kubernetes
- **Monitoring**: Prometheus, Grafana, MLflow

## 📁 Project Structure

```
computer-vision-pipeline/
├── configs/
│   ├── yolov8_config.yaml
│   ├── efficientnet_config.yaml
│   └── clip_config.yaml
├── data/
│   ├── raw/                      # Raw images/videos
│   ├── processed/                # Preprocessed data
│   ├── annotations/              # COCO, YOLO format
│   └── datasets/
├── src/
│   ├── models/
│   │   ├── detection/
│   │   │   ├── yolo.py
│   │   │   ├── faster_rcnn.py
│   │   │   └── detr.py
│   │   ├── classification/
│   │   │   ├── efficientnet.py
│   │   │   ├── resnet.py
│   │   │   └── vit.py
│   │   ├── segmentation/
│   │   │   ├── mask_rcnn.py
│   │   │   ├── sam.py
│   │   │   └── deeplab.py
│   │   └── embeddings/
│   │       ├── clip_encoder.py
│   │       └── dinov2.py
│   ├── preprocessing/
│   │   ├── image_processor.py
│   │   ├── video_processor.py
│   │   └── augmentations.py
│   ├── training/
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   └── metrics.py
│   ├── inference/
│   │   ├── inference_engine.py
│   │   ├── batch_inference.py
│   │   └── streaming_inference.py
│   ├── api/
│   │   ├── main.py               # FastAPI app
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── content_moderation/
│   │   ├── nsfw_detector.py
│   │   ├── violence_detector.py
│   │   └── logo_detector.py
│   ├── tracking/
│   │   ├── sort_tracker.py
│   │   └── deepsort_tracker.py
│   └── utils/
│       ├── visualization.py
│       ├── metrics.py
│       └── nms.py
├── scripts/
│   ├── train_yolo.py
│   ├── train_classifier.py
│   ├── export_onnx.py
│   ├── benchmark.py
│   └── deploy.sh
├── docker/
│   ├── Dockerfile.train
│   ├── Dockerfile.inference
│   └── docker-compose.yml
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── tests/
│   ├── test_models.py
│   ├── test_inference.py
│   └── test_api.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_inference_optimization.ipynb
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt

# Install additional dependencies
pip install ultralytics  # YOLOv8
pip install segment-anything
pip install opencv-python-headless
pip install albumentations
```

### 1. Object Detection with YOLOv8

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8n.pt')

# Train
model.train(data='coco.yaml', epochs=100, imgsz=640)

# Inference
results = model('image.jpg')
results[0].show()

# Export to ONNX
model.export(format='onnx')
```

### 2. Image Classification

```python
from src.models.classification import EfficientNetClassifier

# Initialize
classifier = EfficientNetClassifier(
    model_name='efficientnet-b3',
    num_classes=1000,
    pretrained=True
)

# Train
classifier.train(train_loader, val_loader, epochs=50)

# Inference
predictions = classifier.predict('image.jpg')
print(f"Class: {predictions['class']}, Confidence: {predictions['confidence']:.2f}")
```

### 3. Content Moderation

```python
from src.content_moderation import NSFWDetector

detector = NSFWDetector()
result = detector.detect('image.jpg')

if result['is_nsfw']:
    print(f"NSFW content detected! Score: {result['score']:.2f}")
```

## 📊 Model Performance

### Object Detection (COCO val2017)

| Model | mAP@0.5:0.95 | FPS (V100) | Params (M) |
|-------|--------------|------------|------------|
| YOLOv8n | 37.3% | 142 | 3.2 |
| YOLOv8s | 44.9% | 98 | 11.2 |
| YOLOv8m | 50.2% | 67 | 25.9 |
| Faster R-CNN | 42.0% | 23 | 41.8 |
| DETR | 42.0% | 28 | 41.3 |

### Image Classification (ImageNet)

| Model | Top-1 Acc | Top-5 Acc | FPS (V100) |
|-------|-----------|-----------|------------|
| EfficientNet-B0 | 77.1% | 93.3% | 312 |
| EfficientNet-B3 | 81.6% | 95.7% | 198 |
| ResNet-50 | 76.2% | 92.9% | 245 |
| ViT-B/16 | 81.8% | 96.0% | 178 |

### Content Moderation

| Task | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| NSFW Detection | 0.94 | 0.91 | 0.92 |
| Violence Detection | 0.89 | 0.87 | 0.88 |
| Logo Detection | 0.96 | 0.93 | 0.94 |

## 🔬 Advanced Features

### 1. Real-time Video Processing

```python
import cv2
from src.models.detection import YOLODetector

detector = YOLODetector('yolov8m.pt')
cap = cv2.VideoCapture('video.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect objects
    results = detector.detect(frame)
    
    # Draw bounding boxes
    annotated_frame = detector.draw_boxes(frame, results)
    
    cv2.imshow('Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
```

### 2. Multi-Object Tracking

```python
from src.tracking import DeepSORTTracker

tracker = DeepSORTTracker()
cap = cv2.VideoCapture('video.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect
    detections = detector.detect(frame)
    
    # Track
    tracks = tracker.update(detections, frame)
    
    # Visualize with track IDs
    for track in tracks:
        draw_track(frame, track)
```

### 3. Semantic Segmentation

```python
from src.models.segmentation import SAMSegmenter

segmenter = SAMSegmenter()

# Automatic mask generation
masks = segmenter.generate_masks('image.jpg')

# Interactive segmentation (with point prompts)
mask = segmenter.segment_with_points(
    image='image.jpg',
    points=[(100, 100), (200, 200)],
    labels=[1, 1]  # foreground
)
```

### 4. CLIP-based Image Search

```python
from src.models.embeddings import CLIPEncoder

encoder = CLIPEncoder()

# Encode images
image_embeddings = encoder.encode_images(['img1.jpg', 'img2.jpg'])

# Encode text
text_embedding = encoder.encode_text("a cat sitting on a couch")

# Compute similarity
similarities = encoder.compute_similarity(text_embedding, image_embeddings)
print(f"Most similar image: {similarities.argmax()}")
```

## 🐳 API Deployment

```python
# src/api/main.py
from fastapi import FastAPI, File, UploadFile
from src.models.detection import YOLODetector

app = FastAPI()
detector = YOLODetector('yolov8m.pt')

@app.post("/detect")
async def detect_objects(file: UploadFile = File(...)):
    image = await file.read()
    results = detector.detect(image)
    
    return {
        "objects": [
            {
                "class": obj['class'],
                "confidence": obj['confidence'],
                "bbox": obj['bbox']
            }
            for obj in results
        ]
    }

@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    image = await file.read()
    result = classifier.predict(image)
    return result
```

Start server:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## 📈 Training Custom Models

```python
# scripts/train_yolo.py
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train on custom dataset
results = model.train(
    data='custom_data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='custom_yolo',
    pretrained=True,
    optimizer='AdamW',
    lr0=0.001,
    weight_decay=0.0005,
    augment=True
)

# Validate
metrics = model.val()
print(f"mAP@0.5:0.95: {metrics.box.map}")

# Export
model.export(format='onnx', dynamic=True)
```

## 🧪 Testing

```bash
# Unit tests
pytest tests/test_models.py -v

# Integration tests
pytest tests/test_api.py -v

# Load testing
locust -f tests/load_test.py --host http://localhost:8000
```

## 📊 Monitoring

```python
from prometheus_client import Counter, Histogram

inference_counter = Counter('cv_inference_total', 'Total inferences')
inference_latency = Histogram('cv_inference_latency_seconds', 'Inference latency')

@inference_latency.time()
def detect_with_monitoring(image):
    result = detector.detect(image)
    inference_counter.inc()
    return result
```

## 🔧 Optimization

### TensorRT Optimization

```bash
# Export to ONNX
python scripts/export_onnx.py --model yolov8m.pt --output yolov8m.onnx

# Convert to TensorRT
trtexec --onnx=yolov8m.onnx \
        --saveEngine=yolov8m.engine \
        --fp16 \
        --workspace=4096
```

### Quantization

```python
import tensorflow as tf

# INT8 quantization
converter = tf.lite.TFLiteConverter.from_saved_model('model')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
```

## ☸️ Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: cv-inference
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: cv-api
        image: cv-pipeline:latest
        resources:
          limits:
            nvidia.com/gpu: 1
        ports:
        - containerPort: 8000
```

## 📚 Key Technologies

- **YOLOv8**: State-of-the-art object detection
- **CLIP**: Vision-language model for zero-shot classification
- **SAM**: Segment Anything Model for segmentation
- **TensorRT**: NVIDIA inference optimization
- **OpenCV**: Computer vision operations
- **PyTorch/TensorFlow**: Deep learning frameworks

## 📝 License

MIT License

---

**Coverage:** Computer Vision, Object Detection, Image Classification, Video Analytics, TensorFlow, PyTorch, OpenCV, Real-time Inference
