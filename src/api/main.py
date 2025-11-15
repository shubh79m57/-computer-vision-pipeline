"""FastAPI Application for Computer Vision Pipeline"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import numpy as np
from PIL import Image
import io
import logging
from prometheus_client import Counter, Histogram, generate_latest
from fastapi.responses import Response

from ..models.detection import YOLODetector, DETRDetector
from ..models.classification import EfficientNetClassifier, ViTClassifier
from ..models.embeddings import CLIPEncoder
from ..content_moderation import ContentModerationPipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
inference_counter = Counter('cv_inference_total', 'Total inference requests', ['model_type'])
inference_latency = Histogram('cv_inference_latency_seconds', 'Inference latency', ['model_type'])
error_counter = Counter('cv_errors_total', 'Total errors', ['error_type'])

# Initialize FastAPI app
app = FastAPI(
    title="Computer Vision Pipeline API",
    description="Production-ready API for object detection, classification, and content moderation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models (lazy loading in production)
models = {
    'yolo': None,
    'detr': None,
    'efficientnet': None,
    'vit': None,
    'clip': None,
    'moderator': None
}


def get_model(model_name: str):
    """Lazy load models on first use."""
    if models[model_name] is None:
        logger.info(f"Loading {model_name} model...")
        
        if model_name == 'yolo':
            models[model_name] = YOLODetector(model_path='yolov8m.pt')
        elif model_name == 'detr':
            models[model_name] = DETRDetector()
        elif model_name == 'efficientnet':
            models[model_name] = EfficientNetClassifier()
        elif model_name == 'vit':
            models[model_name] = ViTClassifier()
        elif model_name == 'clip':
            models[model_name] = CLIPEncoder()
        elif model_name == 'moderator':
            models[model_name] = ContentModerationPipeline()
        
        logger.info(f"{model_name} model loaded successfully")
    
    return models[model_name]


# Request/Response Models
class DetectionResponse(BaseModel):
    objects: List[Dict]
    num_detections: int
    inference_time_ms: float


class ClassificationResponse(BaseModel):
    top_prediction: Dict
    all_predictions: List[Dict]
    inference_time_ms: float


class ModerationResponse(BaseModel):
    flagged: bool
    safe_for_display: bool
    nsfw: Dict
    violence: Dict
    logos: Dict


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=100)


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "Computer Vision Pipeline API",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check for load balancers."""
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type="text/plain")


@app.post("/detect/yolo", response_model=DetectionResponse)
async def detect_yolo(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0)
):
    """
    Object detection using YOLOv8.
    
    Args:
        file: Image file
        confidence: Detection confidence threshold
    """
    try:
        import time
        start_time = time.time()
        
        inference_counter.labels(model_type='yolo').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_np = np.array(image)
        
        # Run detection
        detector = get_model('yolo')
        with inference_latency.labels(model_type='yolo').time():
            detections = detector.detect(image_np, conf=confidence)
        
        inference_time = (time.time() - start_time) * 1000
        
        return DetectionResponse(
            objects=detections,
            num_detections=len(detections),
            inference_time_ms=round(inference_time, 2)
        )
    
    except Exception as e:
        error_counter.labels(error_type='detection_error').inc()
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/detr", response_model=DetectionResponse)
async def detect_detr(
    file: UploadFile = File(...),
    confidence: float = Query(0.7, ge=0.0, le=1.0)
):
    """Object detection using DETR transformer."""
    try:
        import time
        start_time = time.time()
        
        inference_counter.labels(model_type='detr').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Run detection
        detector = get_model('detr')
        with inference_latency.labels(model_type='detr').time():
            detections = detector.detect(image, conf=confidence)
        
        inference_time = (time.time() - start_time) * 1000
        
        return DetectionResponse(
            objects=detections,
            num_detections=len(detections),
            inference_time_ms=round(inference_time, 2)
        )
    
    except Exception as e:
        error_counter.labels(error_type='detection_error').inc()
        logger.error(f"DETR detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/classify/efficientnet", response_model=ClassificationResponse)
async def classify_efficientnet(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=20)
):
    """Image classification using EfficientNet."""
    try:
        import time
        start_time = time.time()
        
        inference_counter.labels(model_type='efficientnet').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Run classification
        classifier = get_model('efficientnet')
        with inference_latency.labels(model_type='efficientnet').time():
            result = classifier.predict(image, top_k=top_k)
        
        inference_time = (time.time() - start_time) * 1000
        
        return ClassificationResponse(
            top_prediction=result['top_prediction'],
            all_predictions=result['all_predictions'],
            inference_time_ms=round(inference_time, 2)
        )
    
    except Exception as e:
        error_counter.labels(error_type='classification_error').inc()
        logger.error(f"Classification error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/classify/vit", response_model=ClassificationResponse)
async def classify_vit(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=20)
):
    """Image classification using Vision Transformer."""
    try:
        import time
        start_time = time.time()
        
        inference_counter.labels(model_type='vit').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Run classification
        classifier = get_model('vit')
        with inference_latency.labels(model_type='vit').time():
            result = classifier.predict(image, top_k=top_k)
        
        inference_time = (time.time() - start_time) * 1000
        
        return ClassificationResponse(
            top_prediction=result['top_prediction'],
            all_predictions=result['all_predictions'],
            inference_time_ms=round(inference_time, 2)
        )
    
    except Exception as e:
        error_counter.labels(error_type='classification_error').inc()
        logger.error(f"ViT classification error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/moderate", response_model=ModerationResponse)
async def moderate_content(file: UploadFile = File(...)):
    """Content moderation for NSFW and violent content."""
    try:
        inference_counter.labels(model_type='moderation').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Run moderation
        moderator = get_model('moderator')
        with inference_latency.labels(model_type='moderation').time():
            result = moderator.moderate(image)
        
        return ModerationResponse(**result)
    
    except Exception as e:
        error_counter.labels(error_type='moderation_error').inc()
        logger.error(f"Moderation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/embed/image")
async def embed_image(file: UploadFile = File(...)):
    """Generate CLIP embeddings for an image."""
    try:
        inference_counter.labels(model_type='clip').inc()
        
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Generate embedding
        encoder = get_model('clip')
        with inference_latency.labels(model_type='clip').time():
            embedding = encoder.encode_images([image])[0]
        
        return {
            "embedding": embedding.tolist(),
            "dimension": len(embedding)
        }
    
    except Exception as e:
        error_counter.labels(error_type='embedding_error').inc()
        logger.error(f"Embedding error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/embed/text")
async def embed_text(text: str):
    """Generate CLIP embeddings for text."""
    try:
        inference_counter.labels(model_type='clip').inc()
        
        # Generate embedding
        encoder = get_model('clip')
        with inference_latency.labels(model_type='clip').time():
            embedding = encoder.encode_text(text)[0]
        
        return {
            "embedding": embedding.tolist(),
            "dimension": len(embedding)
        }
    
    except Exception as e:
        error_counter.labels(error_type='embedding_error').inc()
        logger.error(f"Text embedding error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
