"""Tests for API Endpoints"""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path
import io
from PIL import Image
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from api.main import app


client = TestClient(app)


@pytest.fixture
def sample_image_bytes():
    """Create sample image bytes."""
    img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes.getvalue()


class TestHealthEndpoints:
    """Test health check endpoints."""
    
    def test_root(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "status" in data
    
    def test_health(self):
        """Test health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestDetectionEndpoints:
    """Test detection endpoints."""
    
    def test_yolo_detect(self, sample_image_bytes):
        """Test YOLO detection endpoint."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/detect/yolo?confidence=0.5", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "objects" in data
        assert "num_detections" in data
        assert "inference_time_ms" in data
        assert isinstance(data["objects"], list)
        assert isinstance(data["num_detections"], int)
    
    def test_detr_detect(self, sample_image_bytes):
        """Test DETR detection endpoint."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/detect/detr?confidence=0.7", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "objects" in data
        assert "num_detections" in data
    
    def test_invalid_confidence(self, sample_image_bytes):
        """Test with invalid confidence value."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/detect/yolo?confidence=1.5", files=files)
        
        assert response.status_code == 422  # Validation error


class TestClassificationEndpoints:
    """Test classification endpoints."""
    
    def test_efficientnet_classify(self, sample_image_bytes):
        """Test EfficientNet classification."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/classify/efficientnet?top_k=5", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "top_prediction" in data
        assert "all_predictions" in data
        assert "inference_time_ms" in data
        assert len(data["all_predictions"]) <= 5
    
    def test_vit_classify(self, sample_image_bytes):
        """Test ViT classification."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/classify/vit?top_k=3", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "top_prediction" in data
        assert len(data["all_predictions"]) <= 3


class TestModerationEndpoint:
    """Test content moderation endpoint."""
    
    def test_moderate(self, sample_image_bytes):
        """Test moderation endpoint."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/moderate", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "flagged" in data
        assert "safe_for_display" in data
        assert "nsfw" in data
        assert "violence" in data
        assert "logos" in data


class TestEmbeddingEndpoints:
    """Test embedding endpoints."""
    
    def test_embed_image(self, sample_image_bytes):
        """Test image embedding."""
        files = {"file": ("test.jpg", sample_image_bytes, "image/jpeg")}
        response = client.post("/embed/image", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "embedding" in data
        assert "dimension" in data
        assert isinstance(data["embedding"], list)
    
    def test_embed_text(self):
        """Test text embedding."""
        response = client.post("/embed/text?text=a photo of a cat")
        
        assert response.status_code == 200
        data = response.json()
        assert "embedding" in data
        assert "dimension" in data


class TestErrorHandling:
    """Test error handling."""
    
    def test_missing_file(self):
        """Test request without file."""
        response = client.post("/detect/yolo")
        assert response.status_code == 422  # Validation error
    
    def test_invalid_file(self):
        """Test with invalid file."""
        files = {"file": ("test.txt", b"not an image", "text/plain")}
        response = client.post("/detect/yolo", files=files)
        assert response.status_code == 500  # Server error


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
