"""Tests for Detection Models"""
import pytest
import numpy as np
from PIL import Image
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.detection import YOLODetector, FasterRCNNDetector, DETRDetector


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_pil_image():
    """Create a sample PIL image."""
    return Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))


class TestYOLODetector:
    """Test YOLODetector class."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = YOLODetector(device='cpu')
        assert detector is not None
        assert detector.device == 'cpu'
    
    def test_detect_numpy(self, sample_image):
        """Test detection on numpy array."""
        detector = YOLODetector(device='cpu')
        detections = detector.detect(sample_image, conf=0.3)
        
        assert isinstance(detections, list)
        # Check detection format
        if len(detections) > 0:
            det = detections[0]
            assert 'class' in det
            assert 'confidence' in det
            assert 'bbox' in det
            assert len(det['bbox']) == 4
    
    def test_detect_pil(self, sample_pil_image):
        """Test detection on PIL image."""
        detector = YOLODetector(device='cpu')
        detections = detector.detect(sample_pil_image, conf=0.3)
        
        assert isinstance(detections, list)
    
    def test_batch_detection(self, sample_image):
        """Test batch detection."""
        detector = YOLODetector(device='cpu')
        images = [sample_image, sample_image]
        
        results = detector.detect_batch(images, batch_size=2)
        
        assert isinstance(results, list)
        assert len(results) == 2
    
    def test_confidence_threshold(self, sample_image):
        """Test confidence threshold filtering."""
        detector = YOLODetector(device='cpu')
        
        dets_low = detector.detect(sample_image, conf=0.1)
        dets_high = detector.detect(sample_image, conf=0.9)
        
        # Higher threshold should have fewer or equal detections
        assert len(dets_high) <= len(dets_low)
    
    def test_draw_boxes(self, sample_image):
        """Test drawing bounding boxes."""
        detector = YOLODetector(device='cpu')
        detections = [
            {
                'class': 'person',
                'confidence': 0.85,
                'bbox': [100, 100, 200, 200]
            }
        ]
        
        annotated = detector.draw_boxes(sample_image, detections)
        
        assert annotated.shape == sample_image.shape
        assert isinstance(annotated, np.ndarray)


class TestDETRDetector:
    """Test DETRDetector class."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = DETRDetector(device='cpu')
        assert detector is not None
    
    def test_detect(self, sample_pil_image):
        """Test detection."""
        detector = DETRDetector(device='cpu')
        detections = detector.detect(sample_pil_image, conf=0.7)
        
        assert isinstance(detections, list)
        if len(detections) > 0:
            det = detections[0]
            assert 'class' in det
            assert 'confidence' in det
            assert 'bbox' in det
    
    def test_batch_detection(self, sample_pil_image):
        """Test batch detection."""
        detector = DETRDetector(device='cpu')
        images = [sample_pil_image, sample_pil_image]
        
        results = detector.detect_batch(images)
        
        assert isinstance(results, list)
        assert len(results) == 2


class TestFasterRCNNDetector:
    """Test FasterRCNNDetector class."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = FasterRCNNDetector(device='cpu')
        assert detector is not None
    
    def test_detect(self, sample_image):
        """Test detection."""
        detector = FasterRCNNDetector(device='cpu')
        detections = detector.detect(sample_image, conf=0.5)
        
        assert isinstance(detections, list)
        if len(detections) > 0:
            det = detections[0]
            assert 'class' in det
            assert 'confidence' in det
            assert 'bbox' in det
    
    def test_save_load(self, tmp_path):
        """Test model save and load."""
        detector = FasterRCNNDetector(device='cpu')
        
        # Save
        save_path = tmp_path / "model.pth"
        detector.save(str(save_path))
        assert save_path.exists()
        
        # Load
        detector.load(str(save_path))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
