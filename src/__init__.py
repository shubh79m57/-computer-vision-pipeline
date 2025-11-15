"""Computer Vision Pipeline Package"""
__version__ = "1.0.0"

from .models.detection import YOLODetector, FasterRCNNDetector, DETRDetector
from .models.classification import EfficientNetClassifier, ResNetClassifier, ViTClassifier
from .models.embeddings import CLIPEncoder
from .content_moderation import (
    NSFWDetector,
    ViolenceDetector,
    LogoDetector,
    ContentModerationPipeline
)

__all__ = [
    'YOLODetector',
    'FasterRCNNDetector',
    'DETRDetector',
    'EfficientNetClassifier',
    'ResNetClassifier',
    'ViTClassifier',
    'CLIPEncoder',
    'NSFWDetector',
    'ViolenceDetector',
    'LogoDetector',
    'ContentModerationPipeline',
]
