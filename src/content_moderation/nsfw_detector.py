"""NSFW Content Detection"""
import torch
from transformers import pipeline
from PIL import Image
import numpy as np
from typing import Union, Dict
import warnings

warnings.filterwarnings('ignore')


class NSFWDetector:
    """NSFW (Not Safe For Work) content detector."""
    
    def __init__(
        self,
        model_name: str = "Falconsai/nsfw_image_detection",
        device: str = 'cuda',
        threshold: float = 0.5
    ):
        self.device = device
        self.threshold = threshold
        
        # Load NSFW detection pipeline
        self.classifier = pipeline(
            "image-classification",
            model=model_name,
            device=0 if device == 'cuda' else -1
        )
        
    def detect(
        self,
        image: Union[str, np.ndarray, Image.Image]
    ) -> Dict:
        """
        Detect NSFW content in an image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            
        Returns:
            Dictionary with detection results:
                - is_nsfw: Boolean flag
                - score: NSFW probability
                - label: Classification label
        """
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Run classification
        results = self.classifier(image)
        
        # Parse results
        nsfw_score = 0.0
        label = "normal"
        
        for result in results:
            if result['label'].lower() in ['nsfw', 'porn', 'sexy', 'hentai']:
                nsfw_score = max(nsfw_score, result['score'])
                if result['score'] > self.threshold:
                    label = result['label']
        
        return {
            'is_nsfw': nsfw_score > self.threshold,
            'score': float(nsfw_score),
            'label': label,
            'all_scores': results
        }
    
    def detect_batch(
        self,
        images: list
    ) -> list:
        """Batch NSFW detection on multiple images."""
        results = []
        for image in images:
            results.append(self.detect(image))
        return results


class ViolenceDetector:
    """Violence content detector."""
    
    def __init__(
        self,
        device: str = 'cuda',
        threshold: float = 0.6
    ):
        self.device = device
        self.threshold = threshold
        
        # For violence detection, we can use a custom-trained model
        # or leverage existing models like those from Hugging Face
        try:
            self.classifier = pipeline(
                "image-classification",
                model="nateraw/vit-base-violence-detection",
                device=0 if device == 'cuda' else -1
            )
        except:
            self.classifier = None
            print("Warning: Violence detection model not available")
    
    def detect(
        self,
        image: Union[str, np.ndarray, Image.Image]
    ) -> Dict:
        """
        Detect violent content in an image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            
        Returns:
            Dictionary with detection results
        """
        if self.classifier is None:
            return {
                'is_violent': False,
                'score': 0.0,
                'label': 'unknown',
                'message': 'Violence detector not available'
            }
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Run classification
        results = self.classifier(image)
        
        # Parse results
        violence_score = 0.0
        label = "normal"
        
        for result in results:
            if 'violence' in result['label'].lower():
                violence_score = result['score']
                label = result['label']
                break
        
        return {
            'is_violent': violence_score > self.threshold,
            'score': float(violence_score),
            'label': label,
            'all_scores': results
        }


class LogoDetector:
    """Logo detection and brand recognition."""
    
    def __init__(
        self,
        device: str = 'cuda',
        threshold: float = 0.5
    ):
        self.device = device
        self.threshold = threshold
        
        # This could be integrated with a custom YOLOv8 model trained on logos
        from ..detection.yolo import YOLODetector
        
        # Placeholder - in production, use a model trained on logo dataset
        self.detector = YOLODetector(
            model_path='yolov8m.pt',  # Replace with logo-trained model
            device=device,
            conf_threshold=threshold
        )
    
    def detect(
        self,
        image: Union[str, np.ndarray, Image.Image]
    ) -> Dict:
        """
        Detect logos in an image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            
        Returns:
            Dictionary with detected logos
        """
        # Run detection
        detections = self.detector.detect(image)
        
        # Filter for logo-related classes if available
        logos = []
        for det in detections:
            # This would need custom logic based on logo detection model
            logos.append({
                'brand': det['class'],
                'confidence': det['confidence'],
                'bbox': det['bbox']
            })
        
        return {
            'logos_detected': len(logos) > 0,
            'num_logos': len(logos),
            'logos': logos
        }


class ContentModerationPipeline:
    """Unified content moderation pipeline."""
    
    def __init__(self, device: str = 'cuda'):
        self.nsfw_detector = NSFWDetector(device=device)
        self.violence_detector = ViolenceDetector(device=device)
        self.logo_detector = LogoDetector(device=device)
    
    def moderate(
        self,
        image: Union[str, np.ndarray, Image.Image]
    ) -> Dict:
        """
        Run full content moderation pipeline.
        
        Args:
            image: Image to moderate
            
        Returns:
            Dictionary with all moderation results
        """
        nsfw_result = self.nsfw_detector.detect(image)
        violence_result = self.violence_detector.detect(image)
        logo_result = self.logo_detector.detect(image)
        
        # Determine if content should be flagged
        flagged = (
            nsfw_result['is_nsfw'] or
            violence_result['is_violent']
        )
        
        return {
            'flagged': flagged,
            'nsfw': nsfw_result,
            'violence': violence_result,
            'logos': logo_result,
            'safe_for_display': not flagged
        }
