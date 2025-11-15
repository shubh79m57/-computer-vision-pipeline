"""Image Preprocessing Utilities"""
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Union, Tuple, Optional


class ImageProcessor:
    """General image preprocessing pipeline."""
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        normalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        self.target_size = target_size
        self.normalize = normalize
        self.mean = np.array(mean)
        self.std = np.array(std)
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image from path."""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    def resize(
        self,
        image: np.ndarray,
        size: Optional[Tuple[int, int]] = None,
        keep_aspect_ratio: bool = False
    ) -> np.ndarray:
        """Resize image."""
        size = size or self.target_size
        
        if keep_aspect_ratio:
            h, w = image.shape[:2]
            scale = min(size[0] / w, size[1] / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h))
            
            # Pad to target size
            delta_w = size[0] - new_w
            delta_h = size[1] - new_h
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)
            
            return cv2.copyMakeBorder(
                resized, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
        else:
            return cv2.resize(image, size)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image."""
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        if self.normalize:
            image = (image - self.mean) / self.std
        
        return image
    
    def preprocess(
        self,
        image: Union[str, np.ndarray],
        resize: bool = True
    ) -> np.ndarray:
        """Full preprocessing pipeline."""
        # Load if path
        if isinstance(image, str):
            image = self.load_image(image)
        
        # Resize
        if resize:
            image = self.resize(image)
        
        # Normalize
        image = self.normalize_image(image)
        
        return image
    
    def denormalize(self, image: np.ndarray) -> np.ndarray:
        """Denormalize image for visualization."""
        if self.normalize:
            image = (image * self.std) + self.mean
        
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
        return image


class AugmentationPipeline:
    """Data augmentation pipeline using Albumentations."""
    
    def __init__(
        self,
        image_size: int = 640,
        train: bool = True
    ):
        self.image_size = image_size
        self.train = train
        
        if train:
            self.transform = A.Compose([
                A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.8, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1,
                    p=0.5
                ),
                A.OneOf([
                    A.MotionBlur(p=0.2),
                    A.MedianBlur(blur_limit=3, p=0.1),
                    A.GaussianBlur(blur_limit=3, p=0.1),
                ], p=0.2),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])
    
    def __call__(self, image: np.ndarray):
        """Apply augmentation."""
        return self.transform(image=image)['image']


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
    """
    Resize image with letterboxing (used in YOLO).
    
    Returns:
        resized_image, ratio, padding
    """
    shape = image.shape[:2]  # current shape [height, width]
    
    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    
    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    
    dw /= 2
    dh /= 2
    
    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    
    return image, (r, r), (dw, dh)
