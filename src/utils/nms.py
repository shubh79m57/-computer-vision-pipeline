"""Non-Maximum Suppression Utilities"""
import numpy as np
import torch
from typing import List, Tuple


def nms_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45
) -> List[int]:
    """
    Non-Maximum Suppression using NumPy.
    
    Args:
        boxes: Bounding boxes (N, 4) in format [x1, y1, x2, y2]
        scores: Confidence scores (N,)
        iou_threshold: IoU threshold for suppression
        
    Returns:
        List of indices to keep
    """
    if len(boxes) == 0:
        return []
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        # Keep boxes with IoU below threshold
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def nms_torch(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.45
) -> torch.Tensor:
    """
    Non-Maximum Suppression using PyTorch.
    
    Args:
        boxes: Bounding boxes (N, 4) in format [x1, y1, x2, y2]
        scores: Confidence scores (N,)
        iou_threshold: IoU threshold for suppression
        
    Returns:
        Tensor of indices to keep
    """
    from torchvision.ops import nms
    return nms(boxes, scores, iou_threshold)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    sigma: float = 0.5,
    score_threshold: float = 0.001
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Soft Non-Maximum Suppression.
    
    Args:
        boxes: Bounding boxes (N, 4)
        scores: Confidence scores (N,)
        iou_threshold: IoU threshold
        sigma: Gaussian sigma parameter
        score_threshold: Score threshold after suppression
        
    Returns:
        Tuple of (kept_boxes, kept_scores)
    """
    boxes = boxes.copy()
    scores = scores.copy()
    
    N = boxes.shape[0]
    indexes = np.arange(N)
    
    for i in range(N):
        # Get box with max score
        max_score_idx = np.argmax(scores)
        max_score_box = boxes[max_score_idx]
        
        # Swap with current position
        boxes[[i, max_score_idx]] = boxes[[max_score_idx, i]]
        scores[[i, max_score_idx]] = scores[[max_score_idx, i]]
        indexes[[i, max_score_idx]] = indexes[[max_score_idx, i]]
        
        # Compute IoU with remaining boxes
        ious = compute_iou(max_score_box, boxes[i+1:])
        
        # Apply Soft-NMS
        scores[i+1:] = scores[i+1:] * np.exp(-(ious ** 2) / sigma)
    
    # Filter by score threshold
    keep = scores > score_threshold
    
    return boxes[keep], scores[keep]


def compute_iou(
    box1: np.ndarray,
    boxes: np.ndarray
) -> np.ndarray:
    """
    Compute IoU between one box and multiple boxes.
    
    Args:
        box1: Single box [x1, y1, x2, y2]
        boxes: Multiple boxes (N, 4)
        
    Returns:
        IoU values (N,)
    """
    x1 = np.maximum(box1[0], boxes[:, 0])
    y1 = np.maximum(box1[1], boxes[:, 1])
    x2 = np.minimum(box1[2], boxes[:, 2])
    y2 = np.minimum(box1[3], boxes[:, 3])
    
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-6)
