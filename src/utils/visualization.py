"""Visualization Utilities"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from typing import List, Dict, Tuple, Optional
import seaborn as sns


def draw_bounding_boxes(
    image: np.ndarray,
    detections: List[Dict],
    class_colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
    thickness: int = 2,
    font_scale: float = 0.6
) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Input image (BGR or RGB)
        detections: List of detection dictionaries with bbox, class, confidence
        class_colors: Optional dictionary mapping class names to colors
        thickness: Line thickness
        font_scale: Font scale for labels
        
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        class_name = det['class']
        confidence = det['confidence']
        
        # Get color
        if class_colors and class_name in class_colors:
            color = class_colors[class_name]
        else:
            # Random color based on class name
            np.random.seed(hash(class_name) % 2**32)
            color = tuple(np.random.randint(0, 255, 3).tolist())
        
        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        
        # Background for text
        cv2.rectangle(annotated, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
        
        # Text
        cv2.putText(
            annotated, label, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1
        )
    
    return annotated


def visualize_detections_matplotlib(
    image: np.ndarray,
    detections: List[Dict],
    figsize: Tuple[int, int] = (12, 8)
):
    """Visualize detections using matplotlib."""
    fig, ax = plt.subplots(1, figsize=figsize)
    
    # Display image
    if image.shape[2] == 3 and np.max(image) > 1:
        # BGR to RGB if needed
        if isinstance(image, np.ndarray):
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    ax.imshow(image)
    
    # Draw boxes
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        width = x2 - x1
        height = y2 - y1
        
        # Random color
        np.random.seed(hash(det['class']) % 2**32)
        color = np.random.rand(3,)
        
        # Create rectangle
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label
        label = f"{det['class']}: {det['confidence']:.2f}"
        ax.text(
            x1, y1 - 5, label,
            bbox=dict(facecolor=color, alpha=0.5),
            fontsize=10, color='white'
        )
    
    ax.axis('off')
    plt.tight_layout()
    return fig


def plot_class_distribution(
    detections: List[Dict],
    figsize: Tuple[int, int] = (10, 6)
):
    """Plot class distribution from detections."""
    classes = [det['class'] for det in detections]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    unique, counts = np.unique(classes, return_counts=True)
    
    # Create bar plot
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique)))
    ax.bar(unique, counts, color=colors)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title('Detection Class Distribution')
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    return fig


def plot_confidence_distribution(
    detections: List[Dict],
    figsize: Tuple[int, int] = (10, 6)
):
    """Plot confidence score distribution."""
    confidences = [det['confidence'] for det in detections]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.hist(confidences, bins=20, color='steelblue', edgecolor='black')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Detection Confidence Distribution')
    ax.axvline(np.mean(confidences), color='red', linestyle='--', 
               label=f'Mean: {np.mean(confidences):.3f}')
    ax.legend()
    
    plt.tight_layout()
    return fig


def create_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    figsize: Tuple[int, int] = (12, 10)
):
    """Create and plot confusion matrix."""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    
    plt.tight_layout()
    return fig


def visualize_image_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    rows: int = 2,
    cols: int = 3,
    figsize: Tuple[int, int] = (15, 10)
):
    """Display images in a grid."""
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
    
    for idx, (ax, img) in enumerate(zip(axes, images)):
        if img.shape[2] == 3:
            # Convert BGR to RGB if needed
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        ax.imshow(img)
        
        if titles and idx < len(titles):
            ax.set_title(titles[idx])
        
        ax.axis('off')
    
    # Hide unused axes
    for idx in range(len(images), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig
