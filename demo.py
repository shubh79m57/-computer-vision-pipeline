"""
Complete Example: Computer Vision Pipeline Demo
================================================
This script demonstrates all major features of the CV pipeline.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Import all components
from models.detection import YOLODetector, DETRDetector
from models.classification import EfficientNetClassifier, ViTClassifier
from models.embeddings import CLIPEncoder
from content_moderation import ContentModerationPipeline
from preprocessing import ImageProcessor, AugmentationPipeline
from utils.visualization import draw_bounding_boxes


def create_demo_image(size=(640, 640)):
    """Create a demo image for testing."""
    img = Image.new('RGB', size, color='lightblue')
    draw = ImageDraw.Draw(img)
    
    # Draw some shapes
    draw.rectangle([100, 100, 300, 300], fill='red', outline='black', width=3)
    draw.ellipse([350, 150, 550, 350], fill='green', outline='black', width=3)
    draw.polygon([320, 400, 420, 550, 220, 550], fill='yellow', outline='black', width=3)
    
    return np.array(img)


def demo_object_detection():
    """Demo: Object Detection with multiple models."""
    print("\n" + "="*60)
    print("DEMO 1: Object Detection")
    print("="*60)
    
    # Create demo image
    image = create_demo_image()
    print("✓ Demo image created")
    
    # YOLOv8 Detection
    print("\n1. YOLOv8 Detection:")
    try:
        detector = YOLODetector(model_path='yolov8n.pt', device='cpu')
        print("   ✓ Model loaded")
        
        start = time.time()
        detections = detector.detect(image, conf=0.3)
        elapsed = time.time() - start
        
        print(f"   ✓ Detected {len(detections)} objects in {elapsed*1000:.2f}ms")
        for det in detections[:3]:  # Show first 3
            print(f"      - {det['class']}: {det['confidence']:.3f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    # DETR Detection
    print("\n2. DETR Detection:")
    try:
        detector = DETRDetector(device='cpu')
        print("   ✓ Model loaded")
        
        start = time.time()
        detections = detector.detect(Image.fromarray(image), conf=0.7)
        elapsed = time.time() - start
        
        print(f"   ✓ Detected {len(detections)} objects in {elapsed*1000:.2f}ms")
        for det in detections[:3]:
            print(f"      - {det['class']}: {det['confidence']:.3f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")


def demo_classification():
    """Demo: Image Classification."""
    print("\n" + "="*60)
    print("DEMO 2: Image Classification")
    print("="*60)
    
    # Create demo image
    image = create_demo_image((300, 300))
    pil_image = Image.fromarray(image)
    print("✓ Demo image created")
    
    # EfficientNet Classification
    print("\n1. EfficientNet Classification:")
    try:
        classifier = EfficientNetClassifier(
            model_name='efficientnet_b0',
            pretrained=True,
            device='cpu'
        )
        print("   ✓ Model loaded")
        
        start = time.time()
        result = classifier.predict(pil_image, top_k=5)
        elapsed = time.time() - start
        
        print(f"   ✓ Classification completed in {elapsed*1000:.2f}ms")
        print(f"   Top prediction: Class {result['top_prediction']['class_id']}")
        print(f"   Confidence: {result['top_prediction']['confidence']:.4f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    # ViT Classification
    print("\n2. Vision Transformer (ViT) Classification:")
    try:
        classifier = ViTClassifier(device='cpu')
        print("   ✓ Model loaded")
        
        start = time.time()
        result = classifier.predict(pil_image, top_k=5)
        elapsed = time.time() - start
        
        print(f"   ✓ Classification completed in {elapsed*1000:.2f}ms")
        print(f"   Top prediction: {result['top_prediction']['class']}")
        print(f"   Confidence: {result['top_prediction']['confidence']:.4f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")


def demo_embeddings():
    """Demo: CLIP Embeddings and Zero-shot Classification."""
    print("\n" + "="*60)
    print("DEMO 3: CLIP Embeddings & Zero-shot Classification")
    print("="*60)
    
    image = create_demo_image()
    pil_image = Image.fromarray(image)
    print("✓ Demo image created")
    
    try:
        encoder = CLIPEncoder(device='cpu')
        print("✓ CLIP model loaded")
        
        # Image embedding
        print("\n1. Image Embedding:")
        start = time.time()
        img_embedding = encoder.encode_images([pil_image])
        elapsed = time.time() - start
        print(f"   ✓ Generated {img_embedding.shape[1]}-dim embedding in {elapsed*1000:.2f}ms")
        
        # Text embedding
        print("\n2. Text Embedding:")
        texts = ["a photo of a dog", "a photo of a cat", "abstract art"]
        start = time.time()
        text_embeddings = encoder.encode_text(texts)
        elapsed = time.time() - start
        print(f"   ✓ Generated embeddings for {len(texts)} texts in {elapsed*1000:.2f}ms")
        
        # Zero-shot classification
        print("\n3. Zero-shot Classification:")
        labels = ["geometric shapes", "animals", "vehicles", "abstract art"]
        start = time.time()
        predictions = encoder.zero_shot_classification(pil_image, labels)
        elapsed = time.time() - start
        
        print(f"   ✓ Classification completed in {elapsed*1000:.2f}ms")
        print("   Predictions:")
        for pred in predictions[:3]:
            print(f"      - {pred['label']}: {pred['score']:.4f}")
            
    except Exception as e:
        print(f"   ✗ Error: {e}")


def demo_content_moderation():
    """Demo: Content Moderation."""
    print("\n" + "="*60)
    print("DEMO 4: Content Moderation")
    print("="*60)
    
    image = create_demo_image()
    pil_image = Image.fromarray(image)
    print("✓ Demo image created")
    
    try:
        moderator = ContentModerationPipeline(device='cpu')
        print("✓ Moderation pipeline loaded")
        
        print("\n Running full moderation pipeline...")
        start = time.time()
        result = moderator.moderate(pil_image)
        elapsed = time.time() - start
        
        print(f"✓ Moderation completed in {elapsed*1000:.2f}ms")
        print(f"\nResults:")
        print(f"   Flagged: {result['flagged']}")
        print(f"   Safe for display: {result['safe_for_display']}")
        print(f"   NSFW detected: {result['nsfw']['is_nsfw']}")
        print(f"   Violence detected: {result['violence']['is_violent']}")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")


def demo_preprocessing():
    """Demo: Image Preprocessing."""
    print("\n" + "="*60)
    print("DEMO 5: Image Preprocessing & Augmentation")
    print("="*60)
    
    image = create_demo_image()
    print("✓ Demo image created")
    
    # Basic preprocessing
    print("\n1. Image Processing:")
    try:
        processor = ImageProcessor(target_size=(512, 512))
        print("   ✓ Processor initialized")
        
        # Resize
        resized = processor.resize(image, size=(512, 512))
        print(f"   ✓ Resized: {image.shape} -> {resized.shape}")
        
        # Normalize
        normalized = processor.normalize_image(resized)
        print(f"   ✓ Normalized to range [{normalized.min():.2f}, {normalized.max():.2f}]")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    # Augmentation
    print("\n2. Data Augmentation:")
    try:
        aug_pipeline = AugmentationPipeline(image_size=640, train=True)
        print("   ✓ Augmentation pipeline created")
        
        # Apply augmentation
        augmented = aug_pipeline(image)
        print(f"   ✓ Applied augmentation: {type(augmented)}")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")


def demo_performance_benchmark():
    """Demo: Performance Benchmarking."""
    print("\n" + "="*60)
    print("DEMO 6: Performance Benchmarking")
    print("="*60)
    
    image = create_demo_image()
    num_iterations = 10
    
    print(f"\nRunning {num_iterations} iterations on each model...\n")
    
    # Benchmark YOLO
    print("1. YOLOv8n Benchmark:")
    try:
        detector = YOLODetector(model_path='yolov8n.pt', device='cpu')
        
        times = []
        for _ in range(num_iterations):
            start = time.time()
            _ = detector.detect(image, conf=0.5)
            times.append(time.time() - start)
        
        avg_time = np.mean(times) * 1000
        fps = 1000 / avg_time
        print(f"   ✓ Average time: {avg_time:.2f}ms")
        print(f"   ✓ Throughput: {fps:.2f} FPS")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")


def main():
    """Run all demos."""
    print("\n" + "="*60)
    print("COMPUTER VISION PIPELINE - COMPLETE DEMO")
    print("="*60)
    print("\nThis demo showcases all major features of the pipeline.")
    print("Note: Using CPU for compatibility. GPU will be much faster.")
    
    try:
        demo_object_detection()
        demo_classification()
        demo_embeddings()
        demo_content_moderation()
        demo_preprocessing()
        demo_performance_benchmark()
        
        print("\n" + "="*60)
        print("✓ ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\nNext Steps:")
        print("  1. Try with real images: python demo.py --image path/to/image.jpg")
        print("  2. Start the API: uvicorn src.api.main:app --reload")
        print("  3. Run comprehensive tests: pytest tests/ -v")
        print("  4. Train custom models: python scripts/train_yolo.py")
        print("  5. Deploy with Docker: docker-compose up -d")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Demo interrupted by user")
    except Exception as e:
        print(f"\n\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
