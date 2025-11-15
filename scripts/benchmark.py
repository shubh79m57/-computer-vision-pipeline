# Benchmark Script for Computer Vision Models
"""Benchmark inference performance of various models"""
import argparse
import time
import numpy as np
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.detection import YOLODetector, DETRDetector
from models.classification import EfficientNetClassifier, ViTClassifier
from models.embeddings import CLIPEncoder


def benchmark_model(model, model_name: str, input_size: tuple, num_iterations: int = 100):
    """Benchmark a model's inference performance."""
    print(f"\nBenchmarking {model_name}...")
    
    # Create dummy input
    dummy_image = np.random.randint(0, 255, (*input_size, 3), dtype=np.uint8)
    
    # Warmup
    print("  Warming up...")
    for _ in range(10):
        _ = model.detect(dummy_image) if hasattr(model, 'detect') else model.predict(dummy_image)
    
    # Benchmark
    print(f"  Running {num_iterations} iterations...")
    times = []
    
    for _ in range(num_iterations):
        start = time.time()
        _ = model.detect(dummy_image) if hasattr(model, 'detect') else model.predict(dummy_image)
        times.append(time.time() - start)
    
    times = np.array(times) * 1000  # Convert to ms
    
    results = {
        'model': model_name,
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
        'max_ms': float(np.max(times)),
        'median_ms': float(np.median(times)),
        'fps': float(1000 / np.mean(times))
    }
    
    print(f"  Mean: {results['mean_ms']:.2f} ms")
    print(f"  Std: {results['std_ms']:.2f} ms")
    print(f"  FPS: {results['fps']:.2f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Benchmark computer vision models')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--iterations', type=int, default=100, help='Number of benchmark iterations')
    parser.add_argument('--output', type=str, default='benchmark_results.json', help='Output file')
    args = parser.parse_args()
    
    print("Computer Vision Pipeline Benchmarking")
    print("=" * 50)
    
    all_results = []
    
    # Benchmark YOLO
    try:
        yolo = YOLODetector(model_path='yolov8n.pt', device=args.device)
        results = benchmark_model(yolo, 'YOLOv8n', (640, 640), args.iterations)
        all_results.append(results)
    except Exception as e:
        print(f"Failed to benchmark YOLO: {e}")
    
    # Benchmark DETR
    try:
        detr = DETRDetector(device=args.device)
        results = benchmark_model(detr, 'DETR', (640, 640), args.iterations)
        all_results.append(results)
    except Exception as e:
        print(f"Failed to benchmark DETR: {e}")
    
    # Benchmark EfficientNet
    try:
        efficientnet = EfficientNetClassifier(device=args.device)
        results = benchmark_model(efficientnet, 'EfficientNet-B3', (300, 300), args.iterations)
        all_results.append(results)
    except Exception as e:
        print(f"Failed to benchmark EfficientNet: {e}")
    
    # Benchmark ViT
    try:
        vit = ViTClassifier(device=args.device)
        results = benchmark_model(vit, 'ViT-Base', (224, 224), args.iterations)
        all_results.append(results)
    except Exception as e:
        print(f"Failed to benchmark ViT: {e}")
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    for result in all_results:
        print(f"{result['model']}: {result['mean_ms']:.2f} ms ({result['fps']:.2f} FPS)")


if __name__ == '__main__':
    main()
