"""Training Script for YOLOv8"""
import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO
import torch


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train YOLOv8 model')
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/yolov8_config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to dataset YAML file'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8m.pt',
        help='Pretrained model weights'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size'
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Input image size'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='Device to use (0, 1, 2, ... or cpu)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='Number of dataloader workers'
    )
    parser.add_argument(
        '--project',
        type=str,
        default='runs/train',
        help='Project directory'
    )
    parser.add_argument(
        '--name',
        type=str,
        default='yolo_exp',
        help='Experiment name'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from last checkpoint'
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    args = parse_args()
    
    print(f"Starting YOLOv8 training...")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.data}")
    print(f"Device: {args.device}")
    
    # Load configuration
    if Path(args.config).exists():
        config = load_config(args.config)
        print(f"Loaded config from {args.config}")
    else:
        config = {}
        print("Using default configuration")
    
    # Initialize model
    model = YOLO(args.model)
    
    # Training parameters
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'project': args.project,
        'name': args.name,
        'resume': args.resume,
        'verbose': True,
    }
    
    # Add config parameters
    if 'training' in config:
        train_config = config['training']
        train_args.update({
            'optimizer': train_config.get('optimizer', 'AdamW'),
            'lr0': train_config.get('lr0', 0.001),
            'lrf': train_config.get('lrf', 0.01),
            'momentum': train_config.get('momentum', 0.937),
            'weight_decay': train_config.get('weight_decay', 0.0005),
            'warmup_epochs': train_config.get('warmup_epochs', 3),
        })
    
    if 'augmentation' in config:
        aug_config = config['augmentation']
        train_args.update({
            'hsv_h': aug_config.get('hsv_h', 0.015),
            'hsv_s': aug_config.get('hsv_s', 0.7),
            'hsv_v': aug_config.get('hsv_v', 0.4),
            'degrees': aug_config.get('degrees', 0.0),
            'translate': aug_config.get('translate', 0.1),
            'scale': aug_config.get('scale', 0.5),
            'shear': aug_config.get('shear', 0.0),
            'flipud': aug_config.get('flipud', 0.0),
            'fliplr': aug_config.get('fliplr', 0.5),
            'mosaic': aug_config.get('mosaic', 1.0),
            'mixup': aug_config.get('mixup', 0.0),
        })
    
    print("\nTraining parameters:")
    for key, value in train_args.items():
        print(f"  {key}: {value}")
    
    # Train model
    print("\nStarting training...")
    results = model.train(**train_args)
    
    # Validate
    print("\nValidating model...")
    metrics = model.val()
    
    print("\nTraining completed!")
    print(f"Best mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Best mAP@0.5: {metrics.box.map50:.4f}")
    
    # Export best model
    best_model_path = Path(args.project) / args.name / 'weights' / 'best.pt'
    print(f"\nBest model saved to: {best_model_path}")
    
    # Export to ONNX
    print("\nExporting to ONNX...")
    model.export(format='onnx')
    print("ONNX export completed!")


if __name__ == '__main__':
    main()
