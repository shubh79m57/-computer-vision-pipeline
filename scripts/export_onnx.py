"""Export Model to ONNX Format"""
import argparse
import torch
from pathlib import Path
from ultralytics import YOLO
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.classification import EfficientNetClassifier, ResNetClassifier


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Export models to ONNX')
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['yolo', 'efficientnet', 'resnet'],
        required=True,
        help='Model type to export'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to model weights'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output ONNX file path'
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        nargs='+',
        default=[640, 640],
        help='Input image size (height width)'
    )
    parser.add_argument(
        '--dynamic',
        action='store_true',
        help='Enable dynamic batch size'
    )
    parser.add_argument(
        '--simplify',
        action='store_true',
        help='Simplify ONNX model'
    )
    parser.add_argument(
        '--opset',
        type=int,
        default=12,
        help='ONNX opset version'
    )
    
    return parser.parse_args()


def export_yolo(args):
    """Export YOLO model to ONNX."""
    print(f"Loading YOLO model from {args.model_path}")
    model = YOLO(args.model_path)
    
    output_path = args.output or args.model_path.replace('.pt', '.onnx')
    
    print(f"Exporting to {output_path}")
    model.export(
        format='onnx',
        imgsz=args.imgsz,
        dynamic=args.dynamic,
        simplify=args.simplify,
        opset=args.opset
    )
    
    print(f"YOLO model exported successfully to {output_path}")


def export_efficientnet(args):
    """Export EfficientNet model to ONNX."""
    print(f"Loading EfficientNet model from {args.model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path)
    model_name = checkpoint.get('model_name', 'efficientnet_b3')
    num_classes = checkpoint.get('num_classes', 1000)
    
    classifier = EfficientNetClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        device='cpu'
    )
    classifier.load(args.model_path)
    
    # Create dummy input
    if len(args.imgsz) == 1:
        imgsz = (args.imgsz[0], args.imgsz[0])
    else:
        imgsz = tuple(args.imgsz)
    
    dummy_input = torch.randn(1, 3, imgsz[0], imgsz[1])
    
    output_path = args.output or args.model_path.replace('.pth', '.onnx')
    
    print(f"Exporting to {output_path}")
    torch.onnx.export(
        classifier.model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} if args.dynamic else None
    )
    
    print(f"EfficientNet model exported successfully to {output_path}")


def export_resnet(args):
    """Export ResNet model to ONNX."""
    print(f"Loading ResNet model from {args.model_path}")
    
    checkpoint = torch.load(args.model_path)
    model_name = checkpoint.get('model_name', 'resnet50')
    num_classes = checkpoint.get('num_classes', 1000)
    
    classifier = ResNetClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        device='cpu'
    )
    classifier.load(args.model_path)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    output_path = args.output or args.model_path.replace('.pth', '.onnx')
    
    print(f"Exporting to {output_path}")
    torch.onnx.export(
        classifier.model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} if args.dynamic else None
    )
    
    print(f"ResNet model exported successfully to {output_path}")


def main():
    """Main export function."""
    args = parse_args()
    
    if args.model_type == 'yolo':
        export_yolo(args)
    elif args.model_type == 'efficientnet':
        export_efficientnet(args)
    elif args.model_type == 'resnet':
        export_resnet(args)


if __name__ == '__main__':
    main()
