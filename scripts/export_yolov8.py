#!/usr/bin/env python3
"""
ClearSight Vision Engine — YOLOv8 ONNX Export Script

Exports a YOLOv8 model (.pt) to ONNX format for use with ONNX Runtime
in the C++ inference pipeline.

Usage:
    python scripts/export_yolov8.py [--model yolov8n.pt] [--imgsz 640] [--output models/]

Requirements (install in ClearSight-Vision-Engine-venv):
    pip install ultralytics onnx onnxsim
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 model to ONNX format.")
    parser.add_argument(
        "--model", type=str, default="yolov8n.pt",
        help="Path to YOLOv8 .pt weights (default: yolov8n.pt)")
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Input image size for the model (default: 640)")
    parser.add_argument(
        "--output", type=str, default="models",
        help="Output directory for the .onnx file (default: models/)")
    parser.add_argument(
        "--opset", type=int, default=12,
        help="ONNX opset version (default: 12)")
    parser.add_argument(
        "--simplify", action="store_true", default=True,
        help="Simplify the ONNX graph (default: True)")
    parser.add_argument(
        "--fp16", action="store_true", default=False,
        help="Export with FP16 precision (default: False)")

    args = parser.parse_args()

    # Ensure output directory exists.
    os.makedirs(args.output, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: 'ultralytics' package not found.")
        print("Install it with: pip install ultralytics")
        sys.exit(1)

    print(f"[Export] Loading model: {args.model}")
    model = YOLO(args.model)

    print(f"[Export] Exporting to ONNX (opset={args.opset}, "
          f"imgsz={args.imgsz}, simplify={args.simplify}, "
          f"fp16={args.fp16})")

    export_path = model.export(
        format="onnx",
        opset=args.opset,
        simplify=args.simplify,
        dynamic=False,
        imgsz=args.imgsz,
        half=args.fp16,
    )

    # Move to output directory if needed.
    if export_path and os.path.dirname(export_path) != os.path.abspath(args.output):
        import shutil
        dest = os.path.join(args.output, os.path.basename(export_path))
        shutil.move(export_path, dest)
        export_path = dest

    print(f"[Export] Model exported to: {export_path}")
    print("[Export] Done.")


if __name__ == "__main__":
    main()
