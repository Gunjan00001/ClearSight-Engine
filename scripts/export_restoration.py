#!/usr/bin/env python3
"""
ClearSight Vision Engine — Restoration Model ONNX Export Script

Exports a PyTorch image restoration model to ONNX format.  This is a
template script — adapt the model loading section for your specific
architecture (NAFNet, MPRNet, Restormer, etc.).

Usage:
    python scripts/export_restoration.py --checkpoint path/to/model.pth \
                                          --output models/restoration.onnx \
                                          --input-size 256

Requirements (install in ClearSight-Vision-Engine-venv):
    pip install torch torchvision onnx onnxsim
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Export a PyTorch restoration model to ONNX.")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to the PyTorch checkpoint (.pth / .pt)")
    parser.add_argument(
        "--output", type=str, default="models/restoration.onnx",
        help="Output ONNX file path (default: models/restoration.onnx)")
    parser.add_argument(
        "--input-size", type=int, default=256,
        help="Square input resolution the model expects (default: 256)")
    parser.add_argument(
        "--opset", type=int, default=12,
        help="ONNX opset version (default: 12)")
    parser.add_argument(
        "--simplify", action="store_true", default=True,
        help="Simplify ONNX graph with onnxsim (default: True)")

    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("Error: 'torch' package not found.")
        print("Install it with: pip install torch torchvision")
        sys.exit(1)

    # ==================================================================
    # MODEL LOADING — ADAPT THIS SECTION TO YOUR ARCHITECTURE
    # ==================================================================
    #
    # Example for a generic model saved as a full state_dict:
    #
    #   from your_model_module import YourRestorationNet
    #   model = YourRestorationNet()
    #   state = torch.load(args.checkpoint, map_location="cpu")
    #   model.load_state_dict(state)
    #
    # For a model saved with torch.save(model, path):
    #   model = torch.load(args.checkpoint, map_location="cpu")
    #
    # Placeholder below — loads entire object.
    # ==================================================================

    print(f"[Export] Loading checkpoint: {args.checkpoint}")
    model = torch.load(args.checkpoint, map_location="cpu")

    if isinstance(model, dict):
        print("[Export] ERROR: Checkpoint is a state_dict. You must "
              "instantiate your model class and call load_state_dict().")
        print("[Export] Edit the MODEL LOADING section in this script.")
        sys.exit(1)

    model.eval()

    # Create dummy input tensor.
    dummy_input = torch.randn(1, 3, args.input_size, args.input_size)

    # Export to ONNX.
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(f"[Export] Exporting to ONNX (opset={args.opset}, "
          f"input_size={args.input_size})")
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,  # Fixed size for edge deployment
    )

    print(f"[Export] Saved to: {args.output}")

    # Optional: simplify with onnxsim.
    if args.simplify:
        try:
            import onnx
            from onnxsim import simplify

            print("[Export] Simplifying ONNX graph...")
            onnx_model = onnx.load(args.output)
            simplified, ok = simplify(onnx_model)
            if ok:
                onnx.save(simplified, args.output)
                print("[Export] Simplified successfully.")
            else:
                print("[Export] Simplification failed — keeping original.")
        except ImportError:
            print("[Export] onnxsim not installed — skipping simplification.")

    print("[Export] Done.")


if __name__ == "__main__":
    main()
