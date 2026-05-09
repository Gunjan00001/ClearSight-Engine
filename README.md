# ClearSight Vision Engine

[![C++](https://img.shields.io/badge/C++-17-blue.svg)](https://isocpp.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Supported-blue.svg)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
[![gRPC](https://img.shields.io/badge/gRPC-Enabled-244c5a.svg)](https://grpc.io/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Raspberry%20Pi-lightgrey.svg)]()

**ClearSight Vision Engine** is a real-time C++ inference pipeline designed for constrained edge hardware. It chains a PyTorch-trained image restoration model with a YOLOv8 object detector to enable end-to-end autonomous perception, even under adversarial weather conditions.

---

## 🚀 Key Features

* **Real-Time Edge Inference:** Engineered from the ground up in C++ using ONNX Runtime, specifically optimized for edge devices like the Raspberry Pi 4.
* **Dual-Model Pipeline:** Seamlessly chains an image restoration model (to clear rain, fog, or low-light artifacts) directly into a YOLOv8 detection model.
* **gRPC Service Interface:** Exposes real-time bounding box detections and confidence scores via gRPC, allowing decoupled, modular integration into downstream UAV and robotics systems.
* **Adversarial Robustness:** Fully validated software-hardware stack designed to maintain high accuracy in challenging environments.
* **Quantization Support:** Benchmarked for latency-accuracy trade-offs across multiple quantization levels (FP32, INT8) to maximize performance on constrained hardware.

## 🏗️ Architecture

```
┌─────────────┐     ┌─────────────────┐     ┌──────────────────┐     ┌─────────────┐
│ Video Input │ ──▶ │ Restoration Node│ ──▶ │  Detection Node  │ ──▶ │ gRPC Server │
│  (OpenCV)   │     │    (ONNX)       │     │  YOLOv8 (ONNX)   │     │  (Streaming) │
└─────────────┘     └─────────────────┘     └──────────────────┘     └─────────────┘
                     Defog / Derain          Bounding Boxes +          Broadcasts to
                     Low-light enhance       Class + Confidence        client apps
```

1. **Input Stream:** Captures video feeds via OpenCV.
2. **Restoration Node (ONNX):** Pre-processes the frame using a trained restoration model to remove environmental noise (fog/rain).
3. **Detection Node (ONNX):** Runs YOLOv8 on the restored frame to identify objects.
4. **gRPC Server:** Broadcasts detection data (bounding boxes, classes, confidence scores) to listening client applications.

## 📁 Project Structure

```
ClearSight-Engine/
├── CMakeLists.txt                # Build system
├── proto/
│   └── clearsight.proto          # gRPC service definition
├── include/clearsight/
│   ├── common.h                  # Shared types (Detection, BBox, PipelineConfig)
│   ├── restoration_model.h       # Restoration ONNX wrapper
│   ├── detection_model.h         # YOLOv8 ONNX wrapper
│   ├── pipeline.h                # Dual-model pipeline orchestrator
│   └── grpc_server.h             # gRPC service implementation
├── src/
│   ├── restoration_model.cpp
│   ├── detection_model.cpp
│   ├── pipeline.cpp
│   ├── grpc_server.cpp
│   └── main.cpp                  # CLI entry point
├── scripts/
│   ├── export_yolov8.py          # Export YOLOv8 .pt → .onnx
│   └── export_restoration.py     # Export restoration model → .onnx
├── config/
│   └── coco_classes.txt          # 80 COCO class labels
├── models/                       # Place .onnx files here
└── tests/
    └── test_pipeline.cpp         # Integration test
```

## 🛠️ Prerequisites

* **OS:** Linux (Ubuntu 20.04/22.04 or Raspberry Pi OS)
* **Compiler:** GCC (supports C++17)
* **Libraries:**
  * [OpenCV](https://opencv.org/) (4.x)
  * [ONNX Runtime](https://onnxruntime.ai/) (C++ API)
  * [gRPC](https://grpc.io/docs/languages/cpp/) & Protocol Buffers
  * CMake (3.15+)

## ⚙️ Build and Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Gunjan00001/ClearSight-Engine.git
   cd ClearSight-Engine
   ```

2. **Create Python virtual environment (for model export scripts):**
   ```bash
   python3 -m venv ClearSight-Vision-Engine-venv
   source ClearSight-Vision-Engine-venv/bin/activate
   pip install ultralytics torch torchvision onnx onnxsim
   ```

3. **Export models to ONNX:**
   ```bash
   # YOLOv8
   python scripts/export_yolov8.py --model yolov8n.pt --output models/

   # Restoration model (edit script for your architecture)
   python scripts/export_restoration.py --checkpoint path/to/model.pth \
                                         --output models/restoration.onnx
   ```

4. **Build the C++ engine:**
   ```bash
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release \
            -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
   make -j$(nproc)
   ```

## 🚀 Usage

### Start the gRPC Server

```bash
./build/clearsight_engine \
    --detection-model models/yolov8n.onnx \
    --class-list config/coco_classes.txt \
    --restoration-model models/restoration.onnx \
    --source /dev/video0 \
    --port 50051
```

### CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--detection-model` | Path to YOLOv8 ONNX model | *required* |
| `--class-list` | Path to class names file | *required* |
| `--restoration-model` | Path to restoration ONNX model | *(disabled)* |
| `--source` | Camera index or video file path | `0` |
| `--port` | gRPC listen port | `50051` |
| `--no-restore` | Disable restoration stage | `false` |
| `--conf-threshold` | Detection confidence threshold | `0.45` |
| `--nms-threshold` | NMS IoU threshold | `0.50` |
| `--restore-size` | Restoration model input size | `256` |
| `--detect-size` | Detection model input size | `640` |

### Run without restoration (detection only):

```bash
./build/clearsight_engine \
    --detection-model models/yolov8n.onnx \
    --class-list config/coco_classes.txt \
    --no-restore \
    --source test_video.mp4
```

### Run the integration test:

```bash
./build/clearsight_test models/yolov8n.onnx config/coco_classes.txt
```

## 📡 gRPC API

The engine exposes two RPCs defined in `proto/clearsight.proto`:

| RPC | Type | Description |
|-----|------|-------------|
| `DetectFrame` | Unary | Send a single encoded image, receive detections |
| `StreamDetections` | Server Streaming | Subscribe to live detection feed |

### Example: Python gRPC Client

```python
import grpc
import clearsight_pb2
import clearsight_pb2_grpc

channel = grpc.insecure_channel("localhost:50051")
stub = clearsight_pb2_grpc.VisionServiceStub(channel)

# Stream detections from camera
request = clearsight_pb2.StreamRequest(
    source="/dev/video0",
    enable_restoration=True,
    confidence_threshold=0.5,
    nms_threshold=0.45,
)

for response in stub.StreamDetections(request):
    print(f"Frame {response.frame_id}: {len(response.detections)} detections")
    for det in response.detections:
        print(f"  {det.class_name} ({det.confidence:.2f}) "
              f"@ [{det.bbox.x}, {det.bbox.y}, "
              f"{det.bbox.width}, {det.bbox.height}]")
```

## 📊 Performance Notes

| Configuration | Platform | Approx. Latency |
|---------------|----------|------------------|
| YOLOv8n FP32 (640×640) | Raspberry Pi 4 | ~300-500ms |
| YOLOv8n INT8 (640×640) | Raspberry Pi 4 | ~150-250ms |
| YOLOv8n FP32 (640×640) | x86 Desktop CPU | ~30-50ms |
| Restoration + YOLOv8n | Raspberry Pi 4 | ~500-800ms |

*Latencies are approximate and depend on model complexity and system load.*

## 📄 License

This project is for educational and research purposes.
