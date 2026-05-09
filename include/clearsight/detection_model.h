#pragma once

// ============================================================================
// ClearSight Vision Engine — YOLOv8 Detection Model (ONNX)
//
// Wraps a YOLOv8 ONNX model for object detection.  Handles letterbox
// preprocessing, ONNX Runtime inference, output parsing (transposed
// [1, 84, 8400] tensor), and Non-Maximum Suppression via OpenCV.
// ============================================================================

#include <string>
#include <vector>
#include <memory>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "clearsight/common.h"

namespace clearsight {

class DetectionModel {
public:
    // -----------------------------------------------------------------------
    // Construction — loads YOLOv8 ONNX model and class label list.
    //
    //   modelPath     : path to yolov8*.onnx
    //   classListPath : path to text file with one class name per line
    //   confThreshold : minimum detection confidence to keep
    //   nmsThreshold  : IoU threshold for NMS
    //   inputSize     : model input resolution (typically 640)
    // -----------------------------------------------------------------------
    DetectionModel(const std::string& modelPath,
                   const std::string& classListPath,
                   float confThreshold = 0.45f,
                   float nmsThreshold  = 0.50f,
                   int   inputSize     = 640);

    // Non-copyable, movable.
    DetectionModel(const DetectionModel&) = delete;
    DetectionModel& operator=(const DetectionModel&) = delete;
    DetectionModel(DetectionModel&&) noexcept = default;
    DetectionModel& operator=(DetectionModel&&) noexcept = default;

    ~DetectionModel() = default;

    // -----------------------------------------------------------------------
    // Run detection on a single frame.
    //
    //   frame   : BGR cv::Mat (any size — will be letterboxed)
    //   returns : filtered detections with bboxes in original image coords
    // -----------------------------------------------------------------------
    std::vector<Detection> detect(const cv::Mat& frame);

    // Latency of the most recent detect() call (model execution only).
    float getLastInferenceTimeMs() const noexcept { return lastInferenceMs_; }

    // Accessor for loaded class names.
    const std::vector<std::string>& classNames() const noexcept { return classNames_; }

private:
    // ---- Preprocessing ----------------------------------------------------

    // Letterbox: resize preserving aspect ratio, pad with borderColor.
    // Outputs scale factor and offset used to map detections back.
    struct LetterboxInfo {
        float        scale;
        cv::Point2f  offset;   // (dx, dy) padding added
    };

    std::vector<float> preprocess(const cv::Mat& frame, LetterboxInfo& info) const;

    // ---- Postprocessing ---------------------------------------------------

    // Parse raw model output, apply confidence filter + NMS, rescale boxes.
    std::vector<Detection> postprocess(const float* outputData,
                                       int rows, int cols,
                                       const LetterboxInfo& info,
                                       const cv::Size& originalSize) const;

    // Load class names from a text file.
    static std::vector<std::string> loadClassNames(const std::string& path);

    // ---- ONNX Runtime objects ---------------------------------------------
    Ort::Env                       env_;
    Ort::SessionOptions            sessionOpts_;
    std::unique_ptr<Ort::Session>  session_;
    Ort::AllocatorWithDefaultOptions allocator_;

    std::vector<const char*> inputNames_;
    std::vector<const char*> outputNames_;
    std::vector<std::string> inputNamesOwned_;
    std::vector<std::string> outputNamesOwned_;

    // ---- Configuration ----------------------------------------------------
    std::vector<std::string> classNames_;
    float confThreshold_;
    float nmsThreshold_;
    int   inputSize_;
    float lastInferenceMs_ = 0.0f;
};

} // namespace clearsight
