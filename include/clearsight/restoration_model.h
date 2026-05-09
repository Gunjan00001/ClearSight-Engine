#pragma once

// ============================================================================
// ClearSight Vision Engine — Image Restoration Model (ONNX)
//
// Wraps an ONNX-exported image restoration network (derain / defog / low-light
// enhancement).  The model is assumed to accept a [1, 3, H, W] float tensor
// normalised to [0, 1] and output a tensor of the same shape.
// ============================================================================

#include <string>
#include <vector>
#include <memory>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

namespace clearsight {

class RestorationModel {
public:
    // -----------------------------------------------------------------------
    // Construction — loads the ONNX model into an Ort::Session.
    //
    //   modelPath  : filesystem path to the .onnx file
    //   inputSize  : square side length the model was trained on (e.g. 256)
    // -----------------------------------------------------------------------
    explicit RestorationModel(const std::string& modelPath, int inputSize = 256);

    // Non-copyable, movable.
    RestorationModel(const RestorationModel&) = delete;
    RestorationModel& operator=(const RestorationModel&) = delete;
    RestorationModel(RestorationModel&&) noexcept = default;
    RestorationModel& operator=(RestorationModel&&) noexcept = default;

    ~RestorationModel() = default;

    // -----------------------------------------------------------------------
    // Restore a single frame.
    //
    //   degradedFrame : input BGR cv::Mat (any size; will be resized)
    //   returns       : restored BGR cv::Mat at original input resolution
    // -----------------------------------------------------------------------
    cv::Mat restore(const cv::Mat& degradedFrame);

    // Latency of the most recent restore() call (model execution only).
    float getLastInferenceTimeMs() const noexcept { return lastInferenceMs_; }

private:
    // Preprocessing: BGR → RGB, resize, normalise [0,1], HWC → CHW
    std::vector<float> preprocess(const cv::Mat& frame) const;

    // Postprocessing: CHW → HWC, denormalise, resize back, RGB → BGR
    cv::Mat postprocess(const float* outputData, const cv::Size& originalSize) const;

    // ONNX Runtime objects
    Ort::Env                       env_;
    Ort::SessionOptions            sessionOpts_;
    std::unique_ptr<Ort::Session>  session_;
    Ort::AllocatorWithDefaultOptions allocator_;

    // Cached input / output tensor metadata
    std::vector<const char*> inputNames_;
    std::vector<const char*> outputNames_;
    std::vector<std::string> inputNamesOwned_;
    std::vector<std::string> outputNamesOwned_;

    int   inputSize_;
    float lastInferenceMs_ = 0.0f;
};

} // namespace clearsight
