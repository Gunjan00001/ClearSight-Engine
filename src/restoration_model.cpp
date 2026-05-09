// ============================================================================
// ClearSight Vision Engine — Image Restoration Model Implementation
// ============================================================================

#include "clearsight/restoration_model.h"
#include "clearsight/common.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <iostream>

namespace clearsight {

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
RestorationModel::RestorationModel(const std::string& modelPath, int inputSize)
    : env_(ORT_LOGGING_LEVEL_WARNING, "ClearSight-Restoration")
    , inputSize_(inputSize)
{
    // Configure session for CPU execution (edge-friendly).
    sessionOpts_.SetIntraOpNumThreads(2);
    sessionOpts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Load the ONNX model.
    try {
#ifdef _WIN32
        std::wstring wpath(modelPath.begin(), modelPath.end());
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), sessionOpts_);
#else
        session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), sessionOpts_);
#endif
    } catch (const Ort::Exception& e) {
        throw std::runtime_error(
            "Failed to load restoration model '" + modelPath + "': " + e.what());
    }

    // Cache input tensor names.
    size_t numInputs = session_->GetInputCount();
    inputNamesOwned_.reserve(numInputs);
    inputNames_.reserve(numInputs);
    for (size_t i = 0; i < numInputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator_);
        inputNamesOwned_.emplace_back(name.get());
        inputNames_.push_back(inputNamesOwned_.back().c_str());
    }

    // Cache output tensor names.
    size_t numOutputs = session_->GetOutputCount();
    outputNamesOwned_.reserve(numOutputs);
    outputNames_.reserve(numOutputs);
    for (size_t i = 0; i < numOutputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator_);
        outputNamesOwned_.emplace_back(name.get());
        outputNames_.push_back(outputNamesOwned_.back().c_str());
    }

    std::cout << "[Restoration] Model loaded: " << modelPath
              << "  inputs=" << numInputs
              << "  outputs=" << numOutputs << "\n";
}

// ---------------------------------------------------------------------------
// Preprocess: BGR cv::Mat → CHW float vector normalised to [0, 1]
// ---------------------------------------------------------------------------
std::vector<float> RestorationModel::preprocess(const cv::Mat& frame) const
{
    cv::Mat resized, rgb, floatImg;

    // Resize to model input dimensions.
    cv::resize(frame, resized, cv::Size(inputSize_, inputSize_));

    // BGR → RGB.
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // Convert to float32 and normalise to [0, 1].
    rgb.convertTo(floatImg, CV_32FC3, 1.0 / 255.0);

    // HWC → CHW packing into a contiguous float buffer.
    const int channels = 3;
    const int area     = inputSize_ * inputSize_;
    std::vector<float> blob(channels * area);

    // Split into separate channel planes.
    std::vector<cv::Mat> planes(channels);
    cv::split(floatImg, planes);

    for (int c = 0; c < channels; ++c) {
        std::memcpy(blob.data() + c * area,
                    planes[c].data,
                    area * sizeof(float));
    }

    return blob;
}

// ---------------------------------------------------------------------------
// Postprocess: output tensor (CHW, [0,1]) → BGR cv::Mat
// ---------------------------------------------------------------------------
cv::Mat RestorationModel::postprocess(const float* outputData,
                                      const cv::Size& originalSize) const
{
    const int channels = 3;
    const int area     = inputSize_ * inputSize_;

    // Build per-channel cv::Mat wrappers (no copy — just point into buffer).
    std::vector<cv::Mat> planes(channels);
    for (int c = 0; c < channels; ++c) {
        planes[c] = cv::Mat(inputSize_, inputSize_, CV_32FC1,
                            const_cast<float*>(outputData + c * area));
    }

    // Merge channels → HWC float image.
    cv::Mat merged;
    cv::merge(planes, merged);

    // Clip to [0, 1] and convert to uint8.
    cv::Mat clipped;
    merged.convertTo(clipped, CV_8UC3, 255.0);

    // RGB → BGR for OpenCV convention.
    cv::Mat bgr;
    cv::cvtColor(clipped, bgr, cv::COLOR_RGB2BGR);

    // Resize back to original frame dimensions.
    cv::Mat output;
    cv::resize(bgr, output, originalSize);

    return output;
}

// ---------------------------------------------------------------------------
// restore() — end-to-end: preprocess → ONNX inference → postprocess
// ---------------------------------------------------------------------------
cv::Mat RestorationModel::restore(const cv::Mat& degradedFrame)
{
    if (degradedFrame.empty()) {
        throw std::runtime_error("[Restoration] Empty frame received.");
    }

    const cv::Size originalSize = degradedFrame.size();

    // 1. Preprocess.
    auto blob = preprocess(degradedFrame);

    // 2. Build input tensor.
    std::array<int64_t, 4> inputShape = {1, 3, inputSize_, inputSize_};
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo, blob.data(), blob.size(),
        inputShape.data(), inputShape.size());

    // 3. Run inference.
    auto t0 = std::chrono::high_resolution_clock::now();

    auto outputTensors = session_->Run(
        Ort::RunOptions{nullptr},
        inputNames_.data(),  &inputTensor, 1,
        outputNames_.data(), outputNames_.size());

    auto t1 = std::chrono::high_resolution_clock::now();
    lastInferenceMs_ = elapsedMs(t0, t1);

    // 4. Postprocess.
    const float* outputData = outputTensors[0].GetTensorData<float>();
    return postprocess(outputData, originalSize);
}

} // namespace clearsight
