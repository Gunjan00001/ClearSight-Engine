// ============================================================================
// ClearSight Vision Engine — YOLOv8 Detection Model Implementation
// ============================================================================

#include "clearsight/detection_model.h"
#include "clearsight/common.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <cmath>

namespace clearsight {

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
DetectionModel::DetectionModel(const std::string& modelPath,
                               const std::string& classListPath,
                               float confThreshold,
                               float nmsThreshold,
                               int   inputSize)
    : env_(ORT_LOGGING_LEVEL_WARNING, "ClearSight-Detection")
    , confThreshold_(confThreshold)
    , nmsThreshold_(nmsThreshold)
    , inputSize_(inputSize)
{
    // Load class names first (validates path early).
    classNames_ = loadClassNames(classListPath);

    // Configure session.
    sessionOpts_.SetIntraOpNumThreads(2);
    sessionOpts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Load model.
    try {
#ifdef _WIN32
        std::wstring wpath(modelPath.begin(), modelPath.end());
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), sessionOpts_);
#else
        session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), sessionOpts_);
#endif
    } catch (const Ort::Exception& e) {
        throw std::runtime_error(
            "Failed to load detection model '" + modelPath + "': " + e.what());
    }

    // Cache input names.
    size_t numInputs = session_->GetInputCount();
    inputNamesOwned_.reserve(numInputs);
    inputNames_.reserve(numInputs);
    for (size_t i = 0; i < numInputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator_);
        inputNamesOwned_.emplace_back(name.get());
        inputNames_.push_back(inputNamesOwned_.back().c_str());
    }

    // Cache output names.
    size_t numOutputs = session_->GetOutputCount();
    outputNamesOwned_.reserve(numOutputs);
    outputNames_.reserve(numOutputs);
    for (size_t i = 0; i < numOutputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator_);
        outputNamesOwned_.emplace_back(name.get());
        outputNames_.push_back(outputNamesOwned_.back().c_str());
    }

    std::cout << "[Detection] Model loaded: " << modelPath
              << "  classes=" << classNames_.size()
              << "  conf=" << confThreshold_
              << "  nms=" << nmsThreshold_ << "\n";
}

// ---------------------------------------------------------------------------
// Load class names from a text file (one name per line).
// ---------------------------------------------------------------------------
std::vector<std::string> DetectionModel::loadClassNames(const std::string& path)
{
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open class list file: " + path);
    }

    std::vector<std::string> names;
    std::string line;
    while (std::getline(ifs, line)) {
        // Trim trailing whitespace / CR.
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) {
            names.push_back(std::move(line));
        }
    }
    return names;
}

// ---------------------------------------------------------------------------
// Preprocess: letterbox + normalise + HWC→CHW
// ---------------------------------------------------------------------------
std::vector<float> DetectionModel::preprocess(const cv::Mat& frame,
                                              LetterboxInfo& info) const
{
    const int targetW = inputSize_;
    const int targetH = inputSize_;

    // Compute scale to fit the image inside [targetW x targetH].
    float scaleW = static_cast<float>(targetW) / frame.cols;
    float scaleH = static_cast<float>(targetH) / frame.rows;
    float scale  = std::min(scaleW, scaleH);

    int newW = static_cast<int>(frame.cols * scale);
    int newH = static_cast<int>(frame.rows * scale);

    // Padding to centre the resized image.
    float dx = (targetW - newW) / 2.0f;
    float dy = (targetH - newH) / 2.0f;

    info.scale  = scale;
    info.offset = cv::Point2f(dx, dy);

    // Resize.
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(newW, newH));

    // Create letterboxed canvas (grey border).
    cv::Mat letterboxed(targetH, targetW, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(letterboxed(cv::Rect(
        static_cast<int>(dx), static_cast<int>(dy), newW, newH)));

    // BGR → RGB.
    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);

    // Convert to float32 and normalise to [0, 1].
    cv::Mat floatImg;
    rgb.convertTo(floatImg, CV_32FC3, 1.0 / 255.0);

    // HWC → CHW.
    const int channels = 3;
    const int area     = targetW * targetH;
    std::vector<float> blob(channels * area);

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
// Postprocess: parse YOLOv8 output tensor, filter, NMS, rescale.
//
// YOLOv8 output shape: [1, (4 + numClasses), numAnchors]
//   — 4 box coords (cx, cy, w, h) followed by numClasses confidence scores
//   — 8400 anchors for a 640×640 input
//
// The tensor is transposed compared to YOLOv5 (anchors on the last axis).
// ---------------------------------------------------------------------------
std::vector<Detection> DetectionModel::postprocess(
    const float* outputData,
    int rows,   // = 4 + numClasses (84 for COCO)
    int cols,   // = numAnchors (8400)
    const LetterboxInfo& info,
    const cv::Size& originalSize) const
{
    const int numClasses = static_cast<int>(classNames_.size());

    std::vector<cv::Rect> boxes;
    std::vector<float>    confidences;
    std::vector<int>      classIds;

    // Iterate over each anchor (column in the transposed tensor).
    for (int a = 0; a < cols; ++a) {
        // Find the class with the highest score for this anchor.
        float maxScore = -1.0f;
        int   maxClassId = -1;

        for (int c = 0; c < numClasses; ++c) {
            // Row index: 4 (skip box coords) + c;  column index: a
            float score = outputData[(4 + c) * cols + a];
            if (score > maxScore) {
                maxScore   = score;
                maxClassId = c;
            }
        }

        if (maxScore < confThreshold_) {
            continue;
        }

        // Extract box coordinates (centre-x, centre-y, width, height).
        float cx = outputData[0 * cols + a];
        float cy = outputData[1 * cols + a];
        float bw = outputData[2 * cols + a];
        float bh = outputData[3 * cols + a];

        // Convert from centre to top-left.
        float x = cx - bw * 0.5f;
        float y = cy - bh * 0.5f;

        // Remove letterbox padding and rescale to original image coords.
        x = (x - info.offset.x) / info.scale;
        y = (y - info.offset.y) / info.scale;
        bw /= info.scale;
        bh /= info.scale;

        // Clamp to image boundaries.
        x  = std::max(0.0f, x);
        y  = std::max(0.0f, y);
        bw = std::min(bw, static_cast<float>(originalSize.width)  - x);
        bh = std::min(bh, static_cast<float>(originalSize.height) - y);

        boxes.emplace_back(static_cast<int>(x), static_cast<int>(y),
                           static_cast<int>(bw), static_cast<int>(bh));
        confidences.push_back(maxScore);
        classIds.push_back(maxClassId);
    }

    // Apply Non-Maximum Suppression.
    std::vector<int> nmsIndices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold_, nmsThreshold_, nmsIndices);

    // Build final Detection list.
    std::vector<Detection> results;
    results.reserve(nmsIndices.size());

    for (int idx : nmsIndices) {
        Detection det;
        det.classId    = classIds[idx];
        det.className  = (det.classId >= 0 &&
                          det.classId < static_cast<int>(classNames_.size()))
                             ? classNames_[det.classId]
                             : "unknown";
        det.confidence = confidences[idx];
        det.bbox.x     = static_cast<float>(boxes[idx].x);
        det.bbox.y     = static_cast<float>(boxes[idx].y);
        det.bbox.w     = static_cast<float>(boxes[idx].width);
        det.bbox.h     = static_cast<float>(boxes[idx].height);
        results.push_back(std::move(det));
    }

    return results;
}

// ---------------------------------------------------------------------------
// detect() — end-to-end: letterbox → ONNX → NMS → detections
// ---------------------------------------------------------------------------
std::vector<Detection> DetectionModel::detect(const cv::Mat& frame)
{
    if (frame.empty()) {
        throw std::runtime_error("[Detection] Empty frame received.");
    }

    const cv::Size originalSize = frame.size();

    // 1. Preprocess.
    LetterboxInfo lbInfo{};
    auto blob = preprocess(frame, lbInfo);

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

    // 4. Parse output shape.
    auto outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
    // Expected shape: [1, 84, 8400] for COCO with 640×640 input.
    int rows = static_cast<int>(outputShape[1]);  // 4 + numClasses
    int cols = static_cast<int>(outputShape[2]);   // numAnchors

    const float* outputData = outputTensors[0].GetTensorData<float>();

    // 5. Postprocess.
    return postprocess(outputData, rows, cols, lbInfo, originalSize);
}

} // namespace clearsight
