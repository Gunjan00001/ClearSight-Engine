// ============================================================================
// ClearSight Vision Engine — Pipeline Orchestrator Implementation
// ============================================================================

#include "clearsight/pipeline.h"
#include "clearsight/common.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <iostream>
#include <chrono>

namespace clearsight {

Pipeline::Pipeline(const PipelineConfig& config)
    : config_(config)
{
    std::cout << "[Pipeline] Loading detection model...\n";
    detector_ = std::make_unique<DetectionModel>(
        config_.detectionModelPath,
        config_.classListPath,
        config_.confidenceThreshold,
        config_.nmsThreshold,
        config_.detectionInputSize);

    if (config_.enableRestoration && !config_.restorationModelPath.empty()) {
        std::cout << "[Pipeline] Loading restoration model...\n";
        restorer_ = std::make_unique<RestorationModel>(
            config_.restorationModelPath,
            config_.restorationInputSize);
    } else {
        std::cout << "[Pipeline] Restoration disabled or no model path.\n";
    }
}

void Pipeline::setResultCallback(ResultCallback cb)
{
    callback_ = std::move(cb);
}

InferenceResult Pipeline::processSingleFrame(const cv::Mat& frame)
{
    InferenceResult result;
    result.frameId     = ++frameCounter_;
    result.timestampMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    cv::Mat processedFrame = frame;

    if (restorer_) {
        processedFrame = restorer_->restore(frame);
        result.restorationTimeMs = restorer_->getLastInferenceTimeMs();
    }

    result.detections      = detector_->detect(processedFrame);
    result.inferenceTimeMs = detector_->getLastInferenceTimeMs();

    return result;
}

void Pipeline::start()
{
    bool opened = false;
    try {
        int deviceId = std::stoi(config_.videoSource);
        opened = capture_.open(deviceId);
    } catch (...) {
        opened = capture_.open(config_.videoSource);
    }

    if (!opened || !capture_.isOpened()) {
        throw std::runtime_error(
            "[Pipeline] Cannot open video source: " + config_.videoSource);
    }

    std::cout << "[Pipeline] Video source opened: " << config_.videoSource << "\n";
    std::cout << "[Pipeline] Starting inference loop...\n";

    running_.store(true);
    cv::Mat frame;

    while (running_.load()) {
        if (!capture_.read(frame) || frame.empty()) {
            std::cout << "[Pipeline] End of video stream.\n";
            break;
        }

        InferenceResult result = processSingleFrame(frame);

        std::cout << "[Frame " << result.frameId << "] "
                  << result.detections.size() << " detection(s)  "
                  << "restore=" << result.restorationTimeMs << "ms  "
                  << "detect=" << result.inferenceTimeMs << "ms\n";

        if (callback_) {
            callback_(result);
        }
    }

    capture_.release();
    running_.store(false);
    std::cout << "[Pipeline] Stopped.\n";
}

void Pipeline::stop() noexcept
{
    running_.store(false);
}

} // namespace clearsight
