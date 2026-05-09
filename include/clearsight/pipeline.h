#pragma once

// ============================================================================
// ClearSight Vision Engine — Pipeline Orchestrator
//
// Captures video frames, optionally runs restoration, then runs YOLOv8
// detection, and delivers results via a registered callback.  The pipeline
// runs on a blocking loop that can be stopped from any thread.
// ============================================================================

#include <atomic>
#include <memory>
#include <functional>

#include <opencv2/videoio.hpp>

#include "clearsight/common.h"
#include "clearsight/restoration_model.h"
#include "clearsight/detection_model.h"

namespace clearsight {

class Pipeline {
public:
    // -----------------------------------------------------------------------
    // Construct the pipeline from a configuration struct.
    //
    // Models are loaded eagerly so that any path/format errors surface
    // immediately rather than on the first frame.
    // -----------------------------------------------------------------------
    explicit Pipeline(const PipelineConfig& config);

    // Non-copyable, non-movable (owns ONNX sessions + capture device).
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    ~Pipeline() = default;

    // -----------------------------------------------------------------------
    // Register a callback invoked once per processed frame.
    // Must be set before calling start().
    // -----------------------------------------------------------------------
    void setResultCallback(ResultCallback cb);

    // -----------------------------------------------------------------------
    // Run the capture → restore → detect loop.
    //
    //   Blocking — returns when stop() is called or the video source ends.
    //   Throws std::runtime_error if the video source cannot be opened.
    // -----------------------------------------------------------------------
    void start();

    // -----------------------------------------------------------------------
    // Process a single pre-loaded frame (used by the unary gRPC call).
    // -----------------------------------------------------------------------
    InferenceResult processSingleFrame(const cv::Mat& frame);

    // -----------------------------------------------------------------------
    // Signal the run loop to exit.  Thread-safe.
    // -----------------------------------------------------------------------
    void stop() noexcept;

    // Whether the pipeline is currently running.
    bool isRunning() const noexcept { return running_.load(); }

private:
    PipelineConfig config_;

    std::unique_ptr<RestorationModel> restorer_;
    std::unique_ptr<DetectionModel>   detector_;

    cv::VideoCapture   capture_;
    std::atomic<bool>  running_{false};
    int64_t            frameCounter_ = 0;
    ResultCallback     callback_;
};

} // namespace clearsight
