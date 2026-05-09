#pragma once

// ============================================================================
// ClearSight Vision Engine — Common Types
//
// Lightweight POD structs and type aliases shared across all engine modules.
// ============================================================================

#include <string>
#include <vector>
#include <chrono>
#include <functional>

namespace clearsight {

// ---------------------------------------------------------------------------
// Bounding box in pixel coordinates (top-left origin).
// ---------------------------------------------------------------------------
struct BBox {
    float x = 0.0f;      // top-left x
    float y = 0.0f;      // top-left y
    float w = 0.0f;      // width
    float h = 0.0f;      // height
};

// ---------------------------------------------------------------------------
// A single object detection result.
// ---------------------------------------------------------------------------
struct Detection {
    int         classId    = -1;
    std::string className;
    float       confidence = 0.0f;
    BBox        bbox;
};

// ---------------------------------------------------------------------------
// Aggregated result for one processed frame.
// ---------------------------------------------------------------------------
struct InferenceResult {
    int64_t                frameId          = 0;
    int64_t                timestampMs      = 0;
    std::vector<Detection> detections;
    float                  inferenceTimeMs  = 0.0f;   // detection model
    float                  restorationTimeMs = 0.0f;  // restoration model (0 if skipped)
};

// ---------------------------------------------------------------------------
// Pipeline configuration — everything needed to construct the engine.
// ---------------------------------------------------------------------------
struct PipelineConfig {
    // Model paths
    std::string restorationModelPath;
    std::string detectionModelPath;
    std::string classListPath;

    // Video source (device index as string, or file path)
    std::string videoSource = "0";

    // Inference thresholds
    float confidenceThreshold = 0.45f;
    float nmsThreshold        = 0.50f;

    // Restoration control
    bool enableRestoration = true;

    // Model input dimensions
    int restorationInputSize = 256;
    int detectionInputSize   = 640;

    // gRPC
    std::string grpcAddress = "0.0.0.0:50051";
};

// Convenience alias for result callbacks.
using ResultCallback = std::function<void(const InferenceResult&)>;

// ---------------------------------------------------------------------------
// Timer helper — returns elapsed milliseconds between two time points.
// ---------------------------------------------------------------------------
inline float elapsedMs(
    const std::chrono::high_resolution_clock::time_point& start,
    const std::chrono::high_resolution_clock::time_point& end)
{
    return std::chrono::duration<float, std::milli>(end - start).count();
}

} // namespace clearsight
