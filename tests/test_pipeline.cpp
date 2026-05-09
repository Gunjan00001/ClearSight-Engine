// ============================================================================
// ClearSight Vision Engine — Integration Test
//
// Basic smoke test: constructs a Pipeline with dummy/real models and
// processes a synthetic frame to verify the end-to-end data flow compiles
// and links correctly.
// ============================================================================

#include "clearsight/pipeline.h"
#include "clearsight/common.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <cassert>
#include <stdexcept>

int main(int argc, char* argv[])
{
    if (argc < 3) {
        std::cerr << "Usage: clearsight_test <detection_model.onnx> <class_list.txt>"
                  << " [restoration_model.onnx]\n";
        return 1;
    }

    clearsight::PipelineConfig config;
    config.detectionModelPath = argv[1];
    config.classListPath      = argv[2];

    if (argc >= 4) {
        config.restorationModelPath = argv[3];
        config.enableRestoration    = true;
    } else {
        config.enableRestoration = false;
    }

    std::cout << "=== ClearSight Integration Test ===\n\n";

    // ---- Test 1: Pipeline construction ------------------------------------
    std::cout << "[Test 1] Constructing pipeline... ";
    clearsight::Pipeline pipeline(config);
    std::cout << "OK\n";

    // ---- Test 2: Process a synthetic frame --------------------------------
    std::cout << "[Test 2] Processing synthetic 640x480 frame... ";

    // Create a synthetic BGR image (gradient pattern).
    cv::Mat syntheticFrame(480, 640, CV_8UC3);
    for (int r = 0; r < syntheticFrame.rows; ++r) {
        for (int c = 0; c < syntheticFrame.cols; ++c) {
            syntheticFrame.at<cv::Vec3b>(r, c) = cv::Vec3b(
                static_cast<uchar>(r % 256),
                static_cast<uchar>(c % 256),
                static_cast<uchar>((r + c) % 256));
        }
    }

    try {
        clearsight::InferenceResult result = pipeline.processSingleFrame(syntheticFrame);

        std::cout << "OK\n";
        std::cout << "  Frame ID         : " << result.frameId << "\n";
        std::cout << "  Timestamp (ms)   : " << result.timestampMs << "\n";
        std::cout << "  Detections       : " << result.detections.size() << "\n";
        std::cout << "  Inference time   : " << result.inferenceTimeMs << " ms\n";
        std::cout << "  Restoration time : " << result.restorationTimeMs << " ms\n";

        // Validate basic invariants.
        assert(result.frameId == 1);
        assert(result.timestampMs > 0);
        assert(result.inferenceTimeMs >= 0.0f);

        for (const auto& det : result.detections) {
            std::cout << "    [" << det.classId << "] "
                      << det.className << "  conf=" << det.confidence
                      << "  bbox=(" << det.bbox.x << "," << det.bbox.y
                      << "," << det.bbox.w << "," << det.bbox.h << ")\n";
            assert(det.confidence >= 0.0f && det.confidence <= 1.0f);
        }

    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n=== All tests passed. ===\n";
    return 0;
}
