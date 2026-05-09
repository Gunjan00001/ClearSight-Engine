// ============================================================================
// ClearSight Vision Engine — gRPC Server Implementation
// ============================================================================

#include "clearsight/grpc_server.h"
#include "clearsight/pipeline.h"
#include "clearsight/common.h"

#include "clearsight.grpc.pb.h"
#include "clearsight.pb.h"

#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <thread>
#include <chrono>

namespace clearsight {

// ===========================================================================
// Helper: convert internal Detection → proto Detection
// ===========================================================================
static void fillProtoDetection(const clearsight::Detection& src,
                               ::clearsight::Detection* dst)
{
    dst->set_class_id(src.classId);
    dst->set_class_name(src.className);
    dst->set_confidence(src.confidence);

    auto* box = dst->mutable_bbox();
    box->set_x(src.bbox.x);
    box->set_y(src.bbox.y);
    box->set_width(src.bbox.w);
    box->set_height(src.bbox.h);
}

static void fillProtoResponse(const InferenceResult& result,
                               ::clearsight::DetectionResponse* resp)
{
    resp->set_frame_id(result.frameId);
    resp->set_timestamp_ms(result.timestampMs);
    resp->set_inference_time_ms(result.inferenceTimeMs);
    resp->set_restoration_time_ms(result.restorationTimeMs);

    for (const auto& det : result.detections) {
        fillProtoDetection(det, resp->add_detections());
    }
}

// ===========================================================================
// VisionServiceImpl
// ===========================================================================

VisionServiceImpl::VisionServiceImpl(const PipelineConfig& defaultConfig)
    : defaultConfig_(defaultConfig)
{
}

// ---------------------------------------------------------------------------
// Unary RPC: DetectFrame
// ---------------------------------------------------------------------------
grpc::Status VisionServiceImpl::DetectFrame(
    grpc::ServerContext* /*context*/,
    const ::clearsight::FrameRequest* request,
    ::clearsight::DetectionResponse* response)
{
    // Decode image from request bytes.
    const std::string& imgBytes = request->image_data();
    std::vector<uchar> buf(imgBytes.begin(), imgBytes.end());
    cv::Mat frame = cv::imdecode(buf, cv::IMREAD_COLOR);

    if (frame.empty()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "Failed to decode image data.");
    }

    try {
        Pipeline pipeline(defaultConfig_);
        InferenceResult result = pipeline.processSingleFrame(frame);
        fillProtoResponse(result, response);
    } catch (const std::exception& e) {
        return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    }

    return grpc::Status::OK;
}

// ---------------------------------------------------------------------------
// Server-streaming RPC: StreamDetections
// ---------------------------------------------------------------------------
grpc::Status VisionServiceImpl::StreamDetections(
    grpc::ServerContext* context,
    const ::clearsight::StreamRequest* request,
    grpc::ServerWriter<::clearsight::DetectionResponse>* writer)
{
    // Build config from request, falling back to defaults.
    PipelineConfig cfg = defaultConfig_;
    if (!request->source().empty()) {
        cfg.videoSource = request->source();
    }
    cfg.enableRestoration = request->enable_restoration();
    if (request->confidence_threshold() > 0.0f) {
        cfg.confidenceThreshold = request->confidence_threshold();
    }
    if (request->nms_threshold() > 0.0f) {
        cfg.nmsThreshold = request->nms_threshold();
    }

    try {
        Pipeline pipeline(cfg);

        // Register a callback that writes each result to the gRPC stream.
        pipeline.setResultCallback(
            [&](const InferenceResult& result) {
                ::clearsight::DetectionResponse resp;
                fillProtoResponse(result, &resp);
                if (!writer->Write(resp)) {
                    // Client disconnected.
                    pipeline.stop();
                }
            });

        // Run the pipeline on a separate thread so we can monitor cancellation.
        std::thread pipelineThread([&pipeline]() {
            try {
                pipeline.start();
            } catch (const std::exception& e) {
                std::cerr << "[StreamDetections] Pipeline error: "
                          << e.what() << "\n";
            }
        });

        // Poll for gRPC cancellation.
        while (pipeline.isRunning()) {
            if (context->IsCancelled()) {
                std::cout << "[StreamDetections] Client cancelled.\n";
                pipeline.stop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        if (pipelineThread.joinable()) {
            pipelineThread.join();
        }

    } catch (const std::exception& e) {
        return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    }

    return grpc::Status::OK;
}

// ===========================================================================
// GrpcServer
// ===========================================================================

GrpcServer::GrpcServer(const std::string& listenAddress,
                       const PipelineConfig& config)
    : listenAddress_(listenAddress)
    , config_(config)
{
}

void GrpcServer::run()
{
    service_ = std::make_unique<VisionServiceImpl>(config_);

    grpc::ServerBuilder builder;
    builder.AddListeningPort(listenAddress_, grpc::InsecureServerCredentials());
    builder.RegisterService(service_.get());

    server_ = builder.BuildAndStart();
    std::cout << "[gRPC] Server listening on " << listenAddress_ << "\n";

    server_->Wait();
}

void GrpcServer::shutdown()
{
    if (server_) {
        std::cout << "[gRPC] Shutting down...\n";
        server_->Shutdown();
    }
}

} // namespace clearsight
