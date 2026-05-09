#pragma once

// ============================================================================
// ClearSight Vision Engine — gRPC Server
//
// Implements the VisionService defined in clearsight.proto.
// Provides both a unary DetectFrame RPC and a server-streaming
// StreamDetections RPC that pushes results per captured frame.
// ============================================================================

#include <string>
#include <memory>

#include <grpcpp/grpcpp.h>

#include "clearsight/common.h"

// Forward-declare generated types (included in .cpp via generated headers).
namespace clearsight {
class FrameRequest;
class DetectionResponse;
class StreamRequest;
class VisionService;
}

namespace clearsight {

// ---------------------------------------------------------------------------
// Service implementation — lives behind the GrpcServer facade.
// ---------------------------------------------------------------------------
class VisionServiceImpl final : public VisionService::Service {
public:
    explicit VisionServiceImpl(const PipelineConfig& defaultConfig);

    grpc::Status DetectFrame(
        grpc::ServerContext* context,
        const FrameRequest* request,
        DetectionResponse* response) override;

    grpc::Status StreamDetections(
        grpc::ServerContext* context,
        const StreamRequest* request,
        grpc::ServerWriter<DetectionResponse>* writer) override;

private:
    PipelineConfig defaultConfig_;
};

// ---------------------------------------------------------------------------
// Top-level server wrapper — owns the gRPC server and service instance.
// ---------------------------------------------------------------------------
class GrpcServer {
public:
    GrpcServer(const std::string& listenAddress, const PipelineConfig& config);

    // Blocking — runs the server until shutdown() is called.
    void run();

    // Thread-safe shutdown.
    void shutdown();

private:
    std::string                        listenAddress_;
    PipelineConfig                     config_;
    std::unique_ptr<VisionServiceImpl> service_;
    std::unique_ptr<grpc::Server>      server_;
};

} // namespace clearsight
