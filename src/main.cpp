// ============================================================================
// ClearSight Vision Engine — Main Entry Point
//
// Parses CLI arguments, constructs the PipelineConfig, and starts the
// gRPC server.  The server blocks until terminated (Ctrl+C or SIGTERM).
// ============================================================================

#include "clearsight/grpc_server.h"
#include "clearsight/common.h"

#include <iostream>
#include <string>
#include <csignal>
#include <memory>

// Global server pointer for signal handling.
static std::unique_ptr<clearsight::GrpcServer> g_server;

static void signalHandler(int /*sig*/)
{
    std::cout << "\n[Main] Interrupt received — shutting down.\n";
    if (g_server) {
        g_server->shutdown();
    }
}

// ---------------------------------------------------------------------------
// Minimal CLI argument parser.
// ---------------------------------------------------------------------------
static void printUsage(const char* prog)
{
    std::cout
        << "Usage: " << prog << " [OPTIONS]\n\n"
        << "Options:\n"
        << "  --restoration-model PATH   Path to restoration ONNX model\n"
        << "  --detection-model PATH     Path to YOLOv8 ONNX model (required)\n"
        << "  --class-list PATH          Path to class names file (required)\n"
        << "  --source SRC               Camera index or video file (default: 0)\n"
        << "  --port PORT                gRPC listen port (default: 50051)\n"
        << "  --no-restore               Disable restoration pre-stage\n"
        << "  --conf-threshold FLOAT     Detection confidence threshold (default: 0.45)\n"
        << "  --nms-threshold FLOAT      NMS IoU threshold (default: 0.50)\n"
        << "  --restore-size INT         Restoration model input size (default: 256)\n"
        << "  --detect-size INT          Detection model input size (default: 640)\n"
        << "  --help                     Show this message\n";
}

int main(int argc, char* argv[])
{
    clearsight::PipelineConfig config;
    std::string port = "50051";

    // Parse arguments.
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        else if (arg == "--restoration-model" && i + 1 < argc) {
            config.restorationModelPath = argv[++i];
        }
        else if (arg == "--detection-model" && i + 1 < argc) {
            config.detectionModelPath = argv[++i];
        }
        else if (arg == "--class-list" && i + 1 < argc) {
            config.classListPath = argv[++i];
        }
        else if (arg == "--source" && i + 1 < argc) {
            config.videoSource = argv[++i];
        }
        else if (arg == "--port" && i + 1 < argc) {
            port = argv[++i];
        }
        else if (arg == "--no-restore") {
            config.enableRestoration = false;
        }
        else if (arg == "--conf-threshold" && i + 1 < argc) {
            config.confidenceThreshold = std::stof(argv[++i]);
        }
        else if (arg == "--nms-threshold" && i + 1 < argc) {
            config.nmsThreshold = std::stof(argv[++i]);
        }
        else if (arg == "--restore-size" && i + 1 < argc) {
            config.restorationInputSize = std::stoi(argv[++i]);
        }
        else if (arg == "--detect-size" && i + 1 < argc) {
            config.detectionInputSize = std::stoi(argv[++i]);
        }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    // Validate required arguments.
    if (config.detectionModelPath.empty()) {
        std::cerr << "Error: --detection-model is required.\n";
        printUsage(argv[0]);
        return 1;
    }
    if (config.classListPath.empty()) {
        std::cerr << "Error: --class-list is required.\n";
        printUsage(argv[0]);
        return 1;
    }

    config.grpcAddress = "0.0.0.0:" + port;

    // Register signal handler for graceful shutdown.
    std::signal(SIGINT,  signalHandler);
    std::signal(SIGTERM, signalHandler);

    // Print banner.
    std::cout << R"(
  ╔═══════════════════════════════════════════════════╗
  ║         ClearSight Vision Engine v1.0.0           ║
  ║   Real-Time Edge Inference · Restoration + YOLO   ║
  ╚═══════════════════════════════════════════════════╝
)" << "\n";

    std::cout << "[Config] Detection model : " << config.detectionModelPath << "\n";
    std::cout << "[Config] Restoration model: "
              << (config.restorationModelPath.empty() ? "(disabled)" : config.restorationModelPath) << "\n";
    std::cout << "[Config] Class list       : " << config.classListPath << "\n";
    std::cout << "[Config] Video source     : " << config.videoSource << "\n";
    std::cout << "[Config] gRPC address     : " << config.grpcAddress << "\n";
    std::cout << "[Config] Conf threshold   : " << config.confidenceThreshold << "\n";
    std::cout << "[Config] NMS threshold    : " << config.nmsThreshold << "\n\n";

    // Start gRPC server (blocking).
    try {
        g_server = std::make_unique<clearsight::GrpcServer>(
            config.grpcAddress, config);
        g_server->run();
    } catch (const std::exception& e) {
        std::cerr << "[Fatal] " << e.what() << "\n";
        return 1;
    }

    std::cout << "[Main] Shutdown complete.\n";
    return 0;
}
