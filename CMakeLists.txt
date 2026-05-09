# ============================================================================
# ClearSight Vision Engine — Top-Level CMake Build
#
# Dependencies:
#   - OpenCV 4.x
#   - ONNX Runtime (C++ API)
#   - gRPC + Protobuf
#
# Build:
#   mkdir build && cd build
#   cmake .. -DCMAKE_BUILD_TYPE=Release
#   make -j$(nproc)
# ============================================================================

cmake_minimum_required(VERSION 3.15)
project(ClearSight
    VERSION   1.0.0
    LANGUAGES CXX
)

# ---- C++ Standard ----------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Find Dependencies -----------------------------------------------------

# OpenCV
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs videoio dnn)

# Protobuf
find_package(Protobuf REQUIRED)

# gRPC
find_package(gRPC CONFIG REQUIRED)

# ONNX Runtime — try config mode first, then fall back to manual.
find_package(onnxruntime CONFIG QUIET)
if(NOT onnxruntime_FOUND)
    # Manual fallback: user must set ONNXRUNTIME_ROOT_DIR
    if(NOT DEFINED ONNXRUNTIME_ROOT_DIR)
        set(ONNXRUNTIME_ROOT_DIR "" CACHE PATH "Path to ONNX Runtime installation")
    endif()

    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATHS ${ONNXRUNTIME_ROOT_DIR}/include
    )
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS ${ONNXRUNTIME_ROOT_DIR}/lib
    )

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        message(STATUS "ONNX Runtime found (manual): ${ONNXRUNTIME_LIBRARY}")
        add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
        set_target_properties(onnxruntime::onnxruntime PROPERTIES
            IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
        )
    else()
        message(FATAL_ERROR
            "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT_DIR=<path>")
    endif()
endif()

# ---- Proto Code Generation --------------------------------------------------

# Locate protoc and grpc_cpp_plugin executables.
get_target_property(_PROTOBUF_PROTOC protobuf::protoc IMPORTED_LOCATION)
get_target_property(_GRPC_CPP_PLUGIN gRPC::grpc_cpp_plugin IMPORTED_LOCATION)

set(PROTO_SRC_DIR "${CMAKE_SOURCE_DIR}/proto")
set(PROTO_FILE    "${PROTO_SRC_DIR}/clearsight.proto")
set(PROTO_GEN_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY ${PROTO_GEN_DIR})

set(PROTO_SRCS
    "${PROTO_GEN_DIR}/clearsight.pb.cc"
    "${PROTO_GEN_DIR}/clearsight.grpc.pb.cc"
)
set(PROTO_HDRS
    "${PROTO_GEN_DIR}/clearsight.pb.h"
    "${PROTO_GEN_DIR}/clearsight.grpc.pb.h"
)

add_custom_command(
    OUTPUT ${PROTO_SRCS} ${PROTO_HDRS}
    COMMAND ${_PROTOBUF_PROTOC}
        --proto_path=${PROTO_SRC_DIR}
        --cpp_out=${PROTO_GEN_DIR}
        --grpc_out=${PROTO_GEN_DIR}
        --plugin=protoc-gen-grpc=${_GRPC_CPP_PLUGIN}
        ${PROTO_FILE}
    DEPENDS ${PROTO_FILE}
    COMMENT "Generating gRPC/Protobuf sources from clearsight.proto"
)

# ---- Main Executable --------------------------------------------------------

set(ENGINE_SOURCES
    src/restoration_model.cpp
    src/detection_model.cpp
    src/pipeline.cpp
    src/grpc_server.cpp
    src/main.cpp
    ${PROTO_SRCS}
)

add_executable(clearsight_engine ${ENGINE_SOURCES})

target_include_directories(clearsight_engine PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${PROTO_GEN_DIR}
)

target_link_libraries(clearsight_engine PRIVATE
    ${OpenCV_LIBS}
    onnxruntime::onnxruntime
    gRPC::grpc++
    protobuf::libprotobuf
)

# ---- Test Executable (optional) ---------------------------------------------

if(EXISTS "${CMAKE_SOURCE_DIR}/tests/test_pipeline.cpp")
    add_executable(clearsight_test
        tests/test_pipeline.cpp
        src/restoration_model.cpp
        src/detection_model.cpp
        src/pipeline.cpp
        ${PROTO_SRCS}
    )

    target_include_directories(clearsight_test PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${PROTO_GEN_DIR}
    )

    target_link_libraries(clearsight_test PRIVATE
        ${OpenCV_LIBS}
        onnxruntime::onnxruntime
        gRPC::grpc++
        protobuf::libprotobuf
    )
endif()

# ---- Install ----------------------------------------------------------------

install(TARGETS clearsight_engine DESTINATION bin)
