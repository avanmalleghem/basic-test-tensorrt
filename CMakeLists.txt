cmake_minimum_required(VERSION 3.8)
project(trt_hello LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

find_path(TRT_INCLUDE_DIR NvInfer.h REQUIRED)
find_library(NVINFER_LIB nvinfer REQUIRED)

message(STATUS "TensorRT include : ${TRT_INCLUDE_DIR}")
message(STATUS "nvinfer          : ${NVINFER_LIB}")

add_executable(trt_hello main.cpp)

target_include_directories(trt_hello PRIVATE
  ${TRT_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(trt_hello PRIVATE
  ${NVINFER_LIB}
  CUDA::cudart
)
