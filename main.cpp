// Copyright 2026 Botronics
//
// Minimal TensorRT hello-world.
//
// Builds a single-layer network (ReLU activation), runs inference on a small
// float vector, and validates the output.  Useful to verify that TensorRT and
// the CUDA runtime are correctly installed and accessible.

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <iostream>
#include <memory>
#include <vector>

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------
class Logger : public nvinfer1::ILogger
{
public:
  void log(Severity severity, const char * msg) noexcept override
  {
    if (severity <= Severity::kWARNING) {
      std::cout << "[TRT] " << msg << "\n";
    }
  }
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call) \
  do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                << " — " << cudaGetErrorString(err) << "\n"; \
      return 1; \
    } \
  } while (0)

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main()
{
  std::cout << "TensorRT version : "
            << NV_TENSORRT_MAJOR << "."
            << NV_TENSORRT_MINOR << "."
            << NV_TENSORRT_PATCH << "\n\n";

  Logger logger;

  // ── 1. Builder ────────────────────────────────────────────────────────────
  auto builder = std::unique_ptr<nvinfer1::IBuilder>(
    nvinfer1::createInferBuilder(logger));
  assert(builder && "createInferBuilder failed");
  std::cout << "[1/5] Builder created\n";

  // ── 2. Network definition ─────────────────────────────────────────────────
  // Simple graph:  input(1×4 float)  →  ReLU  →  output(1×4 float)
  auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
    builder->createNetworkV2(0));
  assert(network && "createNetworkV2 failed");

  nvinfer1::ITensor * input =
    network->addInput("input", nvinfer1::DataType::kFLOAT, nvinfer1::Dims2{1, 4});
  assert(input);

  nvinfer1::IActivationLayer * relu =
    network->addActivation(*input, nvinfer1::ActivationType::kRELU);
  assert(relu);
  relu->getOutput(0)->setName("output");
  network->markOutput(*relu->getOutput(0));
  std::cout << "[2/5] Network defined  (input 1×4 → ReLU → output 1×4)\n";

  // ── 3. Build serialized engine ────────────────────────────────────────────
  auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(
    builder->createBuilderConfig());
  // Limit workspace to 16 MB
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 16u << 20u);

  std::cout << "[3/5] Building engine …\n";
  auto serialized = std::unique_ptr<nvinfer1::IHostMemory>(
    builder->buildSerializedNetwork(*network, *config));
  assert(serialized && "buildSerializedNetwork failed");
  std::cout << "      Engine serialized (" << serialized->size() << " bytes)\n";

  // ── 4. Deserialize & create execution context ─────────────────────────────
  auto runtime = std::unique_ptr<nvinfer1::IRuntime>(
    nvinfer1::createInferRuntime(logger));
  auto engine = std::unique_ptr<nvinfer1::ICudaEngine>(
    runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  assert(engine && "deserializeCudaEngine failed");

  auto context = std::unique_ptr<nvinfer1::IExecutionContext>(
    engine->createExecutionContext());
  assert(context && "createExecutionContext failed");
  std::cout << "[4/5] Engine deserialized and execution context created\n";

  // ── 5. Inference ──────────────────────────────────────────────────────────
  constexpr int kN = 4;
  std::vector<float> h_input  = {-1.0f, 2.0f, -3.0f, 4.0f};
  std::vector<float> h_output(kN, 0.0f);

  void * d_input  = nullptr;
  void * d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_input,  kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_output, kN * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_input, h_input.data(),
    kN * sizeof(float), cudaMemcpyHostToDevice));

  context->setTensorAddress("input",  d_input);
  context->setTensorAddress("output", d_output);

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  bool ok = context->enqueueV3(stream);
  assert(ok && "enqueueV3 failed");
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output,
    kN * sizeof(float), cudaMemcpyDeviceToHost));

  // ── 6. Validate ───────────────────────────────────────────────────────────
  const std::vector<float> expected = {0.0f, 2.0f, 0.0f, 4.0f};

  std::cout << "[5/5] Inference done\n";
  std::cout << "      Input    : [";
  for (int i = 0; i < kN; ++i) {std::cout << (i ? ", " : "") << h_input[i];}
  std::cout << "]\n";
  std::cout << "      Output   : [";
  for (int i = 0; i < kN; ++i) {std::cout << (i ? ", " : "") << h_output[i];}
  std::cout << "]\n";
  std::cout << "      Expected : [";
  for (int i = 0; i < kN; ++i) {std::cout << (i ? ", " : "") << expected[i];}
  std::cout << "]\n";

  bool passed = (h_output == expected);
  std::cout << "\nResult: " << (passed ? "PASS" : "FAIL") << "\n";

  // ── Cleanup ───────────────────────────────────────────────────────────────
  CUDA_CHECK(cudaFree(d_input));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaStreamDestroy(stream));

  return passed ? 0 : 1;
}
