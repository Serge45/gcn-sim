#include <hip/hip_ext.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
        std::exit(1);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s HSACO fixed|wrong-lane|unsupported\n", argv[0]);
        return 1;
    }
    const std::string_view scenario = argv[2];
    uint32_t tail_skip_lane = 1;
    if (scenario == "wrong-lane") {
        tail_skip_lane = 2;
    } else if (scenario == "unsupported") {
        tail_skip_lane = 255;
        if (!std::getenv("GCNSIM_DEBUG")) {
            std::fprintf(stderr, "The unsupported case requires gcndb\n");
            return 1;
        }
    } else if (scenario != "fixed") {
        std::fprintf(stderr, "Unknown scenario: %s\n", argv[2]);
        return 1;
    }

    constexpr unsigned block_size = 64;
    constexpr unsigned grid_size = block_size + 3;
    constexpr uint32_t sentinel = 0xffffffff;
    // Keep a full second block allocated so incorrectly active lanes hit visible sentinels.
    std::array<uint32_t, 2 * block_size> output;
    output.fill(sentinel);

    hipModule_t module;
    hipFunction_t kernel;
    void* device_output = nullptr;
    check(hipModuleLoad(&module, argv[1]), "hipModuleLoad");
    check(hipModuleGetFunction(&kernel, module, "debugger_tail"), "hipModuleGetFunction");
    check(hipMalloc(&device_output, sizeof(output)), "hipMalloc");
    check(hipMemcpy(device_output, output.data(), sizeof(output), hipMemcpyHostToDevice), "copy input");
    void* args[]{&device_output, &tail_skip_lane};
    check(hipExtModuleLaunchKernel(kernel, grid_size, 1, 1, block_size, 1, 1, 0, nullptr,
                                  args, nullptr, nullptr, nullptr, 0),
          "hipExtModuleLaunchKernel");
    check(hipDeviceSynchronize(), "hipDeviceSynchronize");
    check(hipMemcpy(output.data(), device_output, sizeof(output), hipMemcpyDeviceToHost), "copy output");
    check(hipFree(device_output), "hipFree");
    check(hipModuleUnload(module), "hipModuleUnload");

    std::printf("output:");
    for (uint32_t value : output) std::printf(" %08x", value);
    std::printf("\n");
    for (unsigned i = 0; i < output.size(); ++i) {
        const uint32_t expected = i < grid_size && i % block_size != 1 ? i : sentinel;
        if (output[i] != expected) {
            std::fprintf(stderr, "Mismatch at byte offset %u (WG %u, lane %u): expected %08x, got %08x\n",
                         i * 4, i / block_size, i % block_size, expected, output[i]);
            return 2;
        }
    }
    return 0;
}
