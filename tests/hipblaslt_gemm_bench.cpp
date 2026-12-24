#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <limits>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace {

void check_status(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

void check_status(hipblasStatus_t status, const char* operation) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": status " + std::to_string(status));
    }
}

size_t matrix_bytes(size_t rows, size_t cols) {
    constexpr size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(uint16_t);
    if (rows > max_elements / cols) {
        throw std::runtime_error("Matrix size is too large");
    }
    return rows * cols * sizeof(uint16_t);
}

} // namespace

int main(int argc, char* argv[]) try {
    int64_t M = 64;
    int64_t N = 64;
    int64_t K = 64;

    if (argc >= 4) {
        M = std::atoll(argv[1]);
        N = std::atoll(argv[2]);
        K = std::atoll(argv[3]);
    }

    if (M <= 0 || N <= 0 || K <= 0) {
        throw std::runtime_error("Matrix dimensions must be positive");
    }

    std::cout << "========================================================\n"
              << "       hipBLASLt GEMM Benchmark on gcn-sim             \n"
              << "========================================================\n"
              << " Matrix Dimensions: M=" << M << ", N=" << N << ", K=" << K << "\n";

    // 1. Query Device Properties
    hipDeviceProp_t prop;
    check_status(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    std::cout << " Target Device:     " << prop.name << "\n"
              << " GCN Architecture:  " << prop.gcnArchName << "\n"
              << " Compute Units:     " << prop.multiProcessorCount << " CUs\n"
              << " Clock Rate:        " << (prop.clockRate / 1000.0) << " MHz\n\n";

    // 2. Initialize hipBLASLt Handle
    hipblasLtHandle_t handle = nullptr;
    check_status(hipblasLtCreate(&handle), "hipblasLtCreate");
    std::cout << "[+] hipblasLtCreate initialized successfully.\n";

    // 3. Allocate Host & Device Buffers (FP16 elements)
    size_t size_A = matrix_bytes(M, K);
    size_t size_B = matrix_bytes(K, N);
    size_t size_C = matrix_bytes(M, N);
    size_t size_D = size_C;

    std::vector<uint16_t> h_A(size_A / sizeof(uint16_t), 0x3c00); // 1.0 in FP16
    std::vector<uint16_t> h_B(size_B / sizeof(uint16_t), 0x3c00); // 1.0 in FP16
    std::vector<uint16_t> h_C(size_C / sizeof(uint16_t), 0x0000); // 0.0 in FP16
    std::vector<uint16_t> h_D(size_D / sizeof(uint16_t), 0x0000);

    void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_D = nullptr;
    check_status(hipMalloc(&d_A, size_A), "hipMalloc");
    check_status(hipMalloc(&d_B, size_B), "hipMalloc");
    check_status(hipMalloc(&d_C, size_C), "hipMalloc");
    check_status(hipMalloc(&d_D, size_D), "hipMalloc");
    std::cout << "[+] Buffers allocated: d_A=" << d_A << ", d_B=" << d_B << ", d_C=" << d_C << ", d_D=" << d_D << "\n";

    check_status(hipMemcpy(d_A, h_A.data(), size_A, hipMemcpyHostToDevice), "hipMemcpy");
    check_status(hipMemcpy(d_B, h_B.data(), size_B, hipMemcpyHostToDevice), "hipMemcpy");
    check_status(hipMemcpy(d_C, h_C.data(), size_C, hipMemcpyHostToDevice), "hipMemcpy");

    // 4. Create Matrix Layouts
    hipblasLtMatrixLayout_t matA = nullptr, matB = nullptr, matC = nullptr, matD = nullptr;
    check_status(hipblasLtMatrixLayoutCreate(&matA, HIP_R_16F, M, K, M), "hipblasLtMatrixLayoutCreate");
    check_status(hipblasLtMatrixLayoutCreate(&matB, HIP_R_16F, K, N, K), "hipblasLtMatrixLayoutCreate");
    check_status(hipblasLtMatrixLayoutCreate(&matC, HIP_R_16F, M, N, M), "hipblasLtMatrixLayoutCreate");
    check_status(hipblasLtMatrixLayoutCreate(&matD, HIP_R_16F, M, N, M), "hipblasLtMatrixLayoutCreate");

    // 5. Create Matmul Descriptor & Preference
    hipblasLtMatmulDesc_t matmulDesc = nullptr;
    check_status(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F), "hipblasLtMatmulDescCreate");

    hipblasLtMatmulPreference_t pref = nullptr;
    check_status(hipblasLtMatmulPreferenceCreate(&pref), "hipblasLtMatmulPreferenceCreate");
    size_t maxWorkspaceSize = 32 * 1024 * 1024;
    check_status(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                          &maxWorkspaceSize, sizeof(maxWorkspaceSize)), "hipblasLtMatmulPreferenceSetAttribute");

    void* d_workspace = nullptr;
    check_status(hipMalloc(&d_workspace, maxWorkspaceSize), "hipMalloc");
    check_status(hipMemset(d_workspace, 0, maxWorkspaceSize), "hipMemset");

    // 6. Query Heuristic Algorithm
    hipblasLtMatmulHeuristicResult_t heuristicResult;
    int returnedResults = 0;
    const auto status = hipblasLtMatmulAlgoGetHeuristic(handle, matmulDesc, matA, matB, matC, matD,
                                             pref, 1, &heuristicResult, &returnedResults);
    check_status(status, "hipblasLtMatmulAlgoGetHeuristic");
    std::cout << "[+] Heuristic search: returned " << returnedResults << " candidates (status=" << status << ")\n";

    // 7. Setup Events for Timing
    hipEvent_t start = nullptr, stop = nullptr;
    check_status(hipEventCreate(&start), "hipEventCreate");
    check_status(hipEventCreate(&stop), "hipEventCreate");

    float alpha = 1.0f;
    float beta = 0.0f;

    std::cout << "[+] Launching hipblasLtMatmul...\n";
    check_status(hipEventRecord(start, 0), "hipEventRecord");

    check_status(hipblasLtMatmul(
        handle,
        matmulDesc,
        &alpha,
        d_A, matA,
        d_B, matB,
        &beta,
        d_C, matC,
        d_D, matD,
        (returnedResults > 0) ? &heuristicResult.algo : nullptr,
        d_workspace,
        maxWorkspaceSize,
        0
    ), "hipblasLtMatmul");

    check_status(hipEventRecord(stop, 0), "hipEventRecord");
    check_status(hipEventSynchronize(stop), "hipEventSynchronize");

    float elapsed_ms = 0.0f;
    check_status(hipEventElapsedTime(&elapsed_ms, start, stop), "hipEventElapsedTime");

    // 8. Calculate Performance Metrics
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    double tflops = (elapsed_ms > 0.0f) ? (flops / (elapsed_ms * 1e-3 * 1e12)) : 0.0;

    std::cout << "\n================ Benchmark Results ================\n"
              << std::fixed << std::setprecision(4)
              << " Kernel Execution Time: " << elapsed_ms << " ms (" << elapsed_ms * 1000.0f << " us)\n"
              << " Total Floating Ops:    " << flops / 1e9 << " GFLOPs\n"
              << " Measured Performance:  " << tflops << " TFLOPs\n"
              << "====================================================\n";

    // 9. Verify Numerical Results
    check_status(hipMemcpy(h_D.data(), d_D, size_D, hipMemcpyDeviceToHost), "hipMemcpy");

    std::cout << "\n[+] Verifying Numerical Correctness...\n";
    float expected = __half2float(__float2half_rn(static_cast<float>(K)));
    size_t errors = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < h_D.size(); i++) {
        __half_raw raw{};
        static_assert(sizeof(raw) == sizeof(h_D[i]));
        std::memcpy(&raw, &h_D[i], sizeof(raw));
        float val = __half2float(raw);
        float diff = std::abs(val - expected);
        if (diff > max_diff) max_diff = diff;
        if (!std::isfinite(val) || diff > 0.1f) {
            if (errors < 5) {
                std::cerr << "[-] Mismatch at index " << i << ": got " << val
                          << " (hex: 0x" << std::hex << h_D[i] << std::dec << "), expected " << expected << "\n";
            }
            errors++;
        }
    }
    if (errors == 0) {
        std::cout << "[+] Verification PASSED! All " << h_D.size() << " elements match expected "
                  << expected << " (Max diff: " << max_diff << ")\n";
    } else {
        std::cerr << "[-] Verification FAILED! Total errors: " << errors << " / " << h_D.size()
                  << " (Max diff: " << max_diff << ")\n";
    }

    // Cleanup
    check_status(hipFree(d_A), "hipFree");
    check_status(hipFree(d_B), "hipFree");
    check_status(hipFree(d_C), "hipFree");
    check_status(hipFree(d_D), "hipFree");
    check_status(hipFree(d_workspace), "hipFree");
    check_status(hipblasLtMatrixLayoutDestroy(matA), "hipblasLtMatrixLayoutDestroy");
    check_status(hipblasLtMatrixLayoutDestroy(matB), "hipblasLtMatrixLayoutDestroy");
    check_status(hipblasLtMatrixLayoutDestroy(matC), "hipblasLtMatrixLayoutDestroy");
    check_status(hipblasLtMatrixLayoutDestroy(matD), "hipblasLtMatrixLayoutDestroy");
    check_status(hipblasLtMatmulDescDestroy(matmulDesc), "hipblasLtMatmulDescDestroy");
    check_status(hipblasLtMatmulPreferenceDestroy(pref), "hipblasLtMatmulPreferenceDestroy");
    check_status(hipEventDestroy(start), "hipEventDestroy");
    check_status(hipEventDestroy(stop), "hipEventDestroy");
    check_status(hipblasLtDestroy(handle), "hipblasLtDestroy");

    return errors == 0 ? 0 : 1;
} catch (const std::exception& ex) {
    std::cerr << "[-] " << ex.what() << '\n';
    return 1;
}
