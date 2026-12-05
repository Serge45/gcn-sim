#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "gcnsim/hip_hijack.h"
#include "gcnsim/gcnsim.h"

namespace gcnsim::hijack_detail {

// Shared state defined once in src/hijack/hip_hijack.cpp
extern thread_local hipError_t g_last_error;
extern thread_local int g_current_device;
extern std::mutex g_sim_time_mutex;
extern uint64_t g_simulated_gpu_cycles;
extern double g_simulated_gpu_time_ms;

inline hipError_t record_hip_error(hipError_t err) {
    if (err != hipSuccess) {
        g_last_error = err;
    }
    return err;
}

template <typename FuncPtr>
inline FuncPtr get_real_symbol(const char* name) {
    void* symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        static void* handle = dlopen("libamdhip64.so", RTLD_LAZY);
        if (handle) {
            symbol = dlsym(handle, name);
        }
    }
    return reinterpret_cast<FuncPtr>(symbol);
}

// Defined in src/hijack/hip_device_perf.cpp
uint32_t resolve_device_clock_khz(const std::string& arch);
void record_kernel_completion(const KernelInfo* ki, uint64_t kernel_cycles, const KernelStats& stats);

// Defined in src/hijack/hip_launch.cpp
bool attach_debugger_if_needed(const KernelInfo* ki, const LaunchConfig& cfg, hipError_t* out_err = nullptr);
std::vector<uint8_t> pack_kernargs(
    const KernelInfo& ki,
    void** params,
    uint32_t block_count_x,
    uint32_t block_count_y,
    uint32_t block_count_z,
    uint32_t group_size_x,
    uint32_t group_size_y,
    uint32_t group_size_z);

} // namespace gcnsim::hijack_detail
