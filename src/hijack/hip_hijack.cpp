#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <unistd.h>
#include <elf.h>
#include "gcnsim/hip_hijack.h"
#include "gcnsim/gcnsim.h"
#include "gcnsim/debugger_core.h"


static thread_local gcnsim::hipError_t g_last_error = gcnsim::hipSuccess;

static inline gcnsim::hipError_t record_hip_error(gcnsim::hipError_t err) {
    if (err != gcnsim::hipSuccess) {
        g_last_error = err;
    }
    return err;
}

// Helper to resolve the original symbol from the next library in the link order (or via dlopen fallback)
template<typename FuncPtr>
static FuncPtr get_real_symbol(const char* name) {
    void* symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        static void* handle = dlopen("libamdhip64.so", RTLD_LAZY);
        if (handle) {
            symbol = dlsym(handle, name);
        }
    }
    return reinterpret_cast<FuncPtr>(symbol);
}

// ---------------------------------------------------------------------------
// Internal Debugger Integration
// ---------------------------------------------------------------------------

static bool attach_debugger_if_needed(const gcnsim::KernelInfo* ki, const gcnsim::LaunchConfig& cfg,
                                      gcnsim::hipError_t* out_err = nullptr) {
    if (std::getenv("GCNSIM_DEBUG")) {
        gcnsim::Debugger db;
        db.kernel = *ki;
        db.cfg = cfg;
        db.mi_mode = (std::getenv("GCNSIM_MI_MODE") != nullptr);
        db.dwarf.load_from_elf(ki->hsaco_data, ki->hsaco_size);
        
        // Try to find a path for symbols
        if (ki->hsaco_data) {
            // Find which module this belongs to and if it has a file path
            // For now, use a simple heuristic or the host exe
            char buf[1024];
            ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf)-1);
            if (len != -1) {
                buf[len] = '\0';
                db.hsaco_path = buf;
            }
        }

        const char* state = std::getenv("GCNSIM_DB_STATE");
        if (state) db.deserialize_state(state);

        if (db.mi_mode) {
            const char* mi_fd_env = std::getenv("GCNSIM_MI_FD");
            if (mi_fd_env) {
                int mi_fd = std::stoi(mi_fd_env);
                db.set_output_fd(mi_fd);
            } else {
                // Isolate MI stream: dup stdout and redirect host stdout to stderr
                int mi_fd = dup(STDOUT_FILENO);
                dup2(STDERR_FILENO, STDOUT_FILENO);
                db.set_output_fd(mi_fd);
            }
            // In wrapper mode, the wrapper already sent the added group record.
            // But if we are running standalone, we need it.
            // frontend usually handles duplicates gracefully.
            db.mi_printf("=thread-group-added,id=\"i1\"\n");
            db.mi_printf("=thread-group-started,id=\"i1\",pid=\"%d\"\n", (int)getpid());
            db.mi_printf("=thread-created,id=\"1\",group-id=\"i1\"\n");
            db.mi_printf("*thread-selected,id=\"1\"\n");
        } else {
            std::cerr << "[gcnsim_hip] Debugger attached to kernel: " << ki->name << std::endl;
        }

        gcnsim::set_global_debugger(&db);
        struct DebuggerResetGuard {
            ~DebuggerResetGuard() { gcnsim::set_global_debugger(nullptr); }
        } dbg_reset_guard;
        db.cfg.debug_hook = gcnsim::global_debug_hook;
        db.single_stepping = true; // start paused
        
        std::string err;
        bool ok = gcnsim::launch_kernel(*ki, db.cfg, err);
        if (!ok) {
            std::cerr << "[gcnsim_hip] debugger launch_kernel failed: " << err << std::endl;
            if (out_err) *out_err = record_hip_error(gcnsim::hipErrorLaunchFailure);
        } else if (out_err) {
            *out_err = gcnsim::hipSuccess;
        }
        return true;
    }
    return false;
}

// --- Dynamic Hijack Interception Symbols ---

extern "C" {

struct CallConfig {
    gcnsim::dim3 gridDim;
    gcnsim::dim3 blockDim;
    size_t sharedMem;
    gcnsim::hipStream_t stream;
};

static thread_local std::vector<CallConfig> g_config_stack;

void __hipPushCallConfiguration(gcnsim::dim3 gridDim, gcnsim::dim3 blockDim, size_t sharedMem, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<void(*)(gcnsim::dim3, gcnsim::dim3, size_t, gcnsim::hipStream_t)>("__hipPushCallConfiguration");
        if (real_func) real_func(gridDim, blockDim, sharedMem, stream);
        return;
    }
    g_config_stack.push_back({gridDim, blockDim, sharedMem, stream});
}

void __hipPopCallConfiguration(gcnsim::dim3* gridDim, gcnsim::dim3* blockDim, size_t* sharedMem, gcnsim::hipStream_t* stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<void(*)(gcnsim::dim3*, gcnsim::dim3*, size_t*, gcnsim::hipStream_t*)>("__hipPopCallConfiguration");
        if (real_func) real_func(gridDim, blockDim, sharedMem, stream);
        return;
    }
    if (!g_config_stack.empty()) {
        auto cfg = g_config_stack.back();
        g_config_stack.pop_back();
        if (gridDim) *gridDim = cfg.gridDim;
        if (blockDim) *blockDim = cfg.blockDim;
        if (sharedMem) *sharedMem = cfg.sharedMem;
        if (stream) *stream = cfg.stream;
    }
}

// Fat Binary Registration Interceptors
void** __hipRegisterFatBinary(const void* data) {
    if (gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        void** handle = gcnsim::HijackManager::Get().AllocateFatBinaryHandle(data);
        gcnsim::HijackManager::Get().RegisterFatBinary(handle, data);
        return handle;
    }

    static auto real_func = get_real_symbol<void**(*)(const void*)>("__hipRegisterFatBinary");
    void** handle = nullptr;
    if (real_func) {
        handle = real_func(data);
    }
    return handle;
}

void __hipRegisterFunction(
    void** fatBinHandle,
    const void* hostFun,
    char* deviceFun,
    const char* deviceName,
    int thread_limit,
    void* tid, void* bid, void* gdim, void* bdim,
    int* wsize
) {
    if (gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        gcnsim::HijackManager::Get().RegisterFunction(fatBinHandle, hostFun, deviceName);
        return;
    }

    static auto real_func = get_real_symbol<void(*)(void**, const void*, char*, const char*, int, void*, void*, void*, void*, int*)>("__hipRegisterFunction");
    if (real_func) {
        real_func(fatBinHandle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, gdim, bdim, wsize);
    }
}

void __hipUnregisterFatBinary(void** doublePtr) {
    if (gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        return;
    }
    static auto real_func = get_real_symbol<void(*)(void**)>("__hipUnregisterFatBinary");
    if (real_func) {
        real_func(doublePtr);
    }
}

void __hipRegisterVar(
    void** fatBinHandle,
    char* hostVar,
    char* deviceVar,
    const char* deviceName,
    int ext,
    size_t size,
    int constant,
    int global
) {
    if (gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        gcnsim::HijackManager::Get().RegisterVar(fatBinHandle, hostVar, deviceVar, deviceName, ext, size, constant, global);
        return;
    }
    static auto real_func = get_real_symbol<void(*)(void**, char*, char*, const char*, int, size_t, int, int)>("__hipRegisterVar");
    if (real_func) {
        real_func(fatBinHandle, hostVar, deviceVar, deviceName, ext, size, constant, global);
    }
}

void __hipRegisterTexture(
    void** fatBinHandle,
    const void* hostVar,
    const void* deviceVar,
    const char* deviceName,
    int type,
    int norm,
    int ext
) {
    (void)fatBinHandle; (void)hostVar; (void)deviceVar; (void)deviceName; (void)type; (void)norm; (void)ext;
}

void __hipRegisterSurface(
    void** fatBinHandle,
    const void* hostVar,
    const void* deviceVar,
    const char* deviceName,
    int type,
    int ext
) {
    (void)fatBinHandle; (void)hostVar; (void)deviceVar; (void)deviceName; (void)type; (void)ext;
}

// Memory Allocation Interceptors
gcnsim::hipError_t hipMalloc(void** devPtr, size_t size) {
    if (gcnsim::is_hijack_verbose()) {
        std::cout << "[gcnsim_hip] hipMalloc called (size=" << size << ")" << std::endl;
    }
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void**, size_t)>("hipMalloc");
        if (real_func) return real_func(devPtr, size);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!devPtr) return record_hip_error(gcnsim::hipErrorInvalidValue);
    if (size == 0) {
        *devPtr = nullptr;
        return gcnsim::hipSuccess;
    }

    void* ptr = nullptr;
    if (posix_memalign(&ptr, 4096, size) != 0 || !ptr) {
        *devPtr = nullptr;
        return gcnsim::hipErrorMemoryAllocation;
    }
    *devPtr = ptr;
    gcnsim::MemoryManager::Get().RegisterRegion(reinterpret_cast<uint64_t>(ptr), size, "hipMalloc");
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipFree(void* devPtr) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*)>("hipFree");
        if (real_func) return real_func(devPtr);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (devPtr) {
        gcnsim::MemoryManager::Get().UnregisterRegion(reinterpret_cast<uint64_t>(devPtr));
        std::free(devPtr);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpy(void* dst, const void* src, size_t size, gcnsim::hipMemcpyKind kind) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, const void*, size_t, gcnsim::hipMemcpyKind)>("hipMemcpy");
        if (real_func) return real_func(dst, src, size, kind);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (size > 0) {
        if (!dst || !src) return gcnsim::hipErrorInvalidValue;
        std::memcpy(dst, src, size);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, gcnsim::hipMemcpyKind kind, gcnsim::hipStream_t stream) {
    (void)stream;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, const void*, size_t, gcnsim::hipMemcpyKind, gcnsim::hipStream_t)>("hipMemcpyAsync");
        if (real_func) return real_func(dst, src, size, kind, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    return hipMemcpy(dst, src, size, kind);
}

gcnsim::hipError_t hipMemcpyHtoD(void* dst, const void* src, size_t sizeBytes) {
    return hipMemcpy(dst, src, sizeBytes, gcnsim::hipMemcpyHostToDevice);
}

gcnsim::hipError_t hipMemcpyDtoH(void* dst, const void* src, size_t sizeBytes) {
    return hipMemcpy(dst, src, sizeBytes, gcnsim::hipMemcpyDeviceToHost);
}

gcnsim::hipError_t hipMemcpyDtoD(void* dst, const void* src, size_t sizeBytes) {
    return hipMemcpy(dst, src, sizeBytes, gcnsim::hipMemcpyDeviceToDevice);
}

gcnsim::hipError_t hipMemcpyHtoDAsync(void* dst, const void* src, size_t sizeBytes, gcnsim::hipStream_t stream) {
    return hipMemcpyAsync(dst, src, sizeBytes, gcnsim::hipMemcpyHostToDevice, stream);
}

gcnsim::hipError_t hipMemcpyDtoHAsync(void* dst, const void* src, size_t sizeBytes, gcnsim::hipStream_t stream) {
    return hipMemcpyAsync(dst, src, sizeBytes, gcnsim::hipMemcpyDeviceToHost, stream);
}

gcnsim::hipError_t hipMemcpyDtoDAsync(void* dst, const void* src, size_t sizeBytes, gcnsim::hipStream_t stream) {
    return hipMemcpyAsync(dst, src, sizeBytes, gcnsim::hipMemcpyDeviceToDevice, stream);
}

static thread_local int g_current_device = 0;
static std::mutex g_sim_time_mutex;
static uint64_t g_simulated_gpu_cycles = 0;
static double   g_simulated_gpu_time_ms = 0.0;

struct ArchClockSpec {
    uint32_t boost_khz;
    uint32_t base_khz;
};

static ArchClockSpec get_arch_clock_spec(const std::string& arch) {
    if (arch.find("gfx1201") != std::string::npos || arch.find("rdna4") != std::string::npos || arch.find("9070") != std::string::npos || arch.find("gfx1200") != std::string::npos) {
        return { 2970000, 2400000 }; // Radeon RX 9070 XT (Navi 48 XT): 2.97 GHz Boost, 2.40 GHz Game/Base
    }
    if (arch.find("gfx950") != std::string::npos || arch.find("mi350") != std::string::npos || arch.find("mi355") != std::string::npos) {
        return { 2100000, 1650000 }; // MI350X: 2.1 GHz Boost, 1.65 GHz Base
    }
    if (arch.find("gfx942") != std::string::npos || arch.find("mi300") != std::string::npos) {
        return { 2100000, 1700000 }; // MI300X: 2.1 GHz Boost, 1.70 GHz Base
    }
    if (arch.find("gfx908") != std::string::npos || arch.find("mi100") != std::string::npos) {
        return { 1502000, 1087000 }; // MI100: 1.502 GHz Boost, 1.087 GHz Base
    }
    if (arch.find("mi210") != std::string::npos) {
        return { 1700000, 1200000 }; // MI210 (PCIe 300W): 1.7 GHz Boost, 1.2 GHz Base
    }
    // Default to gfx90a / MI250X
    return { 1700000, 1300000 }; // MI250X: 1.7 GHz Boost, 1.3 GHz Base
}

static uint32_t resolve_device_clock_khz(const std::string& arch) {
    auto spec = get_arch_clock_spec(arch);

    // 1. User fixed frequency override (GCN_SIM_CLOCK_MHZ / GCN_SIM_SCLK)
    const char* env_mhz = std::getenv("GCN_SIM_CLOCK_MHZ");
    if (!env_mhz) env_mhz = std::getenv("GCN_SIM_SCLK");
    if (env_mhz) {
        double mhz = std::atof(env_mhz);
        if (mhz > 0.0) return static_cast<uint32_t>(mhz * 1000.0);
    }
    const char* env_khz = std::getenv("GCN_SIM_CLOCK_KHZ");
    if (env_khz) {
        uint32_t khz = std::strtoul(env_khz, nullptr, 10);
        if (khz > 0) return khz;
    }

    // 2. User clock scaling factor (GCN_SIM_CLOCK_FACTOR / GCN_SIM_CLOCK_SCALE)
    const char* env_factor = std::getenv("GCN_SIM_CLOCK_FACTOR");
    if (!env_factor) env_factor = std::getenv("GCN_SIM_CLOCK_SCALE");
    if (env_factor) {
        double factor = std::atof(env_factor);
        if (factor > 0.0) {
            factor = std::max(0.1, std::min(2.0, factor));
            return static_cast<uint32_t>(spec.boost_khz * factor);
        }
    }

    // Default to peak boost clock
    return spec.boost_khz;
}

static uint32_t resolve_effective_kernel_clock_khz(const std::string& arch, const gcnsim::KernelStats& stats) {
    // 1. Fixed clock override
    const char* env_mhz = std::getenv("GCN_SIM_CLOCK_MHZ");
    if (!env_mhz) env_mhz = std::getenv("GCN_SIM_SCLK");
    if (env_mhz) {
        double mhz = std::atof(env_mhz);
        if (mhz > 0.0) return static_cast<uint32_t>(mhz * 1000.0);
    }
    const char* env_khz = std::getenv("GCN_SIM_CLOCK_KHZ");
    if (env_khz) {
        uint32_t khz = std::strtoul(env_khz, nullptr, 10);
        if (khz > 0) return khz;
    }

    // 2. Clock factor override
    const char* env_factor = std::getenv("GCN_SIM_CLOCK_FACTOR");
    if (!env_factor) env_factor = std::getenv("GCN_SIM_CLOCK_SCALE");
    if (env_factor) {
        double factor = std::atof(env_factor);
        if (factor > 0.0) {
            factor = std::max(0.1, std::min(2.0, factor));
            auto spec = get_arch_clock_spec(arch);
            return static_cast<uint32_t>(spec.boost_khz * factor);
        }
    }

    // 3. Dynamic DVFS / Power Throttling Model
    const char* env_dvfs = std::getenv("GCN_SIM_DVFS");
    if (!env_dvfs) env_dvfs = std::getenv("GCN_SIM_POWER_MODEL");
    bool dvfs_enabled = env_dvfs && (std::string(env_dvfs) == "1" || std::string(env_dvfs) == "true" || std::string(env_dvfs) == "on");

    auto spec = get_arch_clock_spec(arch);
    if (dvfs_enabled) {
        // As compute_intensity goes from 0.0 to 1.0, clock scales from boost down to base
        double throttle_drop = static_cast<double>(spec.boost_khz - spec.base_khz) * stats.compute_intensity;
        uint32_t effective_khz = spec.boost_khz - static_cast<uint32_t>(throttle_drop);
        effective_khz = std::max(spec.base_khz, std::min(spec.boost_khz, effective_khz));
        return effective_khz;
    }

    return spec.boost_khz;
}

static void record_kernel_completion(const gcnsim::KernelInfo* ki, uint64_t kernel_cycles, const gcnsim::KernelStats& stats) {
    const char* env_arch = std::getenv("GCN_SIM_ARCH");
    std::string arch_str = env_arch ? env_arch : "gfx90a";
    uint32_t eff_clk_khz = resolve_effective_kernel_clock_khz(arch_str, stats);
    double kernel_ms = (eff_clk_khz > 0)
        ? (static_cast<double>(kernel_cycles) / static_cast<double>(eff_clk_khz))
        : 0.0;
    {
        std::lock_guard<std::mutex> lock(g_sim_time_mutex);
        g_simulated_gpu_cycles += kernel_cycles;
        g_simulated_gpu_time_ms += kernel_ms;
    }

    const char* env_dvfs = std::getenv("GCN_SIM_DVFS");
    if (!env_dvfs) env_dvfs = std::getenv("GCN_SIM_POWER_MODEL");
    if (env_dvfs && (std::string(env_dvfs) == "1" || std::string(env_dvfs) == "true" || std::string(env_dvfs) == "on")) {
        auto spec = get_arch_clock_spec(arch_str);
        fprintf(stderr, "[gcnsim DVFS] Kernel '%s': compute intensity = %.1f%% (MFMA: %.1f%%, VALU: %.1f%%) -> throttled clock = %.1f MHz (Boost: %.1f MHz, Base: %.1f MHz)\n",
                ki ? ki->name.c_str() : "unknown", stats.compute_intensity * 100.0,
                stats.mfma_utilization * 100.0, stats.valu_utilization * 100.0,
                eff_clk_khz / 1000.0, spec.boost_khz / 1000.0, spec.base_khz / 1000.0);
    }

    const char* env_perf = std::getenv("GCN_SIM_PERF_REPORT");
    if (env_perf && (std::string(env_perf) == "1" || std::string(env_perf) == "true" || std::string(env_perf) == "on")) {
        auto hit_pct = [](uint64_t h, uint64_t m) -> double {
            return (h + m > 0) ? (100.0 * static_cast<double>(h) / static_cast<double>(h + m)) : 0.0;
        };
        double hbm_gbps = (kernel_ms > 0.0)
            ? (static_cast<double>(stats.hbm_bytes) / (kernel_ms * 1e6))
            : 0.0;
        const char* bound = (stats.mfma_utilization >= 0.45)
            ? "COMPUTE-BOUND"
            : (hbm_gbps >= 1500.0 ? "HBM-BW-BOUND" : "LATENCY/OCCUPANCY-BOUND");
        fprintf(stderr,
                "[gcnsim PERF] Kernel '%s' (%s): cycles=%llu, time=%.2f us @ %.1f MHz, "
                "MFMA=%.1f%%, VALU=%.1f%%, occ=%.1f%% (maxWGs/CU=%u), "
                "L1=%.1f%% L2=%.1f%% L3=%.1f%%, HBM=%.1f GB/s [%s]\n",
                ki ? ki->name.c_str() : "unknown", arch_str.c_str(),
                static_cast<unsigned long long>(kernel_cycles),
                kernel_ms * 1000.0, eff_clk_khz / 1000.0,
                stats.mfma_utilization * 100.0, stats.valu_utilization * 100.0,
                stats.achieved_occupancy * 100.0, stats.max_wgs_per_cu,
                hit_pct(stats.l1_hits, stats.l1_misses),
                hit_pct(stats.l2_hits, stats.l2_misses),
                hit_pct(stats.l3_hits, stats.l3_misses),
                hbm_gbps, bound);
    }
}

struct EventInternal {
    bool recorded = false;
    uint32_t flags = 0;
    std::chrono::steady_clock::time_point time_point;
    uint64_t simulated_cycles = 0;
    double simulated_ms = 0.0;
};

// Stream Interceptors
gcnsim::hipError_t hipStreamCreate(gcnsim::hipStream_t* stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipStream_t*)>("hipStreamCreate");
        if (real_func) return real_func(stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!stream) return gcnsim::hipErrorInvalidValue;
    *stream = reinterpret_cast<gcnsim::hipStream_t>(1);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamCreateWithFlags(gcnsim::hipStream_t* stream, unsigned int flags) {
    (void)flags;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipStream_t*, unsigned int)>("hipStreamCreateWithFlags");
        if (real_func) return real_func(stream, flags);
        return gcnsim::hipErrorLaunchFailure;
    }
    return hipStreamCreate(stream);
}

gcnsim::hipError_t hipStreamDestroy(gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipStream_t)>("hipStreamDestroy");
        if (real_func) return real_func(stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamSynchronize(gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipStream_t)>("hipStreamSynchronize");
        if (real_func) return real_func(stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamQuery(gcnsim::hipStream_t stream) {
    (void)stream;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamWaitEvent(gcnsim::hipStream_t stream, gcnsim::hipEvent_t event, unsigned int flags) {
    (void)stream; (void)event; (void)flags;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceSynchronize() {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)()>("hipDeviceSynchronize");
        if (real_func) return real_func();
        return gcnsim::hipErrorLaunchFailure;
    }
    return gcnsim::hipSuccess;
}

// Event Interceptors
gcnsim::hipError_t hipEventCreate(gcnsim::hipEvent_t* event) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipEvent_t*)>("hipEventCreate");
        if (real_func) return real_func(event);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!event) return gcnsim::hipErrorInvalidValue;
    auto* ev = new EventInternal();
    *event = reinterpret_cast<gcnsim::hipEvent_t>(ev);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventCreateWithFlags(gcnsim::hipEvent_t* event, unsigned int flags) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipEvent_t*, unsigned int)>("hipEventCreateWithFlags");
        if (real_func) return real_func(event, flags);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!event) return gcnsim::hipErrorInvalidValue;
    auto* ev = new EventInternal();
    ev->flags = flags;
    *event = reinterpret_cast<gcnsim::hipEvent_t>(ev);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventRecord(gcnsim::hipEvent_t event, gcnsim::hipStream_t stream) {
    (void)stream;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipEvent_t, gcnsim::hipStream_t)>("hipEventRecord");
        if (real_func) return real_func(event, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!event) return gcnsim::hipErrorInvalidValue;
    auto* ev = reinterpret_cast<EventInternal*>(event);
    ev->recorded = true;
    ev->time_point = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(g_sim_time_mutex);
        ev->simulated_cycles = g_simulated_gpu_cycles;
        ev->simulated_ms = g_simulated_gpu_time_ms;
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventSynchronize(gcnsim::hipEvent_t event) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipEvent_t)>("hipEventSynchronize");
        if (real_func) return real_func(event);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!event) return gcnsim::hipErrorInvalidValue;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventElapsedTime(float* ms, gcnsim::hipEvent_t start, gcnsim::hipEvent_t stop) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(float*, gcnsim::hipEvent_t, gcnsim::hipEvent_t)>("hipEventElapsedTime");
        if (real_func) return real_func(ms, start, stop);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!ms || !start || !stop) return gcnsim::hipErrorInvalidValue;
    auto* ev_start = reinterpret_cast<EventInternal*>(start);
    auto* ev_stop = reinterpret_cast<EventInternal*>(stop);
    if (!ev_start->recorded || !ev_stop->recorded) return gcnsim::hipErrorInvalidValue;
    if (ev_stop->simulated_ms > ev_start->simulated_ms) {
        *ms = static_cast<float>(ev_stop->simulated_ms - ev_start->simulated_ms);
        return gcnsim::hipSuccess;
    }
    if (ev_stop->simulated_cycles > ev_start->simulated_cycles) {
        gcnsim::hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, g_current_device);
        uint32_t clk_khz = prop.clockRate > 0 ? prop.clockRate : 2100000;
        uint64_t diff_cycles = ev_stop->simulated_cycles - ev_start->simulated_cycles;
        *ms = static_cast<float>(diff_cycles) / static_cast<float>(clk_khz);
        return gcnsim::hipSuccess;
    }
    auto dur = std::chrono::duration_cast<std::chrono::microseconds>(ev_stop->time_point - ev_start->time_point);
    *ms = static_cast<float>(dur.count()) / 1000.0f;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventDestroy(gcnsim::hipEvent_t event) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipEvent_t)>("hipEventDestroy");
        if (real_func) return real_func(event);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (event) {
        delete reinterpret_cast<EventInternal*>(event);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipEventQuery(gcnsim::hipEvent_t event) {
    (void)event;
    return gcnsim::hipSuccess;
}

// Device Properties & Multi-GPU Interceptors
gcnsim::hipError_t hipGetDeviceCount(int* count) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*)>("hipGetDeviceCount");
        if (real_func) return real_func(count);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!count) return gcnsim::hipErrorInvalidValue;
    const char* env_count = std::getenv("GCNSIM_DEVICE_COUNT");
    *count = env_count ? std::max(1, std::atoi(env_count)) : 2;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipSetDevice(int device) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int)>("hipSetDevice");
        if (real_func) return real_func(device);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (device < 0) return gcnsim::hipErrorInvalidValue;
    int max_dev = 2;
    const char* env_count = std::getenv("GCNSIM_DEVICE_COUNT");
    if (env_count) max_dev = std::max(1, std::atoi(env_count));
    if (device >= max_dev) return gcnsim::hipErrorInvalidValue;
    g_current_device = device;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGetDevice(int* device) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*)>("hipGetDevice");
        if (real_func) return real_func(device);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!device) return gcnsim::hipErrorInvalidValue;
    *device = g_current_device;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGetDeviceProperties(gcnsim::hipDeviceProp_t* prop, int deviceId) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipDeviceProp_t*, int)>("hipGetDeviceProperties");
        if (real_func) return real_func(prop, deviceId);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!prop) return gcnsim::hipErrorInvalidValue;
    int max_dev = 2;
    const char* env_count = std::getenv("GCNSIM_DEVICE_COUNT");
    if (env_count) max_dev = std::max(1, std::atoi(env_count));
    if (deviceId < 0 || deviceId >= max_dev) return gcnsim::hipErrorInvalidValue;

    std::memset(prop, 0, sizeof(*prop));
    const char* env_arch = std::getenv("GCN_SIM_ARCH");
    std::string canon_arch = env_arch ? gcnsim::canonical_isa_arch(env_arch) : "";
    bool is_gfx1201 = (canon_arch == "gfx1201" || canon_arch == "gfx1200");
    bool is_gfx950  = (canon_arch == "gfx950");
    bool is_gfx942  = (canon_arch == "gfx942");
    bool is_gfx908  = (canon_arch == "gfx908");
    bool is_mi210   = (env_arch && std::string(env_arch).find("mi210") != std::string::npos);

    if (is_gfx1201) {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Radeon RX 9070 XT (RDNA4)");
        std::strncpy(prop->gcnArchName, "gfx1201", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 16ULL * 1024 * 1024 * 1024; // 16 GB GDDR6
        prop->clockRate = resolve_device_clock_khz("gfx1201");
        prop->memoryClockRate = 2500000; // 20 Gbps GDDR6 (2.5 GHz WCK)
        prop->multiProcessorCount = 32;  // 32 WGPs (64 CUs)
        prop->l2CacheSize = 8 * 1024 * 1024; // 8 MB L2 (+ 64 MB Infinity Cache)
        prop->memoryBusWidth = 256;      // 256-bit GDDR6
        prop->major = 12;
        prop->minor = 0;
        prop->sharedMemPerBlock = 65536; // 64 KB per workgroup
        prop->maxSharedMemoryPerMultiProcessor = 131072; // 128 KB per WGP
    } else if (is_gfx950) {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI350X");
        std::strncpy(prop->gcnArchName, "gfx950:sramecc+:xnack-", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 288ULL * 1024 * 1024 * 1024; // 288 GB HBM3e
        prop->clockRate = resolve_device_clock_khz("gfx950");
        prop->memoryClockRate = 3200000; // 3.2 GHz in kHz
        prop->multiProcessorCount = 256; // 256 CUs (32 active CUs x 8 XCDs)
        prop->l2CacheSize = 32 * 1024 * 1024; // 32 MB L2
        prop->memoryBusWidth = 8192;
        prop->major = 9;
        prop->minor = 5;
        prop->sharedMemPerBlock = 163840; // 160 KB LDS
        prop->maxSharedMemoryPerMultiProcessor = 163840;
    } else if (is_gfx942) {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI300X");
        std::strncpy(prop->gcnArchName, "gfx942:sramecc+:xnack-", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 192ULL * 1024 * 1024 * 1024; // 192 GB HBM3
        prop->clockRate = resolve_device_clock_khz("gfx942");
        prop->memoryClockRate = 2600000; // 2.6 GHz in kHz
        prop->multiProcessorCount = 304; // 304 CUs
        prop->l2CacheSize = 32 * 1024 * 1024; // 32 MB L2
        prop->memoryBusWidth = 8192;
        prop->major = 9;
        prop->minor = 4;
        prop->sharedMemPerBlock = 65536; // 64 KB
        prop->maxSharedMemoryPerMultiProcessor = 65536;
    } else if (is_gfx908) {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI100");
        std::strncpy(prop->gcnArchName, "gfx908:sramecc+:xnack-", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 32ULL * 1024 * 1024 * 1024; // 32 GB HBM2
        prop->clockRate = resolve_device_clock_khz("gfx908");
        prop->memoryClockRate = 1200000; // 1.2 GHz in kHz
        prop->multiProcessorCount = 120; // 120 CUs
        prop->l2CacheSize = 8 * 1024 * 1024; // 8 MB L2
        prop->memoryBusWidth = 4096;     // 4096-bit HBM2
        prop->major = 9;
        prop->minor = 0;
        prop->sharedMemPerBlock = 65536; // 64 KB
        prop->maxSharedMemoryPerMultiProcessor = 65536;
    } else if (is_mi210) {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI210");
        std::strncpy(prop->gcnArchName, "gfx90a:sramecc+:xnack-", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 64ULL * 1024 * 1024 * 1024; // 64 GB HBM2e
        prop->clockRate = resolve_device_clock_khz("mi210");
        prop->memoryClockRate = 1600000; // 1.6 GHz in kHz
        prop->multiProcessorCount = 104; // 104 CUs on MI210
        prop->l2CacheSize = 8 * 1024 * 1024; // 8 MB L2
        prop->memoryBusWidth = 4096;
        prop->major = 9;
        prop->minor = 0;
        prop->sharedMemPerBlock = 65536; // 64 KB
        prop->maxSharedMemoryPerMultiProcessor = 65536;
    } else {
        std::snprintf(prop->name, sizeof(prop->name), "AMD Instinct MI250X (GCD %d)", deviceId);
        std::strncpy(prop->gcnArchName, "gfx90a:sramecc+:xnack-", sizeof(prop->gcnArchName) - 1);
        prop->totalGlobalMem = 64ULL * 1024 * 1024 * 1024; // 64 GB HBM2e per GCD
        prop->clockRate = resolve_device_clock_khz("gfx90a");
        prop->memoryClockRate = 1600000; // 1.6 GHz in kHz
        prop->multiProcessorCount = 110; // 110 CUs per GCD
        prop->l2CacheSize = 8 * 1024 * 1024; // 8 MB L2 per GCD
        prop->memoryBusWidth = 8192;
        prop->major = 9;
        prop->minor = 0;
        prop->sharedMemPerBlock = 65536; // 64 KB
        prop->maxSharedMemoryPerMultiProcessor = 65536;
    }
    prop->regsPerBlock = 65536;
    prop->warpSize = is_gfx1201 ? 32 : 64;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 1024;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->totalConstMem = 2147483647;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->computeMode = 0;
    prop->concurrentKernels = 1;
    prop->pciDomainID = 0;
    prop->pciBusID = 3;
    prop->pciDeviceID = deviceId;
    prop->isMultiGpuBoard = 1;
    prop->canMapHostMemory = 1;
    prop->integrated = 0;
    prop->cooperativeLaunch = 1;
    prop->cooperativeMultiDeviceLaunch = 1;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGetDevicePropertiesR0600(gcnsim::hipDeviceProp_t* prop, int deviceId) {
    return hipGetDeviceProperties(prop, deviceId);
}

gcnsim::hipError_t hipGetDevicePropertiesR0000(gcnsim::hipDeviceProp_t* prop, int deviceId) {
    return hipGetDeviceProperties(prop, deviceId);
}

const char* hipGetErrorString(gcnsim::hipError_t hip_error) {
    switch (hip_error) {
        case gcnsim::hipSuccess: return "hipSuccess";
        case gcnsim::hipErrorInvalidValue: return "hipErrorInvalidValue";
        case gcnsim::hipErrorOutOfMemory: return "hipErrorOutOfMemory";
        case gcnsim::hipErrorInvalidDeviceFunction: return "hipErrorInvalidDeviceFunction";
        case gcnsim::hipErrorLaunchFailure: return "hipErrorLaunchFailure";
        case gcnsim::hipErrorNotFound: return "hipErrorNotFound";
        case gcnsim::hipErrorInvalidImage: return "hipErrorInvalidImage";
        case gcnsim::hipErrorInvalidSymbol: return "hipErrorInvalidSymbol";
        default: return "hipErrorUnknown";
    }
}

gcnsim::hipError_t hipDeviceGetAttribute(int* pi, gcnsim::hipDeviceAttribute_t attr, int deviceId) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*, gcnsim::hipDeviceAttribute_t, int)>("hipDeviceGetAttribute");
        if (real_func) return real_func(pi, attr, deviceId);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!pi) return gcnsim::hipErrorInvalidValue;
    gcnsim::hipDeviceProp_t prop;
    gcnsim::hipError_t err = hipGetDeviceProperties(&prop, deviceId);
    if (err != gcnsim::hipSuccess) return err;

    switch (attr) {
        case gcnsim::hipDeviceAttributeMaxThreadsPerBlock: *pi = prop.maxThreadsPerBlock; break;
        case gcnsim::hipDeviceAttributeMaxBlockDimX: *pi = prop.maxThreadsDim[0]; break;
        case gcnsim::hipDeviceAttributeMaxBlockDimY: *pi = prop.maxThreadsDim[1]; break;
        case gcnsim::hipDeviceAttributeMaxBlockDimZ: *pi = prop.maxThreadsDim[2]; break;
        case gcnsim::hipDeviceAttributeMaxGridDimX: *pi = prop.maxGridSize[0]; break;
        case gcnsim::hipDeviceAttributeMaxGridDimY: *pi = prop.maxGridSize[1]; break;
        case gcnsim::hipDeviceAttributeMaxGridDimZ: *pi = prop.maxGridSize[2]; break;
        case gcnsim::hipDeviceAttributeMaxSharedMemoryPerBlock: *pi = static_cast<int>(prop.sharedMemPerBlock); break;
        case gcnsim::hipDeviceAttributeTotalConstantMemory: *pi = static_cast<int>(prop.totalConstMem); break;
        case gcnsim::hipDeviceAttributeWarpSize: *pi = prop.warpSize; break;
        case gcnsim::hipDeviceAttributeMaxRegistersPerBlock: *pi = prop.regsPerBlock; break;
        case gcnsim::hipDeviceAttributeClockRate: *pi = prop.clockRate; break;
        case gcnsim::hipDeviceAttributeMemoryClockRate: *pi = prop.memoryClockRate; break;
        case gcnsim::hipDeviceAttributeMemoryBusWidth: *pi = prop.memoryBusWidth; break;
        case gcnsim::hipDeviceAttributeMultiprocessorCount: *pi = prop.multiProcessorCount; break;
        case gcnsim::hipDeviceAttributeComputeMode: *pi = prop.computeMode; break;
        case gcnsim::hipDeviceAttributeL2CacheSize: *pi = prop.l2CacheSize; break;
        case gcnsim::hipDeviceAttributeMaxThreadsPerMultiProcessor: *pi = prop.maxThreadsPerMultiProcessor; break;
        case gcnsim::hipDeviceAttributeComputeCapabilityMajor: *pi = prop.major; break;
        case gcnsim::hipDeviceAttributeComputeCapabilityMinor: *pi = prop.minor; break;
        case gcnsim::hipDeviceAttributeConcurrentKernels: *pi = prop.concurrentKernels; break;
        case gcnsim::hipDeviceAttributePciBusId: *pi = prop.pciBusID; break;
        case gcnsim::hipDeviceAttributePciDeviceId: *pi = prop.pciDeviceID; break;
        case gcnsim::hipDeviceAttributeMaxSharedMemoryPerMultiprocessor: *pi = static_cast<int>(prop.maxSharedMemoryPerMultiProcessor); break;
        case gcnsim::hipDeviceAttributeIsMultiGpuBoard: *pi = prop.isMultiGpuBoard; break;
        case gcnsim::hipDeviceAttributeIntegrated: *pi = prop.integrated; break;
        case gcnsim::hipDeviceAttributeCooperativeLaunch: *pi = prop.cooperativeLaunch; break;
        case gcnsim::hipDeviceAttributeCooperativeMultiDeviceLaunch: *pi = prop.cooperativeMultiDeviceLaunch; break;
        default: *pi = 0; break;
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, int deviceId, int peerDeviceId) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*, int, int)>("hipDeviceCanAccessPeer");
        if (real_func) return real_func(canAccessPeer, deviceId, peerDeviceId);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!canAccessPeer) return gcnsim::hipErrorInvalidValue;
    *canAccessPeer = (deviceId != peerDeviceId) ? 1 : 0;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceEnablePeerAccess(int peerDeviceId, unsigned int flags) {
    (void)peerDeviceId; (void)flags;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceDisablePeerAccess(int peerDeviceId) {
    (void)peerDeviceId;
    return gcnsim::hipSuccess;
}

// Memory Operations (Memset, HostAlloc, PeerMemcpy, 2D)
gcnsim::hipError_t hipMemset(void* devPtr, int value, size_t count) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, size_t)>("hipMemset");
        if (real_func) return real_func(devPtr, value, count);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (count > 0) {
        if (!devPtr) return record_hip_error(gcnsim::hipErrorInvalidValue);
        std::memset(devPtr, value, count);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemsetAsync(void* devPtr, int value, size_t count, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, size_t, gcnsim::hipStream_t)>("hipMemsetAsync");
        if (real_func) return real_func(devPtr, value, count, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)stream;
    return hipMemset(devPtr, value, count);
}

gcnsim::hipError_t hipMemsetD8(void* devPtr, unsigned char value, size_t count) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, unsigned char, size_t)>("hipMemsetD8");
        if (real_func) return real_func(devPtr, value, count);
        return gcnsim::hipErrorLaunchFailure;
    }
    return hipMemset(devPtr, value, count);
}

gcnsim::hipError_t hipMemsetD16(void* devPtr, unsigned short value, size_t count) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, unsigned short, size_t)>("hipMemsetD16");
        if (real_func) return real_func(devPtr, value, count);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!devPtr) return record_hip_error(gcnsim::hipErrorInvalidValue);
    unsigned short* p = reinterpret_cast<unsigned short*>(devPtr);
    for (size_t i = 0; i < count; i++) p[i] = value;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemsetD32(void* devPtr, int value, size_t count) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, size_t)>("hipMemsetD32");
        if (real_func) return real_func(devPtr, value, count);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!devPtr) return record_hip_error(gcnsim::hipErrorInvalidValue);
    int* p = reinterpret_cast<int*>(devPtr);
    for (size_t i = 0; i < count; i++) p[i] = value;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemsetD8Async(void* devPtr, unsigned char value, size_t count, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, unsigned char, size_t, gcnsim::hipStream_t)>("hipMemsetD8Async");
        if (real_func) return real_func(devPtr, value, count, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)stream;
    return hipMemsetD8(devPtr, value, count);
}

gcnsim::hipError_t hipMemsetD16Async(void* devPtr, unsigned short value, size_t count, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, unsigned short, size_t, gcnsim::hipStream_t)>("hipMemsetD16Async");
        if (real_func) return real_func(devPtr, value, count, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)stream;
    return hipMemsetD16(devPtr, value, count);
}

gcnsim::hipError_t hipMemsetD32Async(void* devPtr, int value, size_t count, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, size_t, gcnsim::hipStream_t)>("hipMemsetD32Async");
        if (real_func) return real_func(devPtr, value, count, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)stream;
    return hipMemsetD32(devPtr, value, count);
}

gcnsim::hipError_t hipHostAlloc(void** ptr, size_t size, unsigned int flags) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void**, size_t, unsigned int)>("hipHostAlloc");
        if (real_func) return real_func(ptr, size, flags);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)flags;
    return hipMalloc(ptr, size);
}

gcnsim::hipError_t hipHostFree(void* ptr) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*)>("hipHostFree");
        if (real_func) return real_func(ptr);
        return gcnsim::hipErrorLaunchFailure;
    }
    return hipFree(ptr);
}

gcnsim::hipError_t hipHostGetDevicePointer(void** devPtr, void* hstPtr, unsigned int flags) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void**, void*, unsigned int)>("hipHostGetDevicePointer");
        if (real_func) return real_func(devPtr, hstPtr, flags);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)flags;
    if (!devPtr || !hstPtr) return gcnsim::hipErrorInvalidValue;
    *devPtr = hstPtr;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipPointerGetAttributes(gcnsim::hipPointerAttribute_t* attributes, const void* ptr) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipPointerAttribute_t*, const void*)>("hipPointerGetAttributes");
        if (real_func) return real_func(attributes, ptr);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!attributes || !ptr) return gcnsim::hipErrorInvalidValue;
    attributes->memoryType = gcnsim::hipMemoryTypeDevice;
    attributes->device = g_current_device;
    attributes->devicePointer = const_cast<void*>(ptr);
    attributes->hostPointer = const_cast<void*>(ptr);
    attributes->isManaged = 0;
    attributes->allocationID = 1;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpyPeer(void* dst, int dstDeviceId, const void* src, int srcDeviceId, size_t size) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, const void*, int, size_t)>("hipMemcpyPeer");
        if (real_func) return real_func(dst, dstDeviceId, src, srcDeviceId, size);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)dstDeviceId; (void)srcDeviceId;
    return hipMemcpy(dst, src, size, gcnsim::hipMemcpyDeviceToDevice);
}

gcnsim::hipError_t hipMemcpyPeerAsync(void* dst, int dstDeviceId, const void* src, int srcDeviceId, size_t size, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, int, const void*, int, size_t, gcnsim::hipStream_t)>("hipMemcpyPeerAsync");
        if (real_func) return real_func(dst, dstDeviceId, src, srcDeviceId, size, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)dstDeviceId; (void)srcDeviceId; (void)stream;
    return hipMemcpy(dst, src, size, gcnsim::hipMemcpyDeviceToDevice);
}

gcnsim::hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, gcnsim::hipMemcpyKind kind) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, size_t, const void*, size_t, size_t, size_t, gcnsim::hipMemcpyKind)>("hipMemcpy2D");
        if (real_func) return real_func(dst, dpitch, src, spitch, width, height, kind);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)kind;
    if (!dst || !src) return gcnsim::hipErrorInvalidValue;
    for (size_t y = 0; y < height; y++) {
        std::memcpy(static_cast<char*>(dst) + y * dpitch, static_cast<const char*>(src) + y * spitch, width);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, gcnsim::hipMemcpyKind kind, gcnsim::hipStream_t stream) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, size_t, const void*, size_t, size_t, size_t, gcnsim::hipMemcpyKind, gcnsim::hipStream_t)>("hipMemcpy2DAsync");
        if (real_func) return real_func(dst, dpitch, src, spitch, width, height, kind, stream);
        return gcnsim::hipErrorLaunchFailure;
    }
    (void)stream;
    return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

gcnsim::hipError_t hipGetSymbolAddress(void** devPtr, const void* symbol) {
    if (!devPtr || !symbol) return gcnsim::hipErrorInvalidValue;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void**, const void*)>("hipGetSymbolAddress");
        if (real_func) return real_func(devPtr, symbol);
        return gcnsim::hipErrorLaunchFailure;
    }
    const auto* var = gcnsim::HijackManager::Get().FindRegisteredVar(symbol);
    if (var && var->dev_ptr) {
        *devPtr = var->dev_ptr;
    } else {
        *devPtr = const_cast<void*>(symbol);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGetSymbolSize(size_t* size, const void* symbol) {
    if (!size || !symbol) return gcnsim::hipErrorInvalidValue;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(size_t*, const void*)>("hipGetSymbolSize");
        if (real_func) return real_func(size, symbol);
        return gcnsim::hipErrorLaunchFailure;
    }
    const auto* var = gcnsim::HijackManager::Get().FindRegisteredVar(symbol);
    if (var) {
        *size = var->size;
        return gcnsim::hipSuccess;
    }
    return gcnsim::hipErrorInvalidSymbol;
}

gcnsim::hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset, gcnsim::hipMemcpyKind kind) {
    (void)kind;
    if (!symbol || !src) return gcnsim::hipErrorInvalidValue;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(const void*, const void*, size_t, size_t, gcnsim::hipMemcpyKind)>("hipMemcpyToSymbol");
        if (real_func) return real_func(symbol, src, count, offset, kind);
        return gcnsim::hipErrorLaunchFailure;
    }
    const auto* var = gcnsim::HijackManager::Get().FindRegisteredVar(symbol);
    if (!var || !var->dev_ptr) return gcnsim::hipErrorInvalidSymbol;
    if (offset > var->size || count > var->size - offset) return gcnsim::hipErrorInvalidValue;
    void* dst_target = static_cast<char*>(var->dev_ptr) + offset;
    std::memcpy(dst_target, src, count);
    if (var->host_var) {
        std::memcpy(static_cast<char*>(const_cast<void*>(var->host_var)) + offset, src, count);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset, gcnsim::hipMemcpyKind kind, gcnsim::hipStream_t stream) {
    (void)stream;
    return hipMemcpyToSymbol(symbol, src, count, offset, kind);
}

gcnsim::hipError_t hipMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset, gcnsim::hipMemcpyKind kind) {
    (void)kind;
    if (!dst || !symbol) return gcnsim::hipErrorInvalidValue;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, const void*, size_t, size_t, gcnsim::hipMemcpyKind)>("hipMemcpyFromSymbol");
        if (real_func) return real_func(dst, symbol, count, offset, kind);
        return gcnsim::hipErrorLaunchFailure;
    }
    const auto* var = gcnsim::HijackManager::Get().FindRegisteredVar(symbol);
    if (!var || !var->dev_ptr) return gcnsim::hipErrorInvalidSymbol;
    if (offset > var->size || count > var->size - offset) return gcnsim::hipErrorInvalidValue;
    const void* src_target = static_cast<const char*>(var->dev_ptr) + offset;
    std::memcpy(dst, src_target, count);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset, gcnsim::hipMemcpyKind kind, gcnsim::hipStream_t stream) {
    (void)stream;
    return hipMemcpyFromSymbol(dst, symbol, count, offset, kind);
}

gcnsim::hipError_t hipGetLastError(void) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void)>("hipGetLastError");
        if (real_func) return real_func();
        return gcnsim::hipErrorLaunchFailure;
    }
    gcnsim::hipError_t err = g_last_error;
    g_last_error = gcnsim::hipSuccess;
    return err;
}

// Runtime API Launch Interceptor
gcnsim::hipError_t hipLaunchKernel(
    const void* function_address,
    gcnsim::dim3 numBlocks,
    gcnsim::dim3 dimBlocks,
    void** args,
    size_t sharedMemBytes,
    gcnsim::hipStream_t stream
) {
    if (gcnsim::is_hijack_verbose()) {
        std::cout << "[gcnsim_hip] hipLaunchKernel called!" << std::endl;
    }
    (void)sharedMemBytes;
    (void)stream;

    auto* reg = gcnsim::HijackManager::Get().GetRegisteredKernel(function_address);
    std::string k_name = reg ? reg->name : "";

    if (!gcnsim::HijackManager::Get().ShouldSimulateKernel(k_name)) {
        static auto real_launch = get_real_symbol<gcnsim::hipError_t(*)(const void*, gcnsim::dim3, gcnsim::dim3, void**, size_t, gcnsim::hipStream_t)>("hipLaunchKernel");
        if (real_launch) {
            return real_launch(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
        }
        return gcnsim::hipErrorLaunchFailure;
    }

    if (!reg) {
        if (gcnsim::is_hijack_verbose()) {
            std::cerr << "[gcnsim_hip] hipLaunchKernel called with unregistered function_address!" << std::endl;
        }
        return record_hip_error(gcnsim::hipErrorInvalidDeviceFunction);
    }

    const gcnsim::KernelInfo* ki = gcnsim::HijackManager::Get().ResolveKernelInfo(*reg);
    if (!ki) {
        std::cerr << "[gcnsim_hip] ResolveKernelInfo failed for kernel: " << k_name << std::endl;
        return record_hip_error(gcnsim::hipErrorInvalidDeviceFunction);
    }
    if (gcnsim::is_hijack_verbose()) {
        std::cout << "[gcnsim_hip] ResolveKernelInfo succeeded for kernel: " << k_name << "!" << std::endl;
    }
    if (const char* dump_path = std::getenv("GCNSIM_DUMP_HSACO")) {
        if (reg->hsaco_data && reg->hsaco_size > 0) {
            std::FILE* f = std::fopen(dump_path, "wb");
            if (f) {
                std::fwrite(reg->hsaco_data, 1, reg->hsaco_size, f);
                std::fclose(f);
            }
        }
    }

    // Pack arguments using metadata offsets and sizes
    uint32_t kernarg_size = ki->descriptor ? ki->descriptor->kernarg_size : 0;
    if (kernarg_size == 0) {
        for (const auto& arg : ki->args) {
            if (arg.offset + arg.size > kernarg_size) {
                kernarg_size = arg.offset + arg.size;
            }
        }
        if (kernarg_size == 0) kernarg_size = 256;
    }
    std::vector<uint8_t> kernarg_buffer(kernarg_size, 0);
    size_t param_idx = 0;
    for (const auto& arg : ki->args) {
        if (arg.offset > kernarg_buffer.size() || arg.size > kernarg_buffer.size() - arg.offset) {
            if (arg.value_kind.rfind("hidden_", 0) != 0) param_idx++;
            continue;
        }
        if (arg.value_kind.rfind("hidden_", 0) == 0) {
            if (arg.value_kind == "hidden_block_count_x") {
                uint32_t val = numBlocks.x;
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_block_count_y") {
                uint32_t val = numBlocks.y;
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_block_count_z") {
                uint32_t val = numBlocks.z;
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_x") {
                uint16_t val = static_cast<uint16_t>(dimBlocks.x);
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_y") {
                uint16_t val = static_cast<uint16_t>(dimBlocks.y);
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_z") {
                uint16_t val = static_cast<uint16_t>(dimBlocks.z);
                std::memcpy(kernarg_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            }
            continue;
        }
        if (args && args[param_idx]) {
            std::memcpy(kernarg_buffer.data() + arg.offset, args[param_idx], arg.size);
        }
        param_idx++;
    }

    if (gcnsim::is_hijack_verbose()) {
        std::cout << "[gcnsim_hip] kernarg_size=" << kernarg_buffer.size() << " grid=(" << numBlocks.x << "," << numBlocks.y << "," << numBlocks.z << ") block=(" << dimBlocks.x << "," << dimBlocks.y << "," << dimBlocks.z << ") bytes=";
        for (size_t i = 0; i < std::min<size_t>(kernarg_buffer.size(), 48); ++i) {
            std::printf("%02x", kernarg_buffer[i]);
            if ((i & 7) == 7) std::printf(" ");
        }
        std::cout << std::endl;
    }

    // Build gcnsim launch configuration (threads count = blocks * threads_per_block)
    gcnsim::LaunchConfig cfg;
    cfg.grid_x = numBlocks.x * dimBlocks.x;
    cfg.grid_y = numBlocks.y * dimBlocks.y;
    cfg.grid_z = numBlocks.z * dimBlocks.z;
    cfg.block_x = dimBlocks.x;
    cfg.block_y = dimBlocks.y;
    cfg.block_z = dimBlocks.z;
    cfg.shared_mem_bytes = static_cast<uint32_t>(sharedMemBytes);
    cfg.kernarg = kernarg_buffer.data();
    cfg.kernarg_size = kernarg_buffer.size();
    {
        gcnsim::hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, g_current_device) == gcnsim::hipSuccess && prop.multiProcessorCount > 0) {
            cfg.num_cus = static_cast<uint32_t>(prop.multiProcessorCount);
        }
    }

    {
        gcnsim::hipError_t dbg_err = gcnsim::hipSuccess;
        if (attach_debugger_if_needed(ki, cfg, &dbg_err)) {
            return dbg_err;
        }
    }

    cfg.enable_cycle_counting = true;
    cfg.trace_path = std::getenv("GCNSIM_TRACE");
    uint64_t kernel_cycles = 0;
    gcnsim::KernelStats stats;
    std::string err;
    bool ok = gcnsim::launch_kernel(*ki, cfg, err, &kernel_cycles, &stats);
    if (!ok) {
        std::cerr << "[gcnsim_hip] launch_kernel failed: " << err << std::endl;
        return record_hip_error(gcnsim::hipErrorLaunchFailure);
    }
    record_kernel_completion(ki, kernel_cycles, stats);
    return gcnsim::hipSuccess;
}

// Driver API Launch Interceptor
gcnsim::hipError_t hipModuleLaunchKernel(
    gcnsim::hipFunction_t f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, gcnsim::hipStream_t stream,
    void** kernelParams, void** extra
) {
    return hipExtModuleLaunchKernel(
        f,
        gridDimX * blockDimX, gridDimY * blockDimY, gridDimZ * blockDimZ,
        blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, stream, kernelParams, extra,
        nullptr, nullptr, 0
    );
}

// Driver Extension Launch Interceptor (the primary driver launcher)
gcnsim::hipError_t hipExtModuleLaunchKernel(
    gcnsim::hipFunction_t f,
    uint32_t globalWorkSizeX, uint32_t globalWorkSizeY, uint32_t globalWorkSizeZ,
    uint32_t localWorkSizeX,  uint32_t localWorkSizeY,  uint32_t localWorkSizeZ,
    size_t sharedMemBytes, gcnsim::hipStream_t hStream,
    void** kernelParams, void** extra,
    gcnsim::hipEvent_t startEvent, gcnsim::hipEvent_t stopEvent,
    uint32_t flags
) {
    (void)sharedMemBytes;
    (void)flags;

    // Wait: if dynamic interception is globally disabled, call the real one!
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_launch = get_real_symbol<gcnsim::hipError_t(*)(
            gcnsim::hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
            size_t, gcnsim::hipStream_t, void**, void**, gcnsim::hipEvent_t, gcnsim::hipEvent_t, uint32_t
        )>("hipExtModuleLaunchKernel");
        if (real_launch) {
            return real_launch(f, globalWorkSizeX, globalWorkSizeY, globalWorkSizeZ,
                               localWorkSizeX, localWorkSizeY, localWorkSizeZ,
                               sharedMemBytes, hStream, kernelParams, extra, startEvent, stopEvent, flags);
        }
        return gcnsim::hipErrorLaunchFailure;
    }

    // When dynamic hijack is enabled, f is a pointer to the KernelInfo directly, 
    // or to our SimulatedFunction representation (depending on how module loading was hijacked).
    // Let's make it robust: try to cast directly to const gcnsim::KernelInfo* first.
    const gcnsim::KernelInfo* ki = reinterpret_cast<const gcnsim::KernelInfo*>(f);
    if (!ki || ki->name.empty()) {
        return record_hip_error(gcnsim::hipErrorInvalidDeviceFunction);
    }

    // Build gcnsim launch configuration (globalWorkSize is already total threads)
    gcnsim::LaunchConfig cfg;
    cfg.grid_x  = globalWorkSizeX;
    cfg.grid_y  = globalWorkSizeY;
    cfg.shared_mem_bytes = sharedMemBytes;
    cfg.grid_z  = globalWorkSizeZ;
    cfg.block_x = localWorkSizeX;
    cfg.block_y = localWorkSizeY;
    if (localWorkSizeX == 0 || localWorkSizeY == 0 || localWorkSizeZ == 0) {
        return record_hip_error(gcnsim::hipErrorInvalidValue);
    }

    cfg.block_z = localWorkSizeZ;

    std::vector<uint8_t> unpacked_buffer;

    if (kernelParams) {
        // Mode A: unpack using metadata offsets/sizes
        uint32_t kernarg_size = ki->descriptor ? ki->descriptor->kernarg_size : 0;
        if (kernarg_size == 0) {
            for (const auto& arg : ki->args) {
                if (arg.offset + arg.size > kernarg_size) {
                    kernarg_size = arg.offset + arg.size;
                }
            }
            if (kernarg_size == 0) kernarg_size = 256;
        }
        unpacked_buffer.assign(kernarg_size, 0);
        size_t param_idx = 0;
        for (const auto& arg : ki->args) {
            if (arg.offset > unpacked_buffer.size() || arg.size > unpacked_buffer.size() - arg.offset) {
                if (arg.value_kind.rfind("hidden_", 0) != 0) param_idx++;
                continue;
            }
            if (arg.value_kind.rfind("hidden_", 0) == 0) {
                if (arg.value_kind == "hidden_block_count_x") {
                    uint32_t val = globalWorkSizeX / localWorkSizeX;
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                } else if (arg.value_kind == "hidden_block_count_y") {
                    uint32_t val = globalWorkSizeY / localWorkSizeY;
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                } else if (arg.value_kind == "hidden_block_count_z") {
                    uint32_t val = globalWorkSizeZ / localWorkSizeZ;
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                } else if (arg.value_kind == "hidden_group_size_x") {
                    uint16_t val = static_cast<uint16_t>(localWorkSizeX);
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                } else if (arg.value_kind == "hidden_group_size_y") {
                    uint16_t val = static_cast<uint16_t>(localWorkSizeY);
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                } else if (arg.value_kind == "hidden_group_size_z") {
                    uint16_t val = static_cast<uint16_t>(localWorkSizeZ);
                    std::memcpy(unpacked_buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
                }
                continue;
            }
            if (kernelParams[param_idx]) {
                std::memcpy(unpacked_buffer.data() + arg.offset, kernelParams[param_idx], arg.size);
            }
            param_idx++;
        }
        cfg.kernarg = unpacked_buffer.data();
        cfg.kernarg_size = unpacked_buffer.size();
    } else if (extra) {
        // Mode B: parse extra arguments list
        void* packed_buffer = nullptr;
        size_t packed_size = 0;

        for (size_t i = 0; extra[i] != nullptr && extra[i] != HIP_LAUNCH_PARAM_END; ) {
            if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) {
                if (extra[i + 1] == nullptr || extra[i + 1] == HIP_LAUNCH_PARAM_END) break;
                packed_buffer = extra[i + 1];
                i += 2;
            } else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
                if (extra[i + 1] == nullptr || extra[i + 1] == HIP_LAUNCH_PARAM_END) break;
                uintptr_t val = reinterpret_cast<uintptr_t>(extra[i + 1]);
                if (val < 1048576) {
                    packed_size = static_cast<size_t>(val);
                } else {
                    packed_size = *reinterpret_cast<const size_t*>(extra[i + 1]);
                }
                i += 2;
            } else {
                i++;
            }
        }
        cfg.kernarg = packed_buffer;
        cfg.kernarg_size = packed_size;
    } else {
        cfg.kernarg = nullptr;
        cfg.kernarg_size = 0;
    }

    if (gcnsim::is_hijack_verbose()) {
        if (ki) {
            fprintf(stderr, "[HIJACK] Launching kernel: %s\n", ki->name.c_str());
            fprintf(stderr, "[HIJACK] grid=(%u, %u, %u) block=(%u, %u, %u)\n",
                    cfg.grid_x, cfg.grid_y, cfg.grid_z,
                    cfg.block_x, cfg.block_y, cfg.block_z);
        }

        if (cfg.kernarg) {
            fprintf(stderr, "[KERNARG DUMP] size=%zu\n", cfg.kernarg_size);
            const uint32_t* ka32 = reinterpret_cast<const uint32_t*>(cfg.kernarg);
            size_t n_dwords = cfg.kernarg_size / 4;
            for (size_t i = 0; i < n_dwords; i += 4) {
                size_t end = std::min(i + 4, n_dwords);
                fprintf(stderr, "  ka[%02zu..%02zu]:", i, end - 1);
                for (size_t k = i; k < end; ++k) {
                    fprintf(stderr, " 0x%08x", ka32[k]);
                }
                fprintf(stderr, "\n");
            }
        }
    }

    {
        gcnsim::hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, g_current_device) == gcnsim::hipSuccess && prop.multiProcessorCount > 0) {
            cfg.num_cus = static_cast<uint32_t>(prop.multiProcessorCount);
        }
    }

    if (startEvent) {
        hipEventRecord(startEvent, hStream);
    }

    {
        gcnsim::hipError_t dbg_err = gcnsim::hipSuccess;
        if (attach_debugger_if_needed(ki, cfg, &dbg_err)) {
            if (stopEvent) {
                hipEventRecord(stopEvent, hStream);
            }
            return dbg_err;
        }
    }

    cfg.enable_cycle_counting = true;
    cfg.trace_path = std::getenv("GCNSIM_TRACE");
    uint64_t kernel_cycles = 0;
    gcnsim::KernelStats stats;
    std::string err;
    bool ok = gcnsim::launch_kernel(*ki, cfg, err, &kernel_cycles, &stats);
    if (!ok) {
        std::cerr << "[gcnsim_hip] launch_kernel failed: " << err << std::endl;
        return record_hip_error(gcnsim::hipErrorLaunchFailure);
    }
    record_kernel_completion(ki, kernel_cycles, stats);

    if (stopEvent) {
        hipEventRecord(stopEvent, hStream);
    }

    return gcnsim::hipSuccess;
}

static std::mutex g_loaded_modules_mutex;
static std::vector<gcnsim::HsacoModule*> g_loaded_modules;

gcnsim::hipError_t hipModuleLoad(gcnsim::hipModule_t* module, const char* fname) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t*, const char*)>("hipModuleLoad");
        if (real_func) return real_func(module, fname);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!module || !fname) return record_hip_error(gcnsim::hipErrorInvalidValue);

    std::string err;
    std::string path_to_load = fname;

    // 1. Fallback for -xnack- / -xnack+ if .hsaco path doesn't exist directly
    if (!std::ifstream(path_to_load).is_open() && path_to_load.size() > 6 && path_to_load.substr(path_to_load.size() - 6) == ".hsaco") {
        std::string try_xnack_neg = path_to_load.substr(0, path_to_load.size() - 6) + "-xnack-.hsaco";
        if (std::ifstream(try_xnack_neg).is_open()) {
            path_to_load = try_xnack_neg;
        } else {
            std::string try_xnack_pos = path_to_load.substr(0, path_to_load.size() - 6) + "-xnack+.hsaco";
            if (std::ifstream(try_xnack_pos).is_open()) {
                path_to_load = try_xnack_pos;
            }
        }
    }

    // 2. Handle CCOB (Compressed Code Object Bundle) from Tensile
    std::ifstream check_file(path_to_load, std::ios::binary);
    if (check_file.is_open()) {
        char magic[4] = {0};
        check_file.read(magic, 4);
        if (magic[0] == 'C' && magic[1] == 'C' && magic[2] == 'O' && magic[3] == 'B') {
            check_file.close();
            const char* env_arch = std::getenv("GCN_SIM_ARCH");
            std::string arch = gcnsim::canonical_isa_arch(env_arch ? env_arch : "gfx90a");

            size_t last_slash = path_to_load.find_last_of("/\\");
            std::string base_name = (last_slash != std::string::npos) ? path_to_load.substr(last_slash + 1) : path_to_load;
            std::string unbundled = "/tmp/gcnsim_" + std::to_string(getpid()) + "_" + base_name + "_" + arch + ".co";

            std::ifstream test_unbundled(unbundled);
            if (!test_unbundled.is_open()) {
                std::string bundler = "/opt/rocm/lib/llvm/bin/clang-offload-bundler";
                if (!std::ifstream(bundler).is_open()) bundler = "/opt/rocm/bin/clang-offload-bundler";
                std::string cmd = bundler + " --unbundle --type=o --input=\"" + path_to_load + "\" --targets=hip-amdgcn-amd-amdhsa--" + arch + " -output=\"" + unbundled + "\" --allow-missing-bundles 2>/dev/null";
                int ret = std::system(cmd.c_str());
                (void)ret;
                if (!std::ifstream(unbundled).is_open()) {
                    cmd = bundler + " --unbundle --type=o --input=\"" + path_to_load + "\" --targets=hipv4-amdgcn-amd-amdhsa--" + arch + " -output=\"" + unbundled + "\" --allow-missing-bundles 2>/dev/null";
                    ret = std::system(cmd.c_str());
                    (void)ret;
                }
            }
            if (std::ifstream(unbundled).is_open()) {
                path_to_load = unbundled;
            }
        }
    }

    auto mod = gcnsim::load_hsaco(path_to_load, err);
    if (!mod && !path_to_load.empty() && path_to_load[0] != '/') {
        std::string err2;
        std::string try_path = "../" + path_to_load;
        mod = gcnsim::load_hsaco(try_path, err2);
        if (!mod) {
            try_path = "../../" + path_to_load;
            mod = gcnsim::load_hsaco(try_path, err2);
        }
        if (mod) {
            path_to_load = try_path;
        }
    }

    if (!mod) {
        std::cerr << "[gcnsim_hip] hipModuleLoad failed to load " << fname << ": " << err << std::endl;
        return record_hip_error(gcnsim::hipErrorNotFound);
    }

    auto* heap_mod = new gcnsim::HsacoModule(std::move(*mod));
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        g_loaded_modules.push_back(heap_mod);
    }
    *module = reinterpret_cast<gcnsim::hipModule_t>(heap_mod);
    return gcnsim::hipSuccess;
}

static size_t get_inmemory_elf_size(const void* image) {
    if (!image) return 0;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(image);
    if (bytes[0] != 0x7f || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') {
        return 0;
    }
    const Elf64_Ehdr* ehdr = reinterpret_cast<const Elf64_Ehdr*>(image);
    size_t max_size = sizeof(Elf64_Ehdr);
    if (ehdr->e_phoff > 0) {
        max_size = std::max(max_size, (size_t)(ehdr->e_phoff + ehdr->e_phentsize * ehdr->e_phnum));
    }
    if (ehdr->e_shoff > 0) {
        max_size = std::max(max_size, (size_t)(ehdr->e_shoff + ehdr->e_shentsize * ehdr->e_shnum));
        const Elf64_Shdr* shdrs = reinterpret_cast<const Elf64_Shdr*>(bytes + ehdr->e_shoff);
        for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
            if (shdrs[i].sh_type != SHT_NOBITS) {
                max_size = std::max(max_size, (size_t)(shdrs[i].sh_offset + shdrs[i].sh_size));
            }
        }
    }
    return max_size;
}

gcnsim::hipError_t hipModuleLoadData(gcnsim::hipModule_t* module, const void* image) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t*, const void*)>("hipModuleLoadData");
        if (real_func) return real_func(module, image);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!module || !image) return gcnsim::hipErrorInvalidValue;

    size_t size = get_inmemory_elf_size(image);
    if (size == 0) return gcnsim::hipErrorInvalidImage;

    std::string err;
    auto mod = gcnsim::load_hsaco_from_memory(reinterpret_cast<const uint8_t*>(image), size, err);
    if (!mod) {
        std::cerr << "[gcnsim_hip] hipModuleLoadData failed: " << err << std::endl;
        return gcnsim::hipErrorInvalidImage;
    }

    auto* heap_mod = new gcnsim::HsacoModule(std::move(*mod));
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        g_loaded_modules.push_back(heap_mod);
    }
    *module = reinterpret_cast<gcnsim::hipModule_t>(heap_mod);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipModuleLoadDataEx(
    gcnsim::hipModule_t* module,
    const void* image,
    unsigned int numOptions,
    gcnsim::hipJitOption* options,
    void** optionValues
) {
    (void)numOptions; (void)options; (void)optionValues;
    return hipModuleLoadData(module, image);
}

gcnsim::hipError_t hipModuleGetFunction(gcnsim::hipFunction_t* function, gcnsim::hipModule_t module, const char* name) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipFunction_t*, gcnsim::hipModule_t, const char*)>("hipModuleGetFunction");
        if (real_func) return real_func(function, module, name);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!function || !name) return gcnsim::hipErrorInvalidValue;

    auto* heap_mod = reinterpret_cast<gcnsim::HsacoModule*>(module);
    if (heap_mod) {
        for (const auto& k : heap_mod->kernels) {
            if (k.name == name) {
                *function = reinterpret_cast<gcnsim::hipFunction_t>(const_cast<gcnsim::KernelInfo*>(&k));
                return gcnsim::hipSuccess;
            }
        }
    }

    // Fallback: search across all loaded modules
    size_t mod_count = 0;
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        mod_count = g_loaded_modules.size();
        for (auto* m : g_loaded_modules) {
            if (m == heap_mod) continue;
            for (const auto& k : m->kernels) {
                if (k.name == name) {
                    *function = reinterpret_cast<gcnsim::hipFunction_t>(const_cast<gcnsim::KernelInfo*>(&k));
                    return gcnsim::hipSuccess;
                }
            }
        }
    }

    std::cerr << "[gcnsim_hip] hipModuleGetFunction: kernel " << name << " not found in module (searched " << mod_count << " modules)" << std::endl;
    return gcnsim::hipErrorNotFound;
}

gcnsim::hipError_t hipModuleUnload(gcnsim::hipModule_t module) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t)>("hipModuleUnload");
        if (real_func) return real_func(module);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (module) {
        auto* heap_mod = reinterpret_cast<gcnsim::HsacoModule*>(module);
        {
            std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
            g_loaded_modules.erase(
                std::remove(g_loaded_modules.begin(), g_loaded_modules.end(), heap_mod),
                g_loaded_modules.end());
        }
        delete heap_mod;
    }
    return gcnsim::hipSuccess;
}

uint16_t __gnu_f2h_ieee(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000;
        uint32_t t = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1 << (t - 1);
        mant = (mant + round_bit) >> t;
        return static_cast<uint16_t>(sign | mant);
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7e00); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7c00); // Inf (overflow or inf)
    }
    uint32_t round_bit = 0x00001000;
    mant = (mant + round_bit - 1 + ((mant >> 13) & 1)) >> 13;
    if (mant > 0x3ff) {
        mant = 0;
        exp++;
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

float __gnu_h2f_ieee(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t val;
    if (exp == 0) {
        if (mant == 0) {
            val = sign;
        } else {
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x400;
            val = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        val = sign | 0x7f800000 | (mant << 13);
    } else {
        val = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &val, 4);
    return f;
}

// PyTorch / ROCm Runtime Support APIs
gcnsim::hipError_t hipInit(unsigned int flags) {
    (void)flags;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(unsigned int)>("hipInit");
        if (real_func) return real_func(flags);
    }
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDriverGetVersion(int* driverVersion) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*)>("hipDriverGetVersion");
        if (real_func) return real_func(driverVersion);
    }
    if (!driverVersion) return gcnsim::hipErrorInvalidValue;
    *driverVersion = 60200000;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipRuntimeGetVersion(int* runtimeVersion) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(int*)>("hipRuntimeGetVersion");
        if (real_func) return real_func(runtimeVersion);
    }
    if (!runtimeVersion) return gcnsim::hipErrorInvalidValue;
    *runtimeVersion = 60200000;
    return gcnsim::hipSuccess;
}

const char* hipGetErrorName(gcnsim::hipError_t hip_error) {
    switch (hip_error) {
        case gcnsim::hipSuccess: return "hipSuccess";
        case gcnsim::hipErrorInvalidValue: return "hipErrorInvalidValue";
        case gcnsim::hipErrorOutOfMemory: return "hipErrorOutOfMemory";
        case gcnsim::hipErrorInvalidDeviceFunction: return "hipErrorInvalidDeviceFunction";
        case gcnsim::hipErrorInvalidSymbol: return "hipErrorInvalidSymbol";
        case gcnsim::hipErrorInvalidImage: return "hipErrorInvalidImage";
        case gcnsim::hipErrorNotFound: return "hipErrorNotFound";
        case gcnsim::hipErrorNotSupported: return "hipErrorNotSupported";
        case gcnsim::hipErrorLaunchFailure: return "hipErrorLaunchFailure";
        default: return "hipErrorUnknown";
    }
}

gcnsim::hipError_t hipPeekAtLastError(void) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void)>("hipPeekAtLastError");
        if (real_func) return real_func();
    }
    return g_last_error;
}

gcnsim::hipError_t hipMemGetInfo(size_t* free, size_t* total) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(size_t*, size_t*)>("hipMemGetInfo");
        if (real_func) return real_func(free, total);
    }
    const size_t total_mem = 16ULL * 1024 * 1024 * 1024;
    if (free) *free = total_mem;
    if (total) *total = total_mem;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
    return hipHostAlloc(ptr, size, flags);
}

gcnsim::hipError_t hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags) {
    (void)flags;
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*, size_t, unsigned int)>("hipHostRegister");
        if (real_func) return real_func(hostPtr, sizeBytes, flags);
    }
    if (!hostPtr || sizeBytes == 0) return gcnsim::hipErrorInvalidValue;
    gcnsim::MemoryManager::Get().RegisterRegion(reinterpret_cast<uint64_t>(hostPtr), sizeBytes, "hipHostRegister");
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipHostUnregister(void* hostPtr) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(void*)>("hipHostUnregister");
        if (real_func) return real_func(hostPtr);
    }
    (void)hostPtr;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipFuncGetAttributes(gcnsim::hipFuncAttributes* attr, const void* func) {
    (void)func;
    if (!attr) return gcnsim::hipErrorInvalidValue;
    std::memset(attr, 0, sizeof(*attr));
    attr->binaryVersion = 90;
    attr->maxThreadsPerBlock = 1024;
    attr->numRegs = 32;
    attr->maxDynamicSharedSizeBytes = 65536;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
    (void)func; (void)dynamicSMemSize;
    if (!numBlocks || blockSize <= 0) return gcnsim::hipErrorInvalidValue;
    *numBlocks = std::max(1, 1024 / blockSize);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, const void* func, size_t dynamicSMemSize, int blockSizeLimit) {
    (void)func; (void)dynamicSMemSize;
    if (!gridSize || !blockSize) return gcnsim::hipErrorInvalidValue;
    *blockSize = (blockSizeLimit > 0 && blockSizeLimit < 256) ? blockSizeLimit : 256;
    *gridSize = 64;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamCreateWithPriority(gcnsim::hipStream_t* stream, unsigned int flags, int priority) {
    (void)priority;
    return hipStreamCreateWithFlags(stream, flags);
}

gcnsim::hipError_t hipDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -1;
    return gcnsim::hipSuccess;
}

int hipGetStreamDeviceId(gcnsim::hipStream_t stream) {
    (void)stream;
    return g_current_device;
}

gcnsim::hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t sizeBytes, gcnsim::hipMemcpyKind kind, gcnsim::hipStream_t stream) {
    return hipMemcpyAsync(dst, src, sizeBytes, kind, stream);
}

gcnsim::hipError_t hipIpcGetMemHandle(void* handle, void* devPtr) {
    (void)handle; (void)devPtr;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipIpcOpenMemHandle(void** devPtr, void* handle, unsigned int flags) {
    (void)devPtr; (void)handle; (void)flags;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipIpcCloseMemHandle(void* devPtr) {
    (void)devPtr;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipStreamBeginCapture(gcnsim::hipStream_t stream, int mode) {
    (void)stream; (void)mode;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipStreamEndCapture(gcnsim::hipStream_t stream, void** graph) {
    (void)stream;
    if (graph) *graph = nullptr;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipStreamIsCapturing(gcnsim::hipStream_t stream, int* pCaptureStatus) {
    (void)stream;
    if (!pCaptureStatus) return gcnsim::hipErrorInvalidValue;
    *pCaptureStatus = 0; // hipStreamCaptureStatusNone
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipStreamGetCaptureInfo(gcnsim::hipStream_t stream, int* pCaptureStatus, unsigned long long* pId) {
    (void)stream;
    if (pCaptureStatus) *pCaptureStatus = 0;
    if (pId) *pId = 0;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipThreadExchangeStreamCaptureMode(int* mode) {
    if (!mode) return gcnsim::hipErrorInvalidValue;
    *mode = 0;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGraphInstantiate(void** graphExec, void* graph, void* errorNode, char* logBuffer, size_t bufferSize) {
    (void)graph; (void)errorNode; (void)logBuffer; (void)bufferSize;
    if (graphExec) *graphExec = nullptr;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipGraphLaunch(void* graphExec, gcnsim::hipStream_t stream) {
    (void)graphExec; (void)stream;
    return gcnsim::hipErrorNotSupported;
}

gcnsim::hipError_t hipGraphDestroy(void* graph) {
    (void)graph;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGraphExecDestroy(void* graphExec) {
    (void)graphExec;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGraphGetNodes(void* graph, void** nodes, size_t* numNodes) {
    (void)graph; (void)nodes;
    if (numNodes) *numNodes = 0;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipGraphDebugDotPrint(void* graph, const char* path, unsigned int flags) {
    (void)graph; (void)path; (void)flags;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDevicePrimaryCtxGetState(int dev, unsigned int* flags, int* active) {
    (void)dev;
    if (flags) *flags = 0;
    if (active) *active = 1;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDevicePrimaryCtxRetain(void** pctx, int dev) {
    if (!pctx) return gcnsim::hipErrorInvalidValue;
    *pctx = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + dev));
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDevicePrimaryCtxRelease(int dev) {
    (void)dev;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceGet(int* device, int ordinal) {
    if (!device || ordinal < 0) return gcnsim::hipErrorInvalidValue;
    *device = ordinal;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceGetName(char* name, int len, int device) {
    if (!name || len <= 0) return gcnsim::hipErrorInvalidValue;
    gcnsim::hipDeviceProp_t prop{};
    auto err = hipGetDeviceProperties(&prop, device);
    if (err != gcnsim::hipSuccess) return err;
    std::snprintf(name, static_cast<size_t>(len), "%s", prop.name);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipDeviceTotalMem(size_t* bytes, int device) {
    (void)device;
    if (!bytes) return gcnsim::hipErrorInvalidValue;
    *bytes = 16ULL * 1024 * 1024 * 1024;
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipCtxGetCurrent(void** ctx) {
    if (!ctx) return gcnsim::hipErrorInvalidValue;
    *ctx = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + g_current_device));
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipCtxSetCurrent(void* ctx) {
    (void)ctx;
    return gcnsim::hipSuccess;
}

} // extern "C"
