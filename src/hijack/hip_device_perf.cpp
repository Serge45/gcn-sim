#include "hijack_internal.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gcnsim::hijack_detail {

struct ArchClockSpec {
    uint32_t boost_khz;
    uint32_t base_khz;
};

ArchClockSpec get_arch_clock_spec(const std::string& arch) {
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

uint32_t resolve_device_clock_khz(const std::string& arch) {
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

void record_kernel_completion(const gcnsim::KernelInfo* ki, uint64_t kernel_cycles, const gcnsim::KernelStats& stats) {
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

} // namespace gcnsim::hijack_detail

using namespace gcnsim::hijack_detail;

extern "C" {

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
