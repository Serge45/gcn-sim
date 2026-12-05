#include "hijack_internal.h"
#include "gcnsim/debugger_core.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>

namespace gcnsim::hijack_detail {

bool attach_debugger_if_needed(const gcnsim::KernelInfo* ki, const gcnsim::LaunchConfig& cfg,
                               gcnsim::hipError_t* out_err) {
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

std::vector<uint8_t> pack_kernargs(
    const KernelInfo& ki,
    void** params,
    uint32_t block_count_x,
    uint32_t block_count_y,
    uint32_t block_count_z,
    uint32_t group_size_x,
    uint32_t group_size_y,
    uint32_t group_size_z) {
    uint32_t kernarg_size = ki.descriptor ? ki.descriptor->kernarg_size : 0;
    if (kernarg_size == 0) {
        for (const auto& arg : ki.args) {
            if (arg.offset + arg.size > kernarg_size) {
                kernarg_size = arg.offset + arg.size;
            }
        }
        if (kernarg_size == 0) kernarg_size = 256;
    }
    std::vector<uint8_t> buffer(kernarg_size, 0);
    size_t param_idx = 0;
    for (const auto& arg : ki.args) {
        if (arg.offset > buffer.size() || arg.size > buffer.size() - arg.offset) {
            if (arg.value_kind.rfind("hidden_", 0) != 0) param_idx++;
            continue;
        }
        if (arg.value_kind.rfind("hidden_", 0) == 0) {
            if (arg.value_kind == "hidden_block_count_x") {
                uint32_t val = block_count_x;
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_block_count_y") {
                uint32_t val = block_count_y;
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_block_count_z") {
                uint32_t val = block_count_z;
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_x") {
                uint16_t val = static_cast<uint16_t>(group_size_x);
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_y") {
                uint16_t val = static_cast<uint16_t>(group_size_y);
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            } else if (arg.value_kind == "hidden_group_size_z") {
                uint16_t val = static_cast<uint16_t>(group_size_z);
                std::memcpy(buffer.data() + arg.offset, &val, std::min<size_t>(arg.size, sizeof(val)));
            }
            continue;
        }
        if (params && params[param_idx]) {
            std::memcpy(buffer.data() + arg.offset, params[param_idx], arg.size);
        }
        param_idx++;
    }
    return buffer;
}

} // namespace gcnsim::hijack_detail

using namespace gcnsim::hijack_detail;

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
    std::vector<uint8_t> kernarg_buffer = pack_kernargs(
        *ki, args,
        numBlocks.x, numBlocks.y, numBlocks.z,
        dimBlocks.x, dimBlocks.y, dimBlocks.z);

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
        unpacked_buffer = pack_kernargs(
            *ki, kernelParams,
            globalWorkSizeX / localWorkSizeX,
            globalWorkSizeY / localWorkSizeY,
            globalWorkSizeZ / localWorkSizeZ,
            localWorkSizeX, localWorkSizeY, localWorkSizeZ);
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

} // extern "C"
