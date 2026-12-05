#include "hijack_internal.h"
#include <algorithm>
#include <cstring>

using namespace gcnsim::hijack_detail;

extern "C" {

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
    if (!hostPtr) return record_hip_error(gcnsim::hipErrorInvalidValue);
    gcnsim::MemoryManager::Get().UnregisterRegion(reinterpret_cast<uint64_t>(hostPtr));
    return gcnsim::hipSuccess;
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


} // extern "C"
