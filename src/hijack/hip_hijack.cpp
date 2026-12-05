#include "hijack_internal.h"
#include <cstring>

namespace gcnsim::hijack_detail {

thread_local hipError_t g_last_error = hipSuccess;
thread_local int g_current_device = 0;
std::mutex g_sim_time_mutex;
uint64_t g_simulated_gpu_cycles = 0;
double g_simulated_gpu_time_ms = 0.0;

} // namespace gcnsim::hijack_detail

using namespace gcnsim::hijack_detail;

extern "C" {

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


} // extern "C"
