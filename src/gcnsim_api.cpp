#include "gcnsim/gcnsim.h"
#include "gcnsim/elf_loader.h"
#include "kernarg.h"
#include <cstring>
#include <vector>
#include <algorithm>

namespace gcnsim {

std::optional<SimModule> module_load(const std::string& hsaco_path, std::string& err) {
    auto result = load_hsaco(hsaco_path, err);
    if (!result) return std::nullopt;
    SimModule sm;
    sm.mod = std::move(*result);
    return sm;
}

std::optional<SimFunction> module_get_function(SimModule& mod,
                                                const std::string& name,
                                                std::string& err)
{
    for (const KernelInfo& ki : mod.mod.kernels) {
        if (ki.name == name) {
            SimFunction sf;
            sf.kernel = &ki;
            sf.owner  = &mod;
            return sf;
        }
    }
    err = "Kernel not found: " + name;
    return std::nullopt;
}

bool pack_kernel_params(const KernelInfo& kernel, void* const* params,
                        std::vector<uint8_t>& buffer, std::string& error_msg) {
    size_t size = kernel.descriptor ? kernel.descriptor->kernarg_size : 0;
    if (kernel.args.empty() && params && size != 0) {
        error_msg = "Kernel argument metadata is unavailable. Supply a packed kernarg buffer.";
        return false;
    }
    if (size == 0) {
        for (const auto& arg : kernel.args) {
            size = std::max(size, static_cast<size_t>(arg.offset) + arg.size);
        }
    }
    buffer.assign(size, 0);
    size_t param_index = 0;
    for (const auto& arg : kernel.args) {
        if (arg.offset > size || arg.size > size - arg.offset) {
            error_msg = "Kernel argument is outside the kernarg segment: " + arg.name;
            return false;
        }
        if (arg.value_kind.starts_with("hidden_")) continue;
        if (!params || !params[param_index]) {
            error_msg = "Missing kernel argument: " + arg.name;
            return false;
        }
        if (arg.size != 0) {
            std::memcpy(buffer.data() + arg.offset, params[param_index], arg.size);
        }
        ++param_index;
    }
    return true;
}

bool launch_kernel(SimFunction& fn,
                   uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                   uint32_t block_x, uint32_t block_y, uint32_t block_z,
                   void** kernel_params,
                   std::string& err,
                   bool enable_cycle_counting,
                   uint64_t* total_cycles,
                   uint32_t global_mem_latency,
                   const char* trace_path)
{
    if (!fn.kernel) {
        err = "SimFunction has null kernel";
        return false;
    }

    std::vector<uint8_t> kernarg_buf;
    if (!pack_kernel_params(*fn.kernel, kernel_params, kernarg_buf, err)) return false;

    LaunchConfig cfg;
    cfg.grid_x  = grid_x;
    cfg.grid_y  = grid_y;
    cfg.grid_z  = grid_z;
    cfg.block_x = block_x;
    cfg.block_y = block_y;
    cfg.block_z = block_z;
    cfg.kernarg  = kernarg_buf.data();
    cfg.kernarg_size = kernarg_buf.size();
    cfg.enable_cycle_counting = enable_cycle_counting;
    cfg.global_mem_latency = global_mem_latency;
    cfg.trace_path = trace_path;

    return launch_kernel(*fn.kernel, cfg, err, total_cycles);
}

} // namespace gcnsim
