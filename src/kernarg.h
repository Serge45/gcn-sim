#pragma once

#include "gcnsim/elf_loader.h"

namespace gcnsim {

bool pack_kernel_params(const KernelInfo& kernel, void* const* params,
                        std::vector<uint8_t>& buffer, std::string& error_msg);

} // namespace gcnsim
