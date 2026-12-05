#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gcnsim {

class UnsupportedInstructionException : public std::runtime_error {
public:
    uint64_t pc;
    uint32_t enc0;
    uint32_t enc1;
    int      opcode_id;

    UnsupportedInstructionException(uint64_t pc_val, uint32_t e0, uint32_t e1,
                                    int op_id, const std::string& msg)
        : std::runtime_error(msg), pc(pc_val), enc0(e0), enc1(e1), opcode_id(op_id) {}
};

class InvalidPcException : public std::runtime_error {
public:
    uint64_t pc;
    size_t   code_size;

    InvalidPcException(uint64_t pc_val, size_t sz, const std::string& msg)
        : std::runtime_error(msg), pc(pc_val), code_size(sz) {}
};

class ExecutionLimitException : public std::runtime_error {
public:
    uint64_t pc;
    uint64_t insn_count;

    ExecutionLimitException(uint64_t pc_val, uint64_t cnt, const std::string& msg)
        : std::runtime_error(msg), pc(pc_val), insn_count(cnt) {}
};

class SchedulerDeadlockException : public std::runtime_error {
public:
    explicit SchedulerDeadlockException(const std::string& msg)
        : std::runtime_error(msg) {}
};

inline bool allow_unimplemented_opcodes() {
    const char* env = std::getenv("GCN_SIM_ALLOW_UNIMPLEMENTED");
    return env && (std::strcmp(env, "1") == 0 ||
                   std::strcmp(env, "true") == 0 ||
                   std::strcmp(env, "on") == 0);
}

} // namespace gcnsim
