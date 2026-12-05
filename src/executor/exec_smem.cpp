#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"

namespace gcnsim::exec_detail {

bool exec_smem(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
    // -----------------------------------------------------------------------
    // SMEM — stores and atomics
    // -----------------------------------------------------------------------
    case Opcode::S_STORE_DWORD: {
        uint64_t addr = smem_addr(wave, inst);
        mem_store_u32(addr, wave.sgpr[inst.dst.index]);
        break;
    }
    case Opcode::S_STORE_DWORDX2: {
        uint64_t addr = smem_addr(wave, inst);
        mem_store_u32(addr,     wave.sgpr[inst.dst.index]);
        mem_store_u32(addr + 4, wave.sgpr[inst.dst.index + 1]);
        break;
    }
    case Opcode::S_STORE_DWORDX4: {
        uint64_t addr = smem_addr(wave, inst);
        for (int i = 0; i < 4; i++)
            mem_store_u32(addr + i * 4, wave.sgpr[inst.dst.index + i]);
        break;
    }
    case Opcode::S_ATOMIC_ADD: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t val = mem_load_u32(addr);
        uint32_t addend = wave.sgpr[inst.dst.index];
        mem_store_u32(addr, val + addend);
        break;
    }
    case Opcode::S_ATOMIC_SUB: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t val = mem_load_u32(addr);
        mem_store_u32(addr, val - wave.sgpr[inst.dst.index]);
        break;
    }
    case Opcode::S_ATOMIC_AND: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t val = mem_load_u32(addr);
        mem_store_u32(addr, val & wave.sgpr[inst.dst.index]);
        break;
    }
    case Opcode::S_ATOMIC_OR: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t val = mem_load_u32(addr);
        mem_store_u32(addr, val | wave.sgpr[inst.dst.index]);
        break;
    }
    case Opcode::S_ATOMIC_XOR: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t val = mem_load_u32(addr);
        mem_store_u32(addr, val ^ wave.sgpr[inst.dst.index]);
        break;
    }
    case Opcode::S_ATOMIC_SWAP: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t old = mem_load_u32(addr);
        mem_store_u32(addr, wave.sgpr[inst.dst.index]);
        wave.sgpr[inst.dst.index] = old;
        break;
    }
    case Opcode::S_ATOMIC_DEC: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t old = mem_load_u32(addr);
        uint32_t max_val = wave.sgpr[inst.dst.index];
        mem_store_u32(addr, ((old == 0) || (old > max_val)) ? max_val : (old - 1));
        wave.sgpr[inst.dst.index] = old;
        break;
    }
    case Opcode::S_ATOMIC_INC: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t old = mem_load_u32(addr);
        uint32_t max_val = wave.sgpr[inst.dst.index];
        mem_store_u32(addr, (old >= max_val) ? 0 : (old + 1));
        wave.sgpr[inst.dst.index] = old;
        break;
    }
    case Opcode::S_ATOMIC_CMPSWAP: {
        uint64_t addr = smem_addr(wave, inst);
        uint32_t old = mem_load_u32(addr);
        uint32_t cmp = wave.sgpr[inst.dst.index + 1];
        uint32_t val = wave.sgpr[inst.dst.index];
        if (old == cmp) mem_store_u32(addr, val);
        wave.sgpr[inst.dst.index] = old;
        break;
    }
    case Opcode::S_BUFFER_LOAD_DWORD: {
        uint64_t addr = smem_addr(wave, inst);
        wave.sgpr[inst.dst.index] = mem_load_u32(addr);
        break;
    }
    case Opcode::S_BUFFER_LOAD_DWORDX2: {
        uint64_t addr = smem_addr(wave, inst);
        wave.sgpr[inst.dst.index]     = mem_load_u32(addr);
        wave.sgpr[inst.dst.index + 1] = mem_load_u32(addr + 4);
        break;
    }
    case Opcode::S_BUFFER_LOAD_DWORDX4: {
        uint64_t addr = smem_addr(wave, inst);
        for (int i = 0; i < 4; i++)
            wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        break;
    }
    case Opcode::S_BUFFER_LOAD_DWORDX8: {
        uint64_t addr = smem_addr(wave, inst);
        for (int i = 0; i < 8; i++)
            wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        break;
    }
    case Opcode::S_BUFFER_LOAD_DWORDX16: {
        uint64_t addr = smem_addr(wave, inst);
        for (int i = 0; i < 16; i++)
            wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        break;
    }
    case Opcode::S_AND_SAVEEXEC_B64: {
        uint64_t old_exec = wave.exec;
        uint64_t src = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, old_exec);
        wave.exec = old_exec & src;
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_SAVEEXEC_B64: {
        uint64_t old_exec = wave.exec;
        uint64_t src = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, old_exec);
        wave.exec = old_exec | src;
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_GETPC_B64: {
        // Returns address of next instruction into SGPR pair.
        // wave.pc is already advanced past this instruction, matching hardware.
        write_sdst64(wave, inst.dst, wave.pc);
        break;
    }
    case Opcode::S_SETPC_B64: {
        wave.pc = read_src_scalar64(wave, inst.src[0]);
        break;
    }
    case Opcode::S_SWAPPC_B64: {
        uint64_t target = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, wave.pc);
        wave.pc = target;
        break;
    }

    // -----------------------------------------------------------------------
    // Scalar memory
    // -----------------------------------------------------------------------
    case Opcode::S_LOAD_DWORD: {
        uint64_t addr = smem_addr(wave, inst);
        write_sdst(wave, inst.dst, mem_load_u32(addr));
        break;
    }
    case Opcode::S_LOAD_DWORDX2: {
        uint64_t addr = smem_addr(wave, inst);
        if (inst.dst.kind == Operand::Kind::SGPR) {
            for (int i = 0; i < 2; i++)
                if (inst.dst.index + i < NUM_SGPR) wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        } else {
            uint64_t v = ((uint64_t)mem_load_u32(addr + 4) << 32) | mem_load_u32(addr);
            write_sdst64(wave, inst.dst, v);
        }
        break;
    }
    case Opcode::S_LOAD_DWORDX4: {
        uint64_t addr = smem_addr(wave, inst);
        if (inst.dst.kind == Operand::Kind::SGPR) {
            for (int i = 0; i < 4; i++)
                if (inst.dst.index + i < NUM_SGPR) wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        }
        break;
    }
    case Opcode::S_LOAD_DWORDX8: {
        uint64_t addr = smem_addr(wave, inst);
        if (inst.dst.kind == Operand::Kind::SGPR) {
            for (int i = 0; i < 8; i++)
                if (inst.dst.index + i < NUM_SGPR) wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        }
        break;
    }
    case Opcode::S_LOAD_DWORDX16: {
        uint64_t addr = smem_addr(wave, inst);
        if (inst.dst.kind == Operand::Kind::SGPR) {
            for (int i = 0; i < 16; i++)
                if (inst.dst.index + i < NUM_SGPR) wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        }
        break;
    }
    case Opcode::S_MUL_F32: {
        uint32_t a_b = read_src_scalar(wave, inst.src[0]);
        uint32_t b_b = read_src_scalar(wave, inst.src[1]);
        float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
        float r = a * b;
        uint32_t rb; memcpy(&rb, &r, 4);
        write_sdst(wave, inst.dst, rb);
        break;
    }
    case Opcode::S_FMAMK_F32: {
        uint32_t a_b = read_src_scalar(wave, inst.src[0]);
        uint32_t b_b = read_src_scalar(wave, inst.src[1]);
        uint32_t k_b = read_src_scalar(wave, inst.src[2]);
        float a, b, k; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4); memcpy(&k, &k_b, 4);
        float r = fmaf(a, k, b);
        uint32_t rb; memcpy(&rb, &r, 4);
        write_sdst(wave, inst.dst, rb);
        break;
    }
    case Opcode::S_FMAAK_F32: {
        uint32_t a_b = read_src_scalar(wave, inst.src[0]);
        uint32_t b_b = read_src_scalar(wave, inst.src[1]);
        uint32_t k_b = read_src_scalar(wave, inst.src[2]);
        float a, b, k; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4); memcpy(&k, &k_b, 4);
        float r = fmaf(a, b, k);
        uint32_t rb; memcpy(&rb, &r, 4);
        write_sdst(wave, inst.dst, rb);
        break;
    }

    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
