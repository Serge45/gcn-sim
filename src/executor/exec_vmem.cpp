#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"

namespace gcnsim::exec_detail {

bool exec_vmem(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
    // -----------------------------------------------------------------------
    // Global/Flat memory
    // -----------------------------------------------------------------------
    case Opcode::GLOBAL_LOAD_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                // saddr mode: base from SGPR pair, vaddr = 32-bit offset
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                // "off" mode: vaddr is 64-bit pair
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            wave.vgpr[inst.dst.index][lane] = mem_load_u32(addr);
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            for (int k = 0; k < 4; k++)
                wave.vgpr[inst.dst.index + k][lane] = mem_load_u32(addr + k * 4);
        }
        break;
    }
    case Opcode::GLOBAL_STORE_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            uint32_t val = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, val);
        }
        break;
    }
    case Opcode::GLOBAL_STORE_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            for (int k = 0; k < 2; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::GLOBAL_STORE_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                int32_t  off  = (int32_t)wave.vgpr[inst.src[0].index][lane];
                addr = base + (int64_t)off + inst.flat_offset;
            } else {
                uint32_t lo = wave.vgpr[inst.src[0].index][lane];
                uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
                addr = ((uint64_t)hi << 32) | lo;
                addr += inst.flat_offset;
            }
            for (int k = 0; k < 4; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }

    // -----------------------------------------------------------------------
    // Global flat memory — additional widths and atomics
    // -----------------------------------------------------------------------
    case Opcode::GLOBAL_LOAD_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            for (int k = 0; k < 3; k++)
                wave.vgpr[inst.dst.index + k][lane] = mem_load_u32(addr + k * 4);
        }
        break;
    }
    case Opcode::GLOBAL_STORE_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            for (int k = 0; k < 3; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_ADD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old + wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_ADD_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint64_t old_bits = mem_load_u64(addr);
            double old_val;
            std::memcpy(&old_val, &old_bits, sizeof(old_val));

            uint64_t add_bits = ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32) | wave.vgpr[inst.src[2].index][lane];
            double add_val;
            std::memcpy(&add_val, &add_bits, sizeof(add_val));

            double new_val = old_val + add_val;
            uint64_t new_bits;
            std::memcpy(&new_bits, &new_val, sizeof(new_bits));
            mem_store_u64(addr, new_bits);

            if (inst.dst.kind == Operand::Kind::VGPR) {
                wave.vgpr[inst.dst.index][lane]     = (uint32_t)(old_bits & 0xFFFFFFFF);
                wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(old_bits >> 32);
            }
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_ADD_X2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint64_t old = mem_load_u64(addr);
            uint64_t add = ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32) | wave.vgpr[inst.src[2].index][lane];
            mem_store_u64(addr, old + add);
            if (inst.dst.kind == Operand::Kind::VGPR) {
                wave.vgpr[inst.dst.index][lane]     = (uint32_t)(old & 0xFFFFFFFF);
                wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(old >> 32);
            }
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_SUB: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old - wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_AND: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old & wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_OR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old | wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_XOR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old ^ wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_SWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_CMPSWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            uint32_t cmp = wave.vgpr[inst.src[2].index][lane];
            uint32_t val = wave.vgpr[inst.src[2].index + 1][lane];
            if (old == cmp) mem_store_u32(addr, val);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_SMIN: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            int32_t old = (int32_t)mem_load_u32(addr);
            int32_t v   = (int32_t)wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (uint32_t)(v < old ? v : old));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = (uint32_t)old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_UMIN: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            uint32_t v   = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, v < old ? v : old);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_SMAX: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            int32_t old = (int32_t)mem_load_u32(addr);
            int32_t v   = (int32_t)wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (uint32_t)(v > old ? v : old));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = (uint32_t)old;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_UMAX: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            uint32_t v   = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, v > old ? v : old);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    // Global loads — narrow widths
    case Opcode::GLOBAL_LOAD_UBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_SBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            int8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_USHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_SSHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            int16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    // Global stores — narrow widths
    case Opcode::GLOBAL_STORE_BYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint8_t v = (uint8_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 1);
        }
        break;
    }
    case Opcode::GLOBAL_STORE_SHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint16_t v = (uint16_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 2);
        }
        break;
    }
    // FLAT (seg=0) instructions — treat as global (host address in VGPR pair)
    case Opcode::FLAT_LOAD_UBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::FLAT_LOAD_SBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            int8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    case Opcode::FLAT_LOAD_USHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::FLAT_LOAD_SSHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            int16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    case Opcode::FLAT_LOAD_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            wave.vgpr[inst.dst.index][lane] = mem_load_u32(addr);
        }
        break;
    }
    case Opcode::FLAT_LOAD_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
        }
        break;
    }
    case Opcode::FLAT_LOAD_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            for (int k = 0; k < 3; k++)
                wave.vgpr[inst.dst.index + k][lane] = mem_load_u32(addr + k * 4);
        }
        break;
    }
    case Opcode::FLAT_LOAD_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            for (int k = 0; k < 4; k++)
                wave.vgpr[inst.dst.index + k][lane] = mem_load_u32(addr + k * 4);
        }
        break;
    }
    case Opcode::FLAT_STORE_BYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint8_t v = (uint8_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 1);
        }
        break;
    }
    case Opcode::FLAT_STORE_SHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint16_t v = (uint16_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 2);
        }
        break;
    }
    case Opcode::FLAT_STORE_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
        }
        break;
    }
    case Opcode::FLAT_STORE_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            mem_store_u32(addr,     wave.vgpr[inst.src[2].index][lane]);
            mem_store_u32(addr + 4, wave.vgpr[inst.src[2].index + 1][lane]);
        }
        break;
    }
    case Opcode::FLAT_STORE_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            for (int k = 0; k < 3; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::FLAT_STORE_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            for (int k = 0; k < 4; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_ADD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old + wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_SUB: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old - wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_AND: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old & wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_OR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old | wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_XOR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old ^ wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_SWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_CMPSWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            uint32_t cmp = wave.vgpr[inst.src[2].index][lane];
            uint32_t val = wave.vgpr[inst.src[2].index + 1][lane];
            if (old == cmp) mem_store_u32(addr, val);
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_INC: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            uint32_t max_val = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (old >= max_val) ? 0 : (old + 1));
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::FLAT_ATOMIC_DEC: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint32_t old = mem_load_u32(addr);
            uint32_t max_val = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, ((old == 0) || (old > max_val)) ? max_val : (old - 1));
            if (inst.dst.kind == Operand::Kind::VGPR) wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    // VINTRP — vector interpolation (graphics only, stub as no-op)
    case Opcode::V_INTERP_P1_F32:
    case Opcode::V_INTERP_P2_F32:
    case Opcode::V_INTERP_MOV_F32:
    case Opcode::V_INTERP_P1LL_F16:
    case Opcode::V_INTERP_P2_F16:
        // No-op: interpolation requires parameter memory not available in compute
        break;
    // -----------------------------------------------------------------------
    // MUBUF — buffer loads and stores
    // Address = SRD_base + voffset + soffset + imm_offset
    // -----------------------------------------------------------------------

    case Opcode::BUFFER_LOAD_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                if (!inst.mubuf_lds)
                    wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            uint32_t val = mem_load_u32(addr);
            if (inst.mubuf_lds && wave.lds_ptr) {
                // Direct-to-LDS: write to LDS at M0 + lane*4
                uint32_t lds_off = wave.m0 + lane * 4;
                if (lds_off + 4 <= wave.lds_size)
                    memcpy(wave.lds_ptr + lds_off, &val, 4);
            } else {
                wave.vgpr[inst.dst.index][lane] = val;
            }
        }
        break;
    }
    case Opcode::BUFFER_LOAD_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                if (!inst.mubuf_lds) {
                    wave.vgpr[inst.dst.index][lane]     = 0;
                    wave.vgpr[inst.dst.index + 1][lane] = 0;
                }
                continue;
            }
            uint64_t addr = ma.addr;
            if (inst.mubuf_lds && wave.lds_ptr) {
                uint32_t lds_off = wave.m0 + lane * 8;
                for (int k = 0; k < 2; k++) {
                    uint32_t val = mem_load_u32(addr + k * 4);
                    if (lds_off + k * 4 + 4 <= wave.lds_size)
                        memcpy(wave.lds_ptr + lds_off + k * 4, &val, 4);
                }
            } else {
                wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
                wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
            }
        }
        break;
    }
    case Opcode::BUFFER_LOAD_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                if (!inst.mubuf_lds) {
                    for (int k = 0; k < 4; k++)
                        wave.vgpr[inst.dst.index + k][lane] = 0;
                }
                continue;
            }
            uint64_t addr = ma.addr;
            if (inst.mubuf_lds && wave.lds_ptr) {
                uint32_t lds_off = wave.m0 + lane * 16;
                for (int k = 0; k < 4; k++) {
                    uint32_t val = mem_load_u32(addr + k * 4);
                    if (lds_off + k * 4 + 4 <= wave.lds_size)
                        memcpy(wave.lds_ptr + lds_off + k * 4, &val, 4);
                }
            } else {
                for (int k = 0; k < 4; k++)
                    wave.vgpr[inst.dst.index + k][lane] = mem_load_u32(addr + k * 4);
            }
        }
        break;
    }
    case Opcode::BUFFER_STORE_DWORD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
        }
        break;
    }
    case Opcode::BUFFER_STORE_DWORDX2: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            for (int k = 0; k < 2; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::BUFFER_STORE_DWORDX4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            for (int k = 0; k < 4; k++)
                mem_store_u32(addr + k * 4, wave.vgpr[inst.src[2].index + k][lane]);
        }
        break;
    }
    case Opcode::BUFFER_LOAD_UBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            uint8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::BUFFER_LOAD_SBYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            int8_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 1);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    case Opcode::BUFFER_LOAD_USHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            uint16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)v;
        }
        break;
    }
    case Opcode::BUFFER_LOAD_SSHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            int16_t v; memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)v;
        }
        break;
    }
    case Opcode::BUFFER_LOAD_SHORT_D16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                if (!inst.mubuf_lds)
                    wave.vgpr[inst.dst.index][lane] &= 0xFFFF0000u;
                continue;
            }
            uint16_t val = 0;
            memcpy(&val, reinterpret_cast<const void*>(ma.addr), 2);
            if (inst.mubuf_lds && wave.lds_ptr) {
                uint32_t lds_off = wave.m0 + lane * 2;
                if (lds_off + 2 <= wave.lds_size)
                    memcpy(wave.lds_ptr + lds_off, &val, 2);
            } else {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0xFFFF0000u) | (uint32_t)val;
            }
        }
        break;
    }
    case Opcode::BUFFER_LOAD_SHORT_D16_HI: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                if (!inst.mubuf_lds)
                    wave.vgpr[inst.dst.index][lane] &= 0x0000FFFFu;
                continue;
            }
            uint16_t val = 0;
            memcpy(&val, reinterpret_cast<const void*>(ma.addr), 2);
            if (inst.mubuf_lds && wave.lds_ptr) {
                uint32_t lds_off = wave.m0 + lane * 2;
                if (lds_off + 2 <= wave.lds_size)
                    memcpy(wave.lds_ptr + lds_off, &val, 2);
            } else {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)val << 16);
            }
        }
        break;
    }
    case Opcode::BUFFER_LOAD_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane]     = 0;
                wave.vgpr[inst.dst.index + 1][lane] = 0;
                wave.vgpr[inst.dst.index + 2][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
            wave.vgpr[inst.dst.index + 2][lane] = mem_load_u32(addr + 8);
        }
        break;
    }
    case Opcode::BUFFER_STORE_BYTE: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint8_t v = (uint8_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 1);
        }
        break;
    }
    case Opcode::BUFFER_STORE_SHORT: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint16_t v = (uint16_t)wave.vgpr[inst.src[2].index][lane];
            memcpy(reinterpret_cast<void*>(addr), &v, 2);
        }
        break;
    }
    case Opcode::BUFFER_STORE_DWORDX3: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr,     wave.vgpr[inst.src[2].index][lane]);
            mem_store_u32(addr + 4, wave.vgpr[inst.src[2].index + 1][lane]);
            mem_store_u32(addr + 8, wave.vgpr[inst.src[2].index + 2][lane]);
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_ADD: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old + wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_SUB: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old - wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_AND: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old & wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_OR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old | wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_XOR: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, old ^ wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_SMIN: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            int32_t old = (int32_t)mem_load_u32(addr);
            int32_t v   = (int32_t)wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (uint32_t)(v < old ? v : old));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = (uint32_t)old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_UMIN: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            uint32_t v   = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, v < old ? v : old);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_SMAX: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            int32_t old = (int32_t)mem_load_u32(addr);
            int32_t v   = (int32_t)wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (uint32_t)(v > old ? v : old));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = (uint32_t)old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_UMAX: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            uint32_t v   = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, v > old ? v : old);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_SWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_CMPSWAP: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old  = mem_load_u32(addr);
            uint32_t cmp  = wave.vgpr[inst.src[2].index][lane];
            uint32_t val  = wave.vgpr[inst.src[2].index + 1][lane];
            if (old == cmp) mem_store_u32(addr, val);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_INC: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            uint32_t max_val = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, (old >= max_val) ? 0 : (old + 1));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_DEC: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t old = mem_load_u32(addr);
            uint32_t max_val = wave.vgpr[inst.src[2].index][lane];
            mem_store_u32(addr, ((old == 0) || (old > max_val)) ? max_val : (old - 1));
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_ADD_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            uint32_t oldb = mem_load_u32(addr);
            float old, v; memcpy(&old, &oldb, 4); memcpy(&v, &wave.vgpr[inst.src[2].index][lane], 4);
            float nv = old + v; uint32_t nvb; memcpy(&nvb, &nv, 4);
            mem_store_u32(addr, nvb);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = oldb;
        }
        break;
    }
    // TBUFFER ops: treat same as MUBUF for format-less simulation
    case Opcode::TBUFFER_LOAD_FORMAT_X: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            wave.vgpr[inst.dst.index][lane] = mem_load_u32(addr);
        }
        break;
    }
    case Opcode::TBUFFER_LOAD_FORMAT_XY: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane]     = 0;
                wave.vgpr[inst.dst.index + 1][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
        }
        break;
    }
    case Opcode::TBUFFER_LOAD_FORMAT_XYZ: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                wave.vgpr[inst.dst.index][lane]     = 0;
                wave.vgpr[inst.dst.index + 1][lane] = 0;
                wave.vgpr[inst.dst.index + 2][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
            wave.vgpr[inst.dst.index + 2][lane] = mem_load_u32(addr + 8);
        }
        break;
    }
    case Opcode::TBUFFER_LOAD_FORMAT_XYZW: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) {
                for (int k = 0; k < 4; k++)
                    wave.vgpr[inst.dst.index + k][lane] = 0;
                continue;
            }
            uint64_t addr = ma.addr;
            wave.vgpr[inst.dst.index][lane]     = mem_load_u32(addr);
            wave.vgpr[inst.dst.index + 1][lane] = mem_load_u32(addr + 4);
            wave.vgpr[inst.dst.index + 2][lane] = mem_load_u32(addr + 8);
            wave.vgpr[inst.dst.index + 3][lane] = mem_load_u32(addr + 12);
        }
        break;
    }
    case Opcode::TBUFFER_STORE_FORMAT_X: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr, wave.vgpr[inst.src[2].index][lane]);
        }
        break;
    }
    case Opcode::TBUFFER_STORE_FORMAT_XY: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr,     wave.vgpr[inst.src[2].index][lane]);
            mem_store_u32(addr + 4, wave.vgpr[inst.src[2].index + 1][lane]);
        }
        break;
    }
    case Opcode::TBUFFER_STORE_FORMAT_XYZ: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr,     wave.vgpr[inst.src[2].index][lane]);
            mem_store_u32(addr + 4, wave.vgpr[inst.src[2].index + 1][lane]);
            mem_store_u32(addr + 8, wave.vgpr[inst.src[2].index + 2][lane]);
        }
        break;
    }
    case Opcode::TBUFFER_STORE_FORMAT_XYZW: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint64_t addr = ma.addr;
            mem_store_u32(addr,      wave.vgpr[inst.src[2].index][lane]);
            mem_store_u32(addr + 4,  wave.vgpr[inst.src[2].index + 1][lane]);
            mem_store_u32(addr + 8,  wave.vgpr[inst.src[2].index + 2][lane]);
            mem_store_u32(addr + 12, wave.vgpr[inst.src[2].index + 3][lane]);
        }
        break;
    }
    case Opcode::BUFFER_STORE_SHORT_D16_HI: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint16_t v = (uint16_t)(wave.vgpr[inst.src[2].index][lane] >> 16);
            memcpy(reinterpret_cast<void*>(ma.addr), &v, 2);
        }
        break;
    }
    case Opcode::BUFFER_ATOMIC_MAX_F32:
    case Opcode::BUFFER_ATOMIC_MIN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            auto ma = mubuf_addr(wave, inst, lane);
            if (ma.oob) continue;
            uint32_t oldb = mem_load_u32(ma.addr);
            float old, v; memcpy(&old, &oldb, 4); memcpy(&v, &wave.vgpr[inst.src[2].index][lane], 4);
            float nv = (inst.opcode == Opcode::BUFFER_ATOMIC_MAX_F32) ? std::fmax(old, v) : std::fmin(old, v);
            uint32_t nvb; memcpy(&nvb, &nv, 4);
            mem_store_u32(ma.addr, nvb);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = oldb;
        }
        break;
    }
    case Opcode::GLOBAL_LOAD_SHORT_D16:
    case Opcode::GLOBAL_LOAD_SHORT_D16_HI: {
        bool hi = (inst.opcode == Opcode::GLOBAL_LOAD_SHORT_D16_HI);
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint16_t v = 0;
            memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            if (hi) {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)v << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0xFFFF0000u) | (uint32_t)v;
            }
        }
        break;
    }
    case Opcode::GLOBAL_STORE_SHORT_D16_HI: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint16_t v = (uint16_t)(wave.vgpr[inst.src[2].index][lane] >> 16);
            memcpy(reinterpret_cast<void*>(addr), &v, 2);
        }
        break;
    }
    case Opcode::FLAT_LOAD_SHORT_D16:
    case Opcode::FLAT_LOAD_SHORT_D16_HI:
    case Opcode::SCRATCH_LOAD_SHORT_D16:
    case Opcode::SCRATCH_LOAD_SHORT_D16_HI: {
        bool hi = (inst.opcode == Opcode::FLAT_LOAD_SHORT_D16_HI ||
                   inst.opcode == Opcode::SCRATCH_LOAD_SHORT_D16_HI);
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint16_t v = 0;
            memcpy(&v, reinterpret_cast<const void*>(addr), 2);
            if (hi) {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)v << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0xFFFF0000u) | (uint32_t)v;
            }
        }
        break;
    }
    case Opcode::FLAT_STORE_SHORT_D16_HI:
    case Opcode::SCRATCH_STORE_SHORT_D16_HI: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr = flat_addr(wave, inst, lane);
            uint16_t v = (uint16_t)(wave.vgpr[inst.src[2].index][lane] >> 16);
            memcpy(reinterpret_cast<void*>(addr), &v, 2);
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_ADD_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t oldb = mem_load_u32(addr);
            float old, v; memcpy(&old, &oldb, 4); memcpy(&v, &wave.vgpr[inst.src[2].index][lane], 4);
            float nv = old + v; uint32_t nvb; memcpy(&nvb, &nv, 4);
            mem_store_u32(addr, nvb);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = oldb;
        }
        break;
    }
    case Opcode::GLOBAL_ATOMIC_INC:
    case Opcode::GLOBAL_ATOMIC_DEC: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t addr;
            if (inst.src[1].kind == Operand::Kind::SGPR) {
                uint64_t base = read_src_scalar64(wave, inst.src[1]);
                addr = base + (int64_t)(int32_t)wave.vgpr[inst.src[0].index][lane] + inst.flat_offset;
            } else {
                addr = ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
                addr += inst.flat_offset;
            }
            uint32_t old = mem_load_u32(addr);
            uint32_t max_val = wave.vgpr[inst.src[2].index][lane];
            uint32_t nv = (inst.opcode == Opcode::GLOBAL_ATOMIC_INC)
                          ? ((old >= max_val) ? 0 : (old + 1))
                          : (((old == 0) || (old > max_val)) ? max_val : (old - 1));
            mem_store_u32(addr, nv);
            if (inst.dst.kind == Operand::Kind::VGPR)
                wave.vgpr[inst.dst.index][lane] = old;
        }
        break;
    }

    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
