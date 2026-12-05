#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"

namespace gcnsim::exec_detail {

bool exec_ds(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
    // -----------------------------------------------------------------------
    // DS (LDS) instruction execution
    // -----------------------------------------------------------------------
    case Opcode::DS_WRITE_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 <= wave.lds_size)
                memcpy(wave.lds_ptr + addr, &wave.vgpr[inst.src[1].index][lane], 4);
        }
        break;
    }
    case Opcode::DS_READ_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 <= wave.lds_size)
                memcpy(&wave.vgpr[inst.dst.index][lane], wave.lds_ptr + addr, 4);
        }
        break;
    }
    case Opcode::DS_READ_U16: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                uint16_t val = 0;
                memcpy(&val, wave.lds_ptr + addr, 2);
                wave.vgpr[inst.dst.index][lane] = (uint32_t)val;
            }
        }
        break;
    }
    case Opcode::DS_READ_I16: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                int16_t val = 0;
                memcpy(&val, wave.lds_ptr + addr, 2);
                wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)val;
            }
        }
        break;
    }
    case Opcode::DS_READ_U16_D16: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                uint16_t val = 0;
                memcpy(&val, wave.lds_ptr + addr, 2);
                wave.vgpr[inst.dst.index][lane] = (uint32_t)val;
            }
        }
        break;
    }
    case Opcode::DS_READ_U16_D16_HI: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                uint16_t val = 0;
                memcpy(&val, wave.lds_ptr + addr, 2);
                wave.vgpr[inst.dst.index][lane] = (uint32_t)val << 16;
            }
        }
        break;
    }
    case Opcode::DS_WRITE_B16: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                uint16_t val = (uint16_t)wave.vgpr[inst.src[1].index][lane];
                memcpy(wave.lds_ptr + addr, &val, 2);
            }
        }
        break;
    }
    case Opcode::DS_WRITE_B16_D16_HI: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 2 <= wave.lds_size) {
                uint16_t val = (uint16_t)(wave.vgpr[inst.src[1].index][lane] >> 16);
                memcpy(wave.lds_ptr + addr, &val, 2);
            }
        }
        break;
    }
    case Opcode::DS_READ_U8: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 1 <= wave.lds_size) {
                uint8_t val = *(wave.lds_ptr + addr);
                wave.vgpr[inst.dst.index][lane] = val;
            }
        }
        break;
    }
    case Opcode::DS_READ_I8: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 1 <= wave.lds_size) {
                int8_t val = (int8_t)*(wave.lds_ptr + addr);
                wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)val;
            }
        }
        break;
    }
    case Opcode::DS_WRITE_B8: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 1 <= wave.lds_size) {
                *(wave.lds_ptr + addr) = (uint8_t)wave.vgpr[inst.src[1].index][lane];
            }
        }
        break;
    }
    case Opcode::DS_WRITE_B64: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 <= wave.lds_size) {
                memcpy(wave.lds_ptr + addr,     &wave.vgpr[inst.src[1].index][lane], 4);
                memcpy(wave.lds_ptr + addr + 4, &wave.vgpr[inst.src[1].index + 1][lane], 4);
            }
        }
        break;
    }
    case Opcode::DS_READ_B64: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 <= wave.lds_size) {
                memcpy(&wave.vgpr[inst.dst.index][lane],     wave.lds_ptr + addr, 4);
                memcpy(&wave.vgpr[inst.dst.index + 1][lane], wave.lds_ptr + addr + 4, 4);
            }
        }
        break;
    }
    case Opcode::DS_WRITE2_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base = wave.vgpr[inst.src[0].index][lane];
            uint32_t a0 = base + inst.ds_offset0 * 4;
            uint32_t a1 = base + inst.ds_offset1 * 4;
            if (a0 + 4 <= wave.lds_size)
                memcpy(wave.lds_ptr + a0, &wave.vgpr[inst.src[1].index][lane], 4);
            if (a1 + 4 <= wave.lds_size)
                memcpy(wave.lds_ptr + a1, &wave.vgpr[inst.src[2].index][lane], 4);
        }
        break;
    }
    case Opcode::DS_READ2_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base = wave.vgpr[inst.src[0].index][lane];
            uint32_t a0 = base + inst.ds_offset0 * 4;
            uint32_t a1 = base + inst.ds_offset1 * 4;
            if (a0 + 4 <= wave.lds_size)
                memcpy(&wave.vgpr[inst.dst.index][lane],     wave.lds_ptr + a0, 4);
            if (a1 + 4 <= wave.lds_size)
                memcpy(&wave.vgpr[inst.dst.index + 1][lane], wave.lds_ptr + a1, 4);
        }
        break;
    }
    case Opcode::DS_ADD_U32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 <= wave.lds_size) {
                uint32_t old; memcpy(&old, wave.lds_ptr + addr, 4);
                uint32_t val = old + wave.vgpr[inst.src[1].index][lane];
                memcpy(wave.lds_ptr + addr, &val, 4);
            }
        }
        break;
    }
    case Opcode::DS_ADD_RTN_U32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 <= wave.lds_size) {
                uint32_t old; memcpy(&old, wave.lds_ptr + addr, 4);
                wave.vgpr[inst.dst.index][lane] = old;
                uint32_t val = old + wave.vgpr[inst.src[1].index][lane];
                memcpy(wave.lds_ptr + addr, &val, 4);
            }
        }
        break;
    }
    case Opcode::DS_BPERMUTE_B32: {
        // Reads vgpr[addr/4] from another lane into current lane's dst
        uint32_t tmp[WAVE_SIZE];
        uint32_t lmask = (wave.wave_size ? wave.wave_size : WAVE_SIZE) - 1;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t src_lane = ((wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0) >> 2) & lmask;
            tmp[lane] = wave.vgpr[inst.src[1].index][src_lane];
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane] = tmp[lane];
        }
        break;
    }
    case Opcode::DS_PERMUTE_B32: {
        // Writes current lane's src1 to dst lane indexed by src0/4
        uint32_t tmp[WAVE_SIZE] = {};
        uint32_t lmask = (wave.wave_size ? wave.wave_size : WAVE_SIZE) - 1;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t dst_lane = ((wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0) >> 2) & lmask;
            tmp[dst_lane] = wave.vgpr[inst.src[1].index][lane];
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane] = tmp[lane];
        }
        break;
    }
    case Opcode::DS_NOP:
        break;
    case Opcode::DS_SWIZZLE_B32: {
        uint16_t pattern = inst.ds_offset0;
        uint32_t tmp[WAVE_SIZE];
        for (int l = 0; l < WAVE_SIZE; l++) {
            tmp[l] = wave.vgpr[inst.src[0].index][l];
        }
        if (pattern & 0x8000) {
            // Quad-Permute Mode
            for (int lane = 0; lane < WAVE_SIZE; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                int quad_id = lane & ~3;
                int lane_in_quad = lane & 3;
                int src_offset = (pattern >> (2 * lane_in_quad)) & 3;
                int src_lane = quad_id + src_offset;
                wave.vgpr[inst.dst.index][lane] = tmp[src_lane];
            }
        } else {
            // Bitmask-Permute Mode
            uint8_t and_mask = pattern & 0x1F;
            uint8_t or_mask  = (pattern >> 5) & 0x1F;
            uint8_t xor_mask = (pattern >> 10) & 0x1F;
            for (int lane = 0; lane < WAVE_SIZE; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                int half_wave = lane & ~31;
                int lane5 = lane & 31;
                int target_lane5 = ((lane5 & and_mask) ^ xor_mask) | or_mask;
                int src_lane = half_wave + (target_lane5 & 31);
                wave.vgpr[inst.dst.index][lane] = tmp[src_lane];
            }
        }
        break;
    }
    // -----------------------------------------------------------------------
    // DS — atomic integer ops (u32)
    // -----------------------------------------------------------------------
    case Opcode::DS_SUB_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            *p -= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_INC_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t v = wave.vgpr[inst.src[1].index][lane];
            *p = (*p >= v) ? 0 : (*p + 1);
        }
        break;
    }
    case Opcode::DS_DEC_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t v = wave.vgpr[inst.src[1].index][lane];
            *p = ((*p == 0) || (*p > v)) ? v : (*p - 1);
        }
        break;
    }
    case Opcode::DS_MIN_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            int32_t* p = reinterpret_cast<int32_t*>(wave.lds_ptr + addr);
            int32_t v = (int32_t)wave.vgpr[inst.src[1].index][lane];
            if (v < *p) *p = v;
        }
        break;
    }
    case Opcode::DS_MAX_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            int32_t* p = reinterpret_cast<int32_t*>(wave.lds_ptr + addr);
            int32_t v = (int32_t)wave.vgpr[inst.src[1].index][lane];
            if (v > *p) *p = v;
        }
        break;
    }
    case Opcode::DS_MIN_RTN_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            int32_t* p = reinterpret_cast<int32_t*>(wave.lds_ptr + addr);
            int32_t v = (int32_t)wave.vgpr[inst.src[1].index][lane];
            wave.vgpr[inst.dst.index][lane] = (uint32_t)*p;
            if (v < *p) *p = v;
        }
        break;
    }
    case Opcode::DS_MAX_RTN_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            int32_t* p = reinterpret_cast<int32_t*>(wave.lds_ptr + addr);
            int32_t v = (int32_t)wave.vgpr[inst.src[1].index][lane];
            wave.vgpr[inst.dst.index][lane] = (uint32_t)*p;
            if (v > *p) *p = v;
        }
        break;
    }
    case Opcode::DS_AND_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            *p &= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_OR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            *p |= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_XOR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            *p ^= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_AND_RTN_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            wave.vgpr[inst.dst.index][lane] = *p;
            *p &= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_OR_RTN_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            wave.vgpr[inst.dst.index][lane] = *p;
            *p |= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_XOR_RTN_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            wave.vgpr[inst.dst.index][lane] = *p;
            *p ^= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_SUB_RTN_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            wave.vgpr[inst.dst.index][lane] = *p;
            *p -= wave.vgpr[inst.src[1].index][lane];
        }
        break;
    }
    case Opcode::DS_INC_RTN_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t v = wave.vgpr[inst.src[1].index][lane];
            wave.vgpr[inst.dst.index][lane] = *p;
            *p = (*p >= v) ? 0 : (*p + 1);
        }
        break;
    }
    case Opcode::DS_DEC_RTN_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t v = wave.vgpr[inst.src[1].index][lane];
            wave.vgpr[inst.dst.index][lane] = *p;
            *p = ((*p == 0) || (*p > v)) ? v : (*p - 1);
        }
        break;
    }
    case Opcode::DS_CMPST_B32: {
        // compare-and-store: if *p == data0, *p = data1 (no return)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t cmp = wave.vgpr[inst.src[1].index][lane];
            uint32_t val = wave.vgpr[inst.src[2].index][lane];
            if (*p == cmp) *p = val;
        }
        break;
    }
    case Opcode::DS_CMPST_RTN_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            uint32_t cmp = wave.vgpr[inst.src[1].index][lane];
            uint32_t val = wave.vgpr[inst.src[2].index][lane];
            wave.vgpr[inst.dst.index][lane] = *p;
            if (*p == cmp) *p = val;
        }
        break;
    }
    case Opcode::DS_MIN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            float cur, v; memcpy(&cur, p, 4); memcpy(&v, &wave.vgpr[inst.src[1].index][lane], 4);
            if (v < cur) memcpy(p, &v, 4);
        }
        break;
    }
    case Opcode::DS_MAX_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            float cur, v; memcpy(&cur, p, 4); memcpy(&v, &wave.vgpr[inst.src[1].index][lane], 4);
            if (v > cur) memcpy(p, &v, 4);
        }
        break;
    }
    case Opcode::DS_MIN_RTN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            float cur, v; memcpy(&cur, p, 4); memcpy(&v, &wave.vgpr[inst.src[1].index][lane], 4);
            wave.vgpr[inst.dst.index][lane] = *p;
            if (v < cur) memcpy(p, &v, 4);
        }
        break;
    }
    case Opcode::DS_MAX_RTN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 4 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            float cur, v; memcpy(&cur, p, 4); memcpy(&v, &wave.vgpr[inst.src[1].index][lane], 4);
            wave.vgpr[inst.dst.index][lane] = *p;
            if (v > cur) memcpy(p, &v, 4);
        }
        break;
    }
    // -----------------------------------------------------------------------
    // DS — 64-bit atomic ops (B64)
    // -----------------------------------------------------------------------
    case Opcode::DS_ADD_U64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t v = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                         ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            *p += v;
        }
        break;
    }
    case Opcode::DS_SUB_U64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t v = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                         ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            *p -= v;
        }
        break;
    }
    case Opcode::DS_AND_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t v = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                         ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            *p &= v;
        }
        break;
    }
    case Opcode::DS_OR_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t v = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                         ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            *p |= v;
        }
        break;
    }
    case Opcode::DS_XOR_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t v = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                         ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            *p ^= v;
        }
        break;
    }
    case Opcode::DS_WRITE2_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr0 = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0 * 8;
            uint32_t addr1 = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset1 * 8;
            if (addr0 + 8 > wave.lds_size || addr1 + 8 > wave.lds_size) continue;
            uint32_t* p0 = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr0);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr1);
            p0[0] = wave.vgpr[inst.src[1].index][lane];
            p0[1] = wave.vgpr[inst.src[1].index + 1][lane];
            p1[0] = wave.vgpr[inst.src[2].index][lane];
            p1[1] = wave.vgpr[inst.src[2].index + 1][lane];
        }
        break;
    }
    case Opcode::DS_READ2_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr0 = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0 * 8;
            uint32_t addr1 = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset1 * 8;
            if (addr0 + 8 > wave.lds_size || addr1 + 8 > wave.lds_size) continue;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(wave.lds_ptr + addr0);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(wave.lds_ptr + addr1);
            wave.vgpr[inst.dst.index][lane]     = p0[0];
            wave.vgpr[inst.dst.index + 1][lane] = p0[1];
            wave.vgpr[inst.dst.index + 2][lane] = p1[0];
            wave.vgpr[inst.dst.index + 3][lane] = p1[1];
        }
        break;
    }
    case Opcode::DS_CMPST_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t cmp = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            uint64_t val = (uint64_t)wave.vgpr[inst.src[2].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32);
            if (*p == cmp) *p = val;
        }
        break;
    }
    case Opcode::DS_CMPST_RTN_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 8 > wave.lds_size) continue;
            uint64_t* p = reinterpret_cast<uint64_t*>(wave.lds_ptr + addr);
            uint64_t cmp = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            uint64_t val = (uint64_t)wave.vgpr[inst.src[2].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(*p & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(*p >> 32);
            if (*p == cmp) *p = val;
        }
        break;
    }
    case Opcode::DS_WRITE_B128: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 16 > wave.lds_size) continue;
            uint32_t* p = reinterpret_cast<uint32_t*>(wave.lds_ptr + addr);
            p[0] = wave.vgpr[inst.src[1].index][lane];
            p[1] = wave.vgpr[inst.src[1].index + 1][lane];
            p[2] = wave.vgpr[inst.src[1].index + 2][lane];
            p[3] = wave.vgpr[inst.src[1].index + 3][lane];
        }
        break;
    }
    case Opcode::DS_READ_B128: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 16 > wave.lds_size) continue;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(wave.lds_ptr + addr);
            wave.vgpr[inst.dst.index][lane]     = p[0];
            wave.vgpr[inst.dst.index + 1][lane] = p[1];
            wave.vgpr[inst.dst.index + 2][lane] = p[2];
            wave.vgpr[inst.dst.index + 3][lane] = p[3];
        }
        break;
    }
    // -----------------------------------------------------------------------
    // Additional DS / Buffer / Global Ops
    // -----------------------------------------------------------------------
    case Opcode::DS_WRITE2ST64_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base = wave.vgpr[inst.src[0].index][lane];
            uint32_t a0 = base + inst.ds_offset0 * 64 * 4;
            uint32_t a1 = base + inst.ds_offset1 * 64 * 4;
            if (a0 + 4 <= wave.lds_size)
                memcpy(wave.lds_ptr + a0, &wave.vgpr[inst.src[1].index][lane], 4);
            if (a1 + 4 <= wave.lds_size)
                memcpy(wave.lds_ptr + a1, &wave.vgpr[inst.src[2].index][lane], 4);
        }
        break;
    }
    case Opcode::DS_READ2ST64_B32: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base = wave.vgpr[inst.src[0].index][lane];
            uint32_t a0 = base + inst.ds_offset0 * 64 * 4;
            uint32_t a1 = base + inst.ds_offset1 * 64 * 4;
            if (a0 + 4 <= wave.lds_size)
                memcpy(&wave.vgpr[inst.dst.index][lane], wave.lds_ptr + a0, 4);
            if (a1 + 4 <= wave.lds_size)
                memcpy(&wave.vgpr[inst.dst.index + 1][lane], wave.lds_ptr + a1, 4);
        }
        break;
    }
    case Opcode::DS_WRITE_B96: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 12 <= wave.lds_size) {
                for (int k = 0; k < 3; k++)
                    memcpy(wave.lds_ptr + addr + k * 4, &wave.vgpr[inst.src[1].index + k][lane], 4);
            }
        }
        break;
    }
    case Opcode::DS_READ_B96: {
        if (!wave.lds_ptr) break;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t addr = wave.vgpr[inst.src[0].index][lane] + inst.ds_offset0;
            if (addr + 12 <= wave.lds_size) {
                for (int k = 0; k < 3; k++)
                    memcpy(&wave.vgpr[inst.dst.index + k][lane], wave.lds_ptr + addr + k * 4, 4);
            }
        }
        break;
    }
    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
