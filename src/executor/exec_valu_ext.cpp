#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"

namespace gcnsim::exec_detail {

bool exec_valu_ext(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
    // -----------------------------------------------------------------------
    // VOP3P — packed 16-bit ops
    // -----------------------------------------------------------------------
    case Opcode::V_PK_MUL_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            float ra = f16_to_f32(a & 0xFFFF) * f16_to_f32(b & 0xFFFF);
            float rb = f16_to_f32(a >> 16) * f16_to_f32(b >> 16);
            wave.vgpr[inst.dst.index][lane] = f32_to_f16(ra) | ((uint32_t)f32_to_f16(rb) << 16);
        }
        break;
    }
    case Opcode::V_PK_MIN_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            float a_lo = f16_to_f32(a & 0xFFFF), b_lo = f16_to_f32(b & 0xFFFF);
            float a_hi = f16_to_f32(a >> 16), b_hi = f16_to_f32(b >> 16);
            wave.vgpr[inst.dst.index][lane] = f32_to_f16(a_lo < b_lo ? a_lo : b_lo) |
                ((uint32_t)f32_to_f16(a_hi < b_hi ? a_hi : b_hi) << 16);
        }
        break;
    }
    case Opcode::V_PK_MAX_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            float a_lo = f16_to_f32(a & 0xFFFF), b_lo = f16_to_f32(b & 0xFFFF);
            float a_hi = f16_to_f32(a >> 16), b_hi = f16_to_f32(b >> 16);
            wave.vgpr[inst.dst.index][lane] = f32_to_f16(a_lo > b_lo ? a_lo : b_lo) |
                ((uint32_t)f32_to_f16(a_hi > b_hi ? a_hi : b_hi) << 16);
        }
        break;
    }
    case Opcode::V_PK_FMA_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            float ra = fmaf(f16_to_f32(a & 0xFFFF), f16_to_f32(b & 0xFFFF), f16_to_f32(c & 0xFFFF));
            float rb = fmaf(f16_to_f32(a >> 16), f16_to_f32(b >> 16), f16_to_f32(c >> 16));
            wave.vgpr[inst.dst.index][lane] = f32_to_f16(ra) | ((uint32_t)f32_to_f16(rb) << 16);
        }
        break;
    }
    case Opcode::V_PK_FMA_F32: {
        int sel0_lo = (inst.op_sel & 1) ? 1 : 0;
        int sel1_lo = (inst.op_sel & 2) ? 1 : 0;
        int sel2_lo = (inst.op_sel & 4) ? 1 : 0;
        int sel0_hi = (inst.op_sel_hi & 1) ? 1 : 0;
        int sel1_hi = (inst.op_sel_hi & 2) ? 1 : 0;
        int sel2_hi = (inst.op_sel_hi & 4) ? 1 : 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a0 = read_vsrc_elem(wave, inst.src[0], lane, sel0_lo);
            uint32_t b0 = read_vsrc_elem(wave, inst.src[1], lane, sel1_lo);
            uint32_t c0 = read_vsrc_elem(wave, inst.src[2], lane, sel2_lo);
            float fa0, fb0, fc0;
            memcpy(&fa0, &a0, 4); memcpy(&fb0, &b0, 4); memcpy(&fc0, &c0, 4);
            float r0 = fmaf(fa0, fb0, fc0);
            uint32_t r0b; memcpy(&r0b, &r0, 4);
            wave.vgpr[inst.dst.index][lane] = r0b;

            uint32_t a1 = read_vsrc_elem(wave, inst.src[0], lane, sel0_hi);
            uint32_t b1 = read_vsrc_elem(wave, inst.src[1], lane, sel1_hi);
            uint32_t c1 = read_vsrc_elem(wave, inst.src[2], lane, sel2_hi);
            float fa1, fb1, fc1;
            memcpy(&fa1, &a1, 4); memcpy(&fb1, &b1, 4); memcpy(&fc1, &c1, 4);
            float r1 = fmaf(fa1, fb1, fc1);
            uint32_t r1b; memcpy(&r1b, &r1, 4);
            wave.vgpr[inst.dst.index + 1][lane] = r1b;
        }
        break;
    }
    case Opcode::V_PK_MUL_F32: {
        int sel0_lo = (inst.op_sel & 1) ? 1 : 0;
        int sel1_lo = (inst.op_sel & 2) ? 1 : 0;
        int sel0_hi = (inst.op_sel_hi & 1) ? 1 : 0;
        int sel1_hi = (inst.op_sel_hi & 2) ? 1 : 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a0 = read_vsrc_elem(wave, inst.src[0], lane, sel0_lo);
            uint32_t b0 = read_vsrc_elem(wave, inst.src[1], lane, sel1_lo);
            float fa0, fb0; memcpy(&fa0, &a0, 4); memcpy(&fb0, &b0, 4);
            float r0 = fa0 * fb0;
            uint32_t r0b; memcpy(&r0b, &r0, 4);
            wave.vgpr[inst.dst.index][lane] = r0b;

            uint32_t a1 = read_vsrc_elem(wave, inst.src[0], lane, sel0_hi);
            uint32_t b1 = read_vsrc_elem(wave, inst.src[1], lane, sel1_hi);
            float fa1, fb1; memcpy(&fa1, &a1, 4); memcpy(&fb1, &b1, 4);
            float r1 = fa1 * fb1;
            uint32_t r1b; memcpy(&r1b, &r1, 4);
            wave.vgpr[inst.dst.index + 1][lane] = r1b;
        }
        break;
    }
    case Opcode::V_PK_ADD_F32: {
        int sel0_lo = (inst.op_sel & 1) ? 1 : 0;
        int sel1_lo = (inst.op_sel & 2) ? 1 : 0;
        int sel0_hi = (inst.op_sel_hi & 1) ? 1 : 0;
        int sel1_hi = (inst.op_sel_hi & 2) ? 1 : 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a0 = read_vsrc_elem(wave, inst.src[0], lane, sel0_lo);
            uint32_t b0 = read_vsrc_elem(wave, inst.src[1], lane, sel1_lo);
            float fa0, fb0; memcpy(&fa0, &a0, 4); memcpy(&fb0, &b0, 4);
            float r0 = fa0 + fb0;
            uint32_t r0b; memcpy(&r0b, &r0, 4);
            wave.vgpr[inst.dst.index][lane] = r0b;

            uint32_t a1 = read_vsrc_elem(wave, inst.src[0], lane, sel0_hi);
            uint32_t b1 = read_vsrc_elem(wave, inst.src[1], lane, sel1_hi);
            float fa1, fb1; memcpy(&fa1, &a1, 4); memcpy(&fb1, &b1, 4);
            float r1 = fa1 + fb1;
            uint32_t r1b; memcpy(&r1b, &r1, 4);
            wave.vgpr[inst.dst.index + 1][lane] = r1b;
        }
        break;
    }
    case Opcode::V_PK_ADD_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int16_t r_lo = (int16_t)(a & 0xFFFF) + (int16_t)(b & 0xFFFF);
            int16_t r_hi = (int16_t)(a >> 16) + (int16_t)(b >> 16);
            wave.vgpr[inst.dst.index][lane] = (uint16_t)r_lo | ((uint32_t)(uint16_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_SUB_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int16_t r_lo = (int16_t)(a & 0xFFFF) - (int16_t)(b & 0xFFFF);
            int16_t r_hi = (int16_t)(a >> 16) - (int16_t)(b >> 16);
            wave.vgpr[inst.dst.index][lane] = (uint16_t)r_lo | ((uint32_t)(uint16_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_LSHLREV_B16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane); // shift amount
            uint32_t b = read_vsrc(wave, inst.src[1], lane); // value
            uint16_t r_lo = (uint16_t)((b & 0xFFFF) << (a & 0xF));
            uint16_t r_hi = (uint16_t)((b >> 16) << ((a >> 16) & 0xF));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_LSHRREV_B16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((b & 0xFFFF) >> (a & 0xF));
            uint16_t r_hi = (uint16_t)((b >> 16) >> ((a >> 16) & 0xF));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_ASHRREV_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int16_t r_lo = (int16_t)(b & 0xFFFF) >> (a & 0xF);
            int16_t r_hi = (int16_t)(b >> 16) >> ((a >> 16) & 0xF);
            wave.vgpr[inst.dst.index][lane] = (uint16_t)r_lo | ((uint32_t)(uint16_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MAX_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int16_t a_lo = (int16_t)(a & 0xFFFF), b_lo = (int16_t)(b & 0xFFFF);
            int16_t a_hi = (int16_t)(a >> 16), b_hi = (int16_t)(b >> 16);
            uint16_t r_lo = (uint16_t)(a_lo > b_lo ? a_lo : b_lo);
            uint16_t r_hi = (uint16_t)(a_hi > b_hi ? a_hi : b_hi);
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MIN_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int16_t a_lo = (int16_t)(a & 0xFFFF), b_lo = (int16_t)(b & 0xFFFF);
            int16_t a_hi = (int16_t)(a >> 16), b_hi = (int16_t)(b >> 16);
            uint16_t r_lo = (uint16_t)(a_lo < b_lo ? a_lo : b_lo);
            uint16_t r_hi = (uint16_t)(a_hi < b_hi ? a_hi : b_hi);
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_ADD_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) + (b & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) + (b >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_SUB_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) - (b & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) - (b >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MAX_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) > (b & 0xFFFF) ? (a & 0xFFFF) : (b & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) > (b >> 16) ? (a >> 16) : (b >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MIN_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) < (b & 0xFFFF) ? (a & 0xFFFF) : (b & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) < (b >> 16) ? (a >> 16) : (b >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MAD_I16: {
        // dst = src0 * src1 + src2 (per 16-bit pair, signed)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            int16_t r_lo = (int16_t)(a & 0xFFFF) * (int16_t)(b & 0xFFFF) + (int16_t)(c & 0xFFFF);
            int16_t r_hi = (int16_t)(a >> 16) * (int16_t)(b >> 16) + (int16_t)(c >> 16);
            wave.vgpr[inst.dst.index][lane] = (uint16_t)r_lo | ((uint32_t)(uint16_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MAD_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) * (b & 0xFFFF) + (c & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) * (b >> 16) + (c >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_PK_MUL_LO_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t r_lo = (uint16_t)((a & 0xFFFF) * (b & 0xFFFF));
            uint16_t r_hi = (uint16_t)((a >> 16) * (b >> 16));
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_FMA_MIX_F32: {
        // v_fma_mix_f32 dst, src0, src1, src2
        // op_sel_hi[i]: 0 = src[i] is F32, 1 = src[i] is F16
        // op_sel[i]: when F16, 0 = low 16 bits, 1 = high 16 bits
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float vals[3];
            for (int i = 0; i < 3; i++) {
                uint32_t raw = read_vsrc(wave, inst.src[i], lane);
                bool is_f16 = (inst.op_sel_hi >> i) & 1;
                if (is_f16) {
                    bool hi = (inst.op_sel >> i) & 1;
                    uint16_t h = hi ? (uint16_t)(raw >> 16) : (uint16_t)(raw & 0xFFFF);
                    vals[i] = f16_to_f32(h);
                } else {
                    memcpy(&vals[i], &raw, 4);
                }
                bool n = (inst.neg >> i) & 1;
                if (n) vals[i] = -vals[i];
            }
            float r = fmaf(vals[0], vals[1], vals[2]);
            if (inst.clamp) r = fminf(fmaxf(r, 0.0f), 1.0f);
            uint32_t rb; memcpy(&rb, &r, 4);
            wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_FMA_MIXLO_F16:
    case Opcode::V_FMA_MIXHI_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float vals[3];
            for (int i = 0; i < 3; i++) {
                uint32_t raw = read_vsrc(wave, inst.src[i], lane);
                bool is_f16 = (inst.op_sel_hi >> i) & 1;
                if (is_f16) {
                    bool hi = (inst.op_sel >> i) & 1;
                    uint16_t h = hi ? (uint16_t)(raw >> 16) : (uint16_t)(raw & 0xFFFF);
                    vals[i] = f16_to_f32(h);
                } else {
                    memcpy(&vals[i], &raw, 4);
                }
                bool n = (inst.neg >> i) & 1;
                if (n) vals[i] = -vals[i];
            }
            float r = fmaf(vals[0], vals[1], vals[2]);
            if (inst.clamp) r = fminf(fmaxf(r, 0.0f), 1.0f);
            uint16_t f16r = f32_to_f16(r);
            uint32_t prev = wave.vgpr[inst.dst.index][lane];
            if (inst.opcode == Opcode::V_FMA_MIXLO_F16) {
                wave.vgpr[inst.dst.index][lane] = (prev & 0xFFFF0000) | f16r;
            } else {
                wave.vgpr[inst.dst.index][lane] = (prev & 0x0000FFFF) | ((uint32_t)f16r << 16);
            }
        }
        break;
    }
    case Opcode::V_DOT2_I32_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int32_t  c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            int32_t r = (int16_t)(a & 0xFFFF) * (int16_t)(b & 0xFFFF) +
                        (int16_t)(a >> 16)    * (int16_t)(b >> 16) + c;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
        }
        break;
    }
    case Opcode::V_DOT2_U32_U16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            uint32_t r = (a & 0xFFFF) * (b & 0xFFFF) + (a >> 16) * (b >> 16) + c;
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_DOT8_I32_I4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int32_t  c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            int32_t r = c;
            for (int k = 0; k < 8; k++) {
                int8_t av = (int8_t)(((a >> (k*4)) & 0xF) << 4) >> 4; // sign-extend 4->8
                int8_t bv = (int8_t)(((b >> (k*4)) & 0xF) << 4) >> 4;
                r += (int32_t)av * (int32_t)bv;
            }
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
        }
        break;
    }
    case Opcode::V_DOT8_U32_U4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            uint32_t r = c;
            for (int k = 0; k < 8; k++) {
                uint8_t av = (a >> (k*4)) & 0xF;
                uint8_t bv = (b >> (k*4)) & 0xF;
                r += (uint32_t)av * (uint32_t)bv;
            }
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    // -----------------------------------------------------------------------
    // VOP3P (packed 16-bit) — stubs
    // -----------------------------------------------------------------------
    case Opcode::V_PK_MOV_B32: {
        // Move 32-bit values into VGPR pair: dst[0] from src0, dst[1] from src1 with op_sel
        bool op_sel0 = (inst.op_sel & 1) != 0;
        bool op_sel1 = (inst.op_sel & 2) != 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t val0 = 0;
            if (inst.src[0].kind == Operand::Kind::VGPR) {
                val0 = wave.vgpr[inst.src[0].index + (op_sel0 ? 1 : 0)][lane];
            } else if (inst.src[0].kind == Operand::Kind::SGPR) {
                val0 = wave.sgpr[inst.src[0].index + (op_sel0 ? 1 : 0)];
            } else {
                val0 = read_vsrc(wave, inst.src[0], lane);
            }

            uint32_t val1 = 0;
            if (inst.src[1].kind == Operand::Kind::VGPR) {
                val1 = wave.vgpr[inst.src[1].index + (op_sel1 ? 1 : 0)][lane];
            } else if (inst.src[1].kind == Operand::Kind::SGPR) {
                val1 = wave.sgpr[inst.src[1].index + (op_sel1 ? 1 : 0)];
            } else {
                val1 = read_vsrc(wave, inst.src[1], lane);
            }

            wave.vgpr[inst.dst.index][lane]     = val0;
            wave.vgpr[inst.dst.index + 1][lane] = val1;
        }
        break;
    }
    case Opcode::V_PK_ADD_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            float a_lo = f16_to_f32((uint16_t)(a & 0xFFFF));
            float a_hi = f16_to_f32((uint16_t)(a >> 16));
            float b_lo = f16_to_f32((uint16_t)(b & 0xFFFF));
            float b_hi = f16_to_f32((uint16_t)(b >> 16));
            uint16_t r_lo = f32_to_f16(a_lo + b_lo);
            uint16_t r_hi = f32_to_f16(a_hi + b_hi);
            wave.vgpr[inst.dst.index][lane] = r_lo | ((uint32_t)r_hi << 16);
        }
        break;
    }
    case Opcode::V_DOT4_I32_I8: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            int32_t  c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            int32_t r = c;
            for (int k = 0; k < 4; k++) {
                int8_t  ai = (int8_t)((a >> (k * 8)) & 0xFF);
                int8_t  bi = (int8_t)((b >> (k * 8)) & 0xFF);
                r += (int32_t)ai * bi;
            }
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
        }
        break;
    }
    case Opcode::V_DOT4_U32_U8: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            uint32_t r = c;
            for (int k = 0; k < 4; k++) {
                r += ((a >> (k * 8)) & 0xFF) * ((b >> (k * 8)) & 0xFF);
            }
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_DOT2_F32_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c_bits = read_vsrc(wave, inst.src[2], lane);
            float c; memcpy(&c, &c_bits, 4);
            float a_lo = f16_to_f32((uint16_t)(a & 0xFFFF));
            float a_hi = f16_to_f32((uint16_t)(a >> 16));
            float b_lo = f16_to_f32((uint16_t)(b & 0xFFFF));
            float b_hi = f16_to_f32((uint16_t)(b >> 16));
            float r = a_lo * b_lo + a_hi * b_hi + c;
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }

    // -----------------------------------------------------------------------
    // VOP1 — F64 transcendentals and conversions
    // -----------------------------------------------------------------------
    case Opcode::V_CVT_F32_F64: {
        // Convert f64 src (VGPR pair) to f32 dst
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            float f = (float)d;
            uint32_t fb; memcpy(&fb, &f, 4);
            wave.vgpr[inst.dst.index][lane] = fb;
        }
        break;
    }
    case Opcode::V_CVT_F64_F32: {
        // Convert f32 src to f64 dst (VGPR pair)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t sb = read_vsrc(wave, inst.src[0], lane);
            float f; memcpy(&f, &sb, 4);
            double d = (double)f;
            uint64_t bits64; memcpy(&bits64, &d, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(bits64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(bits64 >> 32);
        }
        break;
    }
    case Opcode::V_CVT_F64_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t sb = read_vsrc(wave, inst.src[0], lane);
            double d = (double)(int32_t)sb;
            uint64_t bits64; memcpy(&bits64, &d, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(bits64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(bits64 >> 32);
        }
        break;
    }
    case Opcode::V_CVT_F64_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t sb = read_vsrc(wave, inst.src[0], lane);
            double d = (double)sb;
            uint64_t bits64; memcpy(&bits64, &d, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(bits64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(bits64 >> 32);
        }
        break;
    }
    case Opcode::V_CVT_I32_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)d;
        }
        break;
    }
    case Opcode::V_CVT_U32_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(uint64_t)d;
        }
        break;
    }
    case Opcode::V_RCP_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = 1.0 / d;
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_RSQ_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = 1.0 / sqrt(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_SQRT_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = sqrt(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_FREXP_MANT_F32: {
        // Returns mantissa portion: src = m * 2^e, result = m in [-1,-0.5) U [0.5,1)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t sb = read_vsrc(wave, inst.src[0], lane);
            float f; memcpy(&f, &sb, 4);
            int exp;
            float m = frexpf(f, &exp);
            uint32_t rb; memcpy(&rb, &m, 4);
            wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_FREXP_EXP_I32_F32: {
        // Returns exponent: src = m * 2^e, result = e as int32
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t sb = read_vsrc(wave, inst.src[0], lane);
            float f; memcpy(&f, &sb, 4);
            int exp;
            frexpf(f, &exp);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)exp;
        }
        break;
    }
    case Opcode::V_FREXP_MANT_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            int exp;
            double m = frexp(d, &exp);
            uint64_t rb; memcpy(&rb, &m, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_FREXP_EXP_I32_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            int exp;
            frexp(d, &exp);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)exp;
        }
        break;
    }
    case Opcode::V_FRACT_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = d - floor(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_TRUNC_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = trunc(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_CEIL_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = ceil(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_FLOOR_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = floor(d);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_RNDNE_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            double r = rint(d); // rounds to nearest even
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_MOVRELD_B32: {
        // VGPR[dst + M0] = VGPR[src]; only for active lanes
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t val = read_vsrc(wave, inst.src[0], lane);
            uint32_t idx = inst.dst.index + wave.m0;
            if (idx < NUM_VGPR) wave.vgpr[idx][lane] = val;
        }
        break;
    }
    case Opcode::V_MOVRELS_B32: {
        // VGPR[dst] = VGPR[src + M0]; only for active lanes
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t idx = inst.src[0].index + wave.m0;
            uint32_t val = (idx < NUM_VGPR) ? wave.vgpr[idx][lane] : 0;
            wave.vgpr[inst.dst.index][lane] = val;
        }
        break;
    }
    // -----------------------------------------------------------------------
    // VOPC — f64 comparisons
    // -----------------------------------------------------------------------
    case Opcode::V_CMP_LT_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a < b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_EQ_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a == b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LE_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a <= b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GT_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a > b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LG_F64: {
        // unordered not-equal (a != b, no NaN check)
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a != b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GE_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (a >= b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NEQ_F64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64 = (uint64_t)a_lo | ((uint64_t)a_hi << 32);
            uint64_t b64 = (uint64_t)b_lo | ((uint64_t)b_hi << 32);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            if (!(a == b)) mask |= (1ULL << lane); // ordered not-equal
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    // (V_CMP_LE_I64, V_CMP_GT_I64, V_CMP_LE_U64, V_CMP_GT_U64 unified above)
    // -----------------------------------------------------------------------
    // VOP3A — additional f64 ops
    // -----------------------------------------------------------------------
    case Opcode::V_DIV_FIXUP_F64: {
        // Fixup result of double division: computes correct sign/NaN
        // Simplified: just pass through src2 (the approximate quotient)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane]     = wave.vgpr[inst.src[2].index][lane];
            wave.vgpr[inst.dst.index + 1][lane] = wave.vgpr[inst.src[2].index + 1][lane];
        }
        break;
    }
    case Opcode::V_LDEXP_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            int32_t exp = (int32_t)read_vsrc(wave, inst.src[1], lane);
            write_vdst_f32_mod(wave, inst, lane, std::ldexp(a, exp));
        }
        break;
    }
    case Opcode::V_MBCNT_LO_U32_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t mask_lo = read_vsrc(wave, inst.src[0], lane);
            uint32_t acc     = read_vsrc(wave, inst.src[1], lane);
            uint32_t lane_mask = (lane < 32) ? ((1U << lane) - 1U) : 0xFFFFFFFFU;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)__builtin_popcount(mask_lo & lane_mask) + acc;
        }
        break;
    }
    case Opcode::V_MBCNT_HI_U32_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t mask_hi = read_vsrc(wave, inst.src[0], lane);
            uint32_t acc     = read_vsrc(wave, inst.src[1], lane);
            uint32_t lane_mask = (lane < 32) ? 0U : ((1U << (lane - 32)) - 1U);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)__builtin_popcount(mask_hi & lane_mask) + acc;
        }
        break;
    }
    case Opcode::V_LDEXP_F64: {
        // dst = src0 * 2^src1 (src1 is int32)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint64_t bits64 = (uint64_t)lo | ((uint64_t)hi << 32);
            double d; memcpy(&d, &bits64, 8);
            int32_t exp = (int32_t)read_vsrc(wave, inst.src[1], lane);
            double r = ldexp(d, exp);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_MAD_U64_U32: {
        // 64-bit multiply-add: dst[63:0] = src0 * src1 + src2[63:0]
        // dst  = VGPR pair [dst, dst+1]
        // dst2 = SGPR pair (carry/overflow, not precisely defined — set to 0)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = (uint64_t)read_vsrc(wave, inst.src[0], lane);
            uint64_t b = (uint64_t)read_vsrc(wave, inst.src[1], lane);
            // src2 is a 64-bit VGPR pair
            uint64_t c = (uint64_t)read_vsrc(wave, inst.src[2], lane) |
                         ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32);
            uint64_t r = a * b + c;
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r >> 32);
        }
        // dst2 (carry) = 0 for the general case
        if (inst.dst2.kind == Operand::Kind::SGPR) {
            wave.sgpr[inst.dst2.index]     = 0;
            wave.sgpr[inst.dst2.index + 1] = 0;
        }
        break;
    }
    case Opcode::V_MAD_I64_I32: {
        // Signed 64-bit multiply-add
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int64_t a = (int64_t)(int32_t)read_vsrc(wave, inst.src[0], lane);
            int64_t b = (int64_t)(int32_t)read_vsrc(wave, inst.src[1], lane);
            uint64_t c = (uint64_t)read_vsrc(wave, inst.src[2], lane) |
                         ((uint64_t)wave.vgpr[inst.src[2].index + 1][lane] << 32);
            int64_t r = a * b + (int64_t)c;
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)((uint64_t)r & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)((uint64_t)r >> 32);
        }
        if (inst.dst2.kind == Operand::Kind::SGPR) {
            wave.sgpr[inst.dst2.index]     = 0;
            wave.sgpr[inst.dst2.index + 1] = 0;
        }
        break;
    }
    case Opcode::V_DIV_FMAS_F32: {
        // Simplified: same as fma(src0,src1,src2)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            uint32_t cb = read_vsrc(wave, inst.src[2], lane);
            float a, b, c; memcpy(&a, &ab, 4); memcpy(&b, &bb, 4); memcpy(&c, &cb, 4);
            float r = fmaf(a, b, c);
            uint32_t rb; memcpy(&rb, &r, 4);
            wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_DIV_SCALE_F32: {
        uint64_t scale_mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &ab, 4);
            // Normal finite range needs no 2^32 rescaling; pass src0 through
            wave.vgpr[inst.dst.index][lane] = ab;
            (void)a;
        }
        write_lane_mask(wave, inst.dst2, scale_mask);
        break;
    }
    case Opcode::V_DIV_FIXUP_F32: {
        // dst = fixup(quotient=src0, denom=src1, numer=src2)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t qb = read_vsrc(wave, inst.src[0], lane);
            uint32_t db = read_vsrc(wave, inst.src[1], lane);
            uint32_t nb = read_vsrc(wave, inst.src[2], lane);
            float q, d, n;
            memcpy(&q, &qb, 4); memcpy(&d, &db, 4); memcpy(&n, &nb, 4);
            float res = (d == 0.0f || std::isnan(n) || std::isnan(d) ||
                         std::isinf(n) || std::isinf(d) || !std::isfinite(q))
                            ? (n / d)
                            : q;
            uint32_t rb; memcpy(&rb, &res, 4);
            wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }

    // -----------------------------------------------------------------------
    // Additional Vector ALU & GFX12 Ops
    // -----------------------------------------------------------------------
    case Opcode::V_READLANE_B32: {
        uint32_t lmask = (wave.wave_size ? wave.wave_size : WAVE_SIZE) - 1;
        uint32_t lane = read_src_scalar(wave, inst.src[1]) & lmask;
        uint32_t val = read_vsrc(wave, inst.src[0], (int)lane);
        write_sdst(wave, inst.dst, val);
        break;
    }
    case Opcode::V_WRITELANE_B32: {
        uint32_t lmask = (wave.wave_size ? wave.wave_size : WAVE_SIZE) - 1;
        uint32_t val = read_src_scalar(wave, inst.src[0]);
        uint32_t lane = read_src_scalar(wave, inst.src[1]) & lmask;
        if (inst.dst.kind == Operand::Kind::VGPR && inst.dst.index < NUM_VGPR) {
            wave.vgpr[inst.dst.index][lane] = val;
        }
        break;
    }
    case Opcode::V_PERMLANE16_VAR_B32: {
        uint32_t s0_vals[WAVE_SIZE];
        for (int l = 0; l < WAVE_SIZE; l++) {
            s0_vals[l] = read_vsrc(wave, inst.src[0], l);
        }
        for (int row = 0; row < 4; row++) {
            for (int i = 0; i < 16; i++) {
                int lane = row * 16 + i;
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t sel = read_vsrc(wave, inst.src[1], lane) & 0xF;
                int src_lane = row * 16 + (int)sel;
                wave.vgpr[inst.dst.index][lane] = s0_vals[src_lane];
            }
        }
        break;
    }
    case Opcode::V_PERMLANEX16_VAR_B32: {
        uint32_t s0_vals[WAVE_SIZE];
        for (int l = 0; l < WAVE_SIZE; l++) {
            s0_vals[l] = read_vsrc(wave, inst.src[0], l);
        }
        for (int row = 0; row < 4; row++) {
            int altrow = row ^ 1;
            for (int i = 0; i < 16; i++) {
                int lane = row * 16 + i;
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t sel = read_vsrc(wave, inst.src[1], lane) & 0xF;
                int src_lane = altrow * 16 + (int)sel;
                wave.vgpr[inst.dst.index][lane] = s0_vals[src_lane];
            }
        }
        break;
    }
    case Opcode::V_SUB_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(a - b);
        }
        break;
    }
    case Opcode::V_MAD_I32_I24: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = ((int32_t)read_vsrc(wave, inst.src[0], lane) << 8) >> 8;
            int32_t b = ((int32_t)read_vsrc(wave, inst.src[1], lane) << 8) >> 8;
            int32_t c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(a * b + c);
        }
        break;
    }
    case Opcode::V_MAD_U32_U24: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane) & 0xFFFFFFu;
            uint32_t b = read_vsrc(wave, inst.src[1], lane) & 0xFFFFFFu;
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = a * b + c;
        }
        break;
    }
    case Opcode::V_MUL_LEGACY_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            float r = (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
            write_vdst_f32_mod(wave, inst, lane, r);
        }
        break;
    }
    case Opcode::V_FMA_LEGACY_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            float c = read_vsrc_f32_mod(wave, inst, 2, lane);
            float r = (a == 0.0f || b == 0.0f) ? c : fmaf(a, b, c);
            write_vdst_f32_mod(wave, inst, lane, r);
        }
        break;
    }
    case Opcode::V_FMAMK_F32: {
        // dst = src0 * K + src1 (K in src[2], src1 in src[1])
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float s0 = read_vsrc_f32_mod(wave, inst, 0, lane);
            float s1 = read_vsrc_f32_mod(wave, inst, 1, lane);
            float k  = read_vsrc_f32_mod(wave, inst, 2, lane);
            write_vdst_f32_mod(wave, inst, lane, fmaf(s0, k, s1));
        }
        break;
    }
    case Opcode::V_FMAAK_F32: {
        // dst = src0 * src1 + K (K in src[2])
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float s0 = read_vsrc_f32_mod(wave, inst, 0, lane);
            float s1 = read_vsrc_f32_mod(wave, inst, 1, lane);
            float k  = read_vsrc_f32_mod(wave, inst, 2, lane);
            write_vdst_f32_mod(wave, inst, lane, fmaf(s0, s1, k));
        }
        break;
    }
    case Opcode::V_DOT2C_F32_F16:
    case Opcode::V_DOT2ACC_F32_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t cb = wave.vgpr[inst.dst.index][lane];
            float c; memcpy(&c, &cb, 4);
            float r = f16_to_f32((uint16_t)(a & 0xFFFF)) * f16_to_f32((uint16_t)(b & 0xFFFF)) +
                      f16_to_f32((uint16_t)(a >> 16))    * f16_to_f32((uint16_t)(b >> 16)) + c;
            uint32_t rb; memcpy(&rb, &r, 4);
            wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_CVT_PK_U16_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = std::min(read_vsrc(wave, inst.src[0], lane), 0xFFFFu);
            uint32_t b = std::min(read_vsrc(wave, inst.src[1], lane), 0xFFFFu);
            wave.vgpr[inst.dst.index][lane] = (a & 0xFFFFu) | (b << 16);
        }
        break;
    }
    case Opcode::V_CVT_PK_I16_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = std::clamp((int32_t)read_vsrc(wave, inst.src[0], lane), -32768, 32767);
            int32_t b = std::clamp((int32_t)read_vsrc(wave, inst.src[1], lane), -32768, 32767);
            wave.vgpr[inst.dst.index][lane] = ((uint32_t)(uint16_t)a) | ((uint32_t)(uint16_t)b << 16);
        }
        break;
    }
    case Opcode::V_ADD_F16:
    case Opcode::V_SUB_F16:
    case Opcode::V_SUBREV_F16:
    case Opcode::V_MUL_F16:
    case Opcode::V_MIN_F16:
    case Opcode::V_MAX_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw0 = read_vsrc_ex(wave, inst, 0, lane);
            uint32_t raw1 = read_vsrc_ex(wave, inst, 1, lane);
            uint16_t h0 = (inst.op_sel & 1) ? (uint16_t)(raw0 >> 16) : (uint16_t)(raw0 & 0xFFFF);
            uint16_t h1 = (inst.op_sel & 2) ? (uint16_t)(raw1 >> 16) : (uint16_t)(raw1 & 0xFFFF);
            float a = apply_src_mod_f32(f16_to_f32(h0), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float b = apply_src_mod_f32(f16_to_f32(h1), (inst.neg & 2) != 0, (inst.abs_ & 2) != 0);
            float r = 0.0f;
            switch (inst.opcode) {
                case Opcode::V_ADD_F16:    r = a + b; break;
                case Opcode::V_SUB_F16:    r = a - b; break;
                case Opcode::V_SUBREV_F16: r = b - a; break;
                case Opcode::V_MUL_F16:    r = a * b; break;
                case Opcode::V_MIN_F16:    r = std::fmin(a, b); break;
                case Opcode::V_MAX_F16:    r = std::fmax(a, b); break;
                default: break;
            }
            r = apply_dst_mod_f32(r, inst.clamp != 0, inst.omod);
            uint16_t hr = f32_to_f16(r);
            if (inst.op_sel & 8) {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)hr << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = hr;
            }
        }
        break;
    }
    case Opcode::V_FMAC_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw0 = read_vsrc_ex(wave, inst, 0, lane);
            uint32_t raw1 = read_vsrc_ex(wave, inst, 1, lane);
            uint32_t raw2 = wave.vgpr[inst.dst.index][lane];
            uint16_t h0 = (inst.op_sel & 1) ? (uint16_t)(raw0 >> 16) : (uint16_t)(raw0 & 0xFFFF);
            uint16_t h1 = (inst.op_sel & 2) ? (uint16_t)(raw1 >> 16) : (uint16_t)(raw1 & 0xFFFF);
            uint16_t h2 = (inst.op_sel & 8) ? (uint16_t)(raw2 >> 16) : (uint16_t)(raw2 & 0xFFFF);
            float a = apply_src_mod_f32(f16_to_f32(h0), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float b = apply_src_mod_f32(f16_to_f32(h1), (inst.neg & 2) != 0, (inst.abs_ & 2) != 0);
            float c = f16_to_f32(h2);
            float r = apply_dst_mod_f32(fmaf(a, b, c), inst.clamp != 0, inst.omod);
            uint16_t hr = f32_to_f16(r);
            if (inst.op_sel & 8) {
                wave.vgpr[inst.dst.index][lane] = (raw2 & 0x0000FFFFu) | ((uint32_t)hr << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = hr;
            }
        }
        break;
    }
    case Opcode::V_FMA_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t raw1 = read_vsrc(wave, inst.src[1], lane);
            uint32_t raw2 = read_vsrc(wave, inst.src[2], lane);
            uint16_t h0 = (inst.op_sel & 1) ? (uint16_t)(raw0 >> 16) : (uint16_t)(raw0 & 0xFFFF);
            uint16_t h1 = (inst.op_sel & 2) ? (uint16_t)(raw1 >> 16) : (uint16_t)(raw1 & 0xFFFF);
            uint16_t h2 = (inst.op_sel & 4) ? (uint16_t)(raw2 >> 16) : (uint16_t)(raw2 & 0xFFFF);
            float a = apply_src_mod_f32(f16_to_f32(h0), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float b = apply_src_mod_f32(f16_to_f32(h1), (inst.neg & 2) != 0, (inst.abs_ & 2) != 0);
            float c = apply_src_mod_f32(f16_to_f32(h2), (inst.neg & 4) != 0, (inst.abs_ & 4) != 0);
            float r = apply_dst_mod_f32(fmaf(a, b, c), inst.clamp != 0, inst.omod);
            uint16_t hr = f32_to_f16(r);
            if (inst.op_sel & 8) {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)hr << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = hr;
            }
        }
        break;
    }
    case Opcode::V_LDEXP_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint16_t h0 = (uint16_t)(read_vsrc(wave, inst.src[0], lane) & 0xFFFF);
            int16_t exp = (int16_t)(read_vsrc(wave, inst.src[1], lane) & 0xFFFF);
            float a = apply_src_mod_f32(f16_to_f32(h0), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float r = std::ldexp(a, (int)exp);
            wave.vgpr[inst.dst.index][lane] = f32_to_f16(r);
        }
        break;
    }
    case Opcode::V_CMP_LT_F16:
    case Opcode::V_CMP_EQ_F16:
    case Opcode::V_CMP_LE_F16:
    case Opcode::V_CMP_GT_F16:
    case Opcode::V_CMP_LG_F16:
    case Opcode::V_CMP_GE_F16:
    case Opcode::V_CMP_NEQ_F16: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t raw1 = read_vsrc(wave, inst.src[1], lane);
            uint16_t h0 = (inst.op_sel & 1) ? (uint16_t)(raw0 >> 16) : (uint16_t)(raw0 & 0xFFFF);
            uint16_t h1 = (inst.op_sel & 2) ? (uint16_t)(raw1 >> 16) : (uint16_t)(raw1 & 0xFFFF);
            float a = apply_src_mod_f32(f16_to_f32(h0), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float b = apply_src_mod_f32(f16_to_f32(h1), (inst.neg & 2) != 0, (inst.abs_ & 2) != 0);
            bool cond = false;
            switch (inst.opcode) {
                case Opcode::V_CMP_LT_F16:  cond = (a < b); break;
                case Opcode::V_CMP_EQ_F16:  cond = (a == b); break;
                case Opcode::V_CMP_LE_F16:  cond = (a <= b); break;
                case Opcode::V_CMP_GT_F16:  cond = (a > b); break;
                case Opcode::V_CMP_LG_F16:  cond = (a < b || a > b); break;
                case Opcode::V_CMP_GE_F16:  cond = (a >= b); break;
                case Opcode::V_CMP_NEQ_F16: cond = !(a == b); break;
                default: break;
            }
            if (cond) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LT_I16:
    case Opcode::V_CMP_EQ_I16:
    case Opcode::V_CMP_LE_I16:
    case Opcode::V_CMP_GT_I16:
    case Opcode::V_CMP_NE_I16:
    case Opcode::V_CMP_GE_I16:
    case Opcode::V_CMP_LT_U16:
    case Opcode::V_CMP_EQ_U16:
    case Opcode::V_CMP_LE_U16:
    case Opcode::V_CMP_GT_U16:
    case Opcode::V_CMP_NE_U16:
    case Opcode::V_CMP_GE_U16: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t raw1 = read_vsrc(wave, inst.src[1], lane);
            uint16_t u0 = (inst.op_sel & 1) ? (uint16_t)(raw0 >> 16) : (uint16_t)(raw0 & 0xFFFF);
            uint16_t u1 = (inst.op_sel & 2) ? (uint16_t)(raw1 >> 16) : (uint16_t)(raw1 & 0xFFFF);
            int16_t i0 = (int16_t)u0;
            int16_t i1 = (int16_t)u1;
            bool cond = false;
            switch (inst.opcode) {
                case Opcode::V_CMP_LT_I16: cond = (i0 < i1); break;
                case Opcode::V_CMP_EQ_I16: cond = (i0 == i1); break;
                case Opcode::V_CMP_LE_I16: cond = (i0 <= i1); break;
                case Opcode::V_CMP_GT_I16: cond = (i0 > i1); break;
                case Opcode::V_CMP_NE_I16: cond = (i0 != i1); break;
                case Opcode::V_CMP_GE_I16: cond = (i0 >= i1); break;
                case Opcode::V_CMP_LT_U16: cond = (u0 < u1); break;
                case Opcode::V_CMP_EQ_U16: cond = (u0 == u1); break;
                case Opcode::V_CMP_LE_U16: cond = (u0 <= u1); break;
                case Opcode::V_CMP_GT_U16: cond = (u0 > u1); break;
                case Opcode::V_CMP_NE_U16: cond = (u0 != u1); break;
                case Opcode::V_CMP_GE_U16: cond = (u0 >= u1); break;
                default: break;
            }
            if (cond) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_F_F32: {
        write_lane_mask(wave, inst.dst, 0);
        break;
    }
    case Opcode::V_CMP_TRU_F32: {
        uint64_t mask = wave.exec;
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_O_F32:
    case Opcode::V_CMP_U_F32:
    case Opcode::V_CMP_NLE_F32:
    case Opcode::V_CMP_NGT_F32:
    case Opcode::V_CMP_NLG_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            bool cond = false;
            switch (inst.opcode) {
                case Opcode::V_CMP_O_F32:   cond = !std::isnan(a) && !std::isnan(b); break;
                case Opcode::V_CMP_U_F32:   cond = std::isnan(a) || std::isnan(b); break;
                case Opcode::V_CMP_NLE_F32: cond = !(a <= b); break;
                case Opcode::V_CMP_NGT_F32: cond = !(a > b); break;
                case Opcode::V_CMP_NLG_F32: cond = !(a < b || a > b); break;
                default: break;
            }
            if (cond) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_CLASS_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            uint32_t ab; memcpy(&ab, &a, 4);
            uint32_t cls = read_vsrc(wave, inst.src[1], lane);
            bool sign = (ab >> 31) != 0;
            uint32_t exp = (ab >> 23) & 0xFF;
            uint32_t mant = ab & 0x7FFFFF;
            bool match = false;
            if (exp == 0xFF && mant != 0) {
                bool is_qnan = (mant & 0x400000) != 0;
                if (!is_qnan && (cls & (1u << 0))) match = true; // sNaN
                if (is_qnan  && (cls & (1u << 1))) match = true; // qNaN
            } else if (exp == 0xFF && mant == 0) {
                if (sign  && (cls & (1u << 2))) match = true; // -inf
                if (!sign && (cls & (1u << 9))) match = true; // +inf
            } else if (exp == 0 && mant == 0) {
                if (sign  && (cls & (1u << 5))) match = true; // -0
                if (!sign && (cls & (1u << 6))) match = true; // +0
            } else if (exp == 0 && mant != 0) {
                if (sign  && (cls & (1u << 4))) match = true; // -denorm
                if (!sign && (cls & (1u << 7))) match = true; // +denorm
            } else {
                if (sign  && (cls & (1u << 3))) match = true; // -norm
                if (!sign && (cls & (1u << 8))) match = true; // +norm
            }
            if (match) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    // V_CMPX_* (write comparison mask directly to EXEC, and to dst if SGPR)
    case Opcode::V_CMPX_LT_F16:
    case Opcode::V_CMPX_EQ_F16:
    case Opcode::V_CMPX_LE_F16:
    case Opcode::V_CMPX_GT_F16:
    case Opcode::V_CMPX_LG_F16:
    case Opcode::V_CMPX_GE_F16:
    case Opcode::V_CMPX_LT_F32:
    case Opcode::V_CMPX_EQ_F32:
    case Opcode::V_CMPX_LE_F32:
    case Opcode::V_CMPX_GT_F32:
    case Opcode::V_CMPX_LG_F32:
    case Opcode::V_CMPX_GE_F32:
    case Opcode::V_CMPX_O_F32:
    case Opcode::V_CMPX_U_F32:
    case Opcode::V_CMPX_NGE_F32:
    case Opcode::V_CMPX_NLG_F32:
    case Opcode::V_CMPX_NGT_F32:
    case Opcode::V_CMPX_NLE_F32:
    case Opcode::V_CMPX_NEQ_F32:
    case Opcode::V_CMPX_NLT_F32:
    case Opcode::V_CMPX_LT_F64:
    case Opcode::V_CMPX_EQ_F64:
    case Opcode::V_CMPX_LE_F64:
    case Opcode::V_CMPX_GT_F64:
    case Opcode::V_CMPX_LG_F64:
    case Opcode::V_CMPX_GE_F64:
    case Opcode::V_CMPX_LT_I16:
    case Opcode::V_CMPX_EQ_I16:
    case Opcode::V_CMPX_LE_I16:
    case Opcode::V_CMPX_GT_I16:
    case Opcode::V_CMPX_NE_I16:
    case Opcode::V_CMPX_GE_I16:
    case Opcode::V_CMPX_LT_U16:
    case Opcode::V_CMPX_EQ_U16:
    case Opcode::V_CMPX_LE_U16:
    case Opcode::V_CMPX_GT_U16:
    case Opcode::V_CMPX_NE_U16:
    case Opcode::V_CMPX_GE_U16:
    case Opcode::V_CMPX_LT_I32:
    case Opcode::V_CMPX_EQ_I32:
    case Opcode::V_CMPX_LE_I32:
    case Opcode::V_CMPX_GT_I32:
    case Opcode::V_CMPX_NE_I32:
    case Opcode::V_CMPX_GE_I32:
    case Opcode::V_CMPX_LT_U32:
    case Opcode::V_CMPX_EQ_U32:
    case Opcode::V_CMPX_LE_U32:
    case Opcode::V_CMPX_GT_U32:
    case Opcode::V_CMPX_NE_U32:
    case Opcode::V_CMPX_GE_U32:
    case Opcode::V_CMPX_LT_I64:
    case Opcode::V_CMPX_EQ_I64:
    case Opcode::V_CMPX_LE_I64:
    case Opcode::V_CMPX_GT_I64:
    case Opcode::V_CMPX_NE_I64:
    case Opcode::V_CMPX_GE_I64:
    case Opcode::V_CMPX_LT_U64:
    case Opcode::V_CMPX_EQ_U64:
    case Opcode::V_CMPX_LE_U64:
    case Opcode::V_CMPX_GT_U64:
    case Opcode::V_CMPX_NE_U64:
    case Opcode::V_CMPX_GE_U64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t u0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t u1 = read_vsrc(wave, inst.src[1], lane);
            float f0 = read_vsrc_f32_mod(wave, inst, 0, lane);
            float f1 = read_vsrc_f32_mod(wave, inst, 1, lane);
            float h0 = apply_src_mod_f32(f16_to_f32((uint16_t)(u0 & 0xFFFF)), (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            float h1 = apply_src_mod_f32(f16_to_f32((uint16_t)(u1 & 0xFFFF)), (inst.neg & 2) != 0, (inst.abs_ & 2) != 0);
            int16_t i16_0 = (int16_t)(u0 & 0xFFFF), i16_1 = (int16_t)(u1 & 0xFFFF);
            uint16_t u16_0 = (uint16_t)(u0 & 0xFFFF), u16_1 = (uint16_t)(u1 & 0xFFFF);
            uint64_t u64_0 = read_vsrc64(wave, inst.src[0], lane);
            uint64_t u64_1 = read_vsrc64(wave, inst.src[1], lane);
            double d0, d1; memcpy(&d0, &u64_0, 8); memcpy(&d1, &u64_1, 8);
            bool cond = false;
            switch (inst.opcode) {
                case Opcode::V_CMPX_LT_F16:  cond = (h0 < h1); break;
                case Opcode::V_CMPX_EQ_F16:  cond = (h0 == h1); break;
                case Opcode::V_CMPX_LE_F16:  cond = (h0 <= h1); break;
                case Opcode::V_CMPX_GT_F16:  cond = (h0 > h1); break;
                case Opcode::V_CMPX_LG_F16:  cond = (h0 < h1 || h0 > h1); break;
                case Opcode::V_CMPX_GE_F16:  cond = (h0 >= h1); break;
                case Opcode::V_CMPX_LT_F32:  cond = (f0 < f1); break;
                case Opcode::V_CMPX_EQ_F32:  cond = (f0 == f1); break;
                case Opcode::V_CMPX_LE_F32:  cond = (f0 <= f1); break;
                case Opcode::V_CMPX_GT_F32:  cond = (f0 > f1); break;
                case Opcode::V_CMPX_LG_F32:  cond = (f0 < f1 || f0 > f1); break;
                case Opcode::V_CMPX_GE_F32:  cond = (f0 >= f1); break;
                case Opcode::V_CMPX_O_F32:   cond = (!std::isnan(f0) && !std::isnan(f1)); break;
                case Opcode::V_CMPX_U_F32:   cond = (std::isnan(f0) || std::isnan(f1)); break;
                case Opcode::V_CMPX_NGE_F32: cond = !(f0 >= f1); break;
                case Opcode::V_CMPX_NLG_F32: cond = !(f0 < f1 || f0 > f1); break;
                case Opcode::V_CMPX_NGT_F32: cond = !(f0 > f1); break;
                case Opcode::V_CMPX_NLE_F32: cond = !(f0 <= f1); break;
                case Opcode::V_CMPX_NEQ_F32: cond = !(f0 == f1); break;
                case Opcode::V_CMPX_NLT_F32: cond = !(f0 < f1); break;
                case Opcode::V_CMPX_LT_F64:  cond = (d0 < d1); break;
                case Opcode::V_CMPX_EQ_F64:  cond = (d0 == d1); break;
                case Opcode::V_CMPX_LE_F64:  cond = (d0 <= d1); break;
                case Opcode::V_CMPX_GT_F64:  cond = (d0 > d1); break;
                case Opcode::V_CMPX_LG_F64:  cond = (d0 < d1 || d0 > d1); break;
                case Opcode::V_CMPX_GE_F64:  cond = (d0 >= d1); break;
                case Opcode::V_CMPX_LT_I16:  cond = (i16_0 < i16_1); break;
                case Opcode::V_CMPX_EQ_I16:  cond = (i16_0 == i16_1); break;
                case Opcode::V_CMPX_LE_I16:  cond = (i16_0 <= i16_1); break;
                case Opcode::V_CMPX_GT_I16:  cond = (i16_0 > i16_1); break;
                case Opcode::V_CMPX_NE_I16:  cond = (i16_0 != i16_1); break;
                case Opcode::V_CMPX_GE_I16:  cond = (i16_0 >= i16_1); break;
                case Opcode::V_CMPX_LT_U16:  cond = (u16_0 < u16_1); break;
                case Opcode::V_CMPX_EQ_U16:  cond = (u16_0 == u16_1); break;
                case Opcode::V_CMPX_LE_U16:  cond = (u16_0 <= u16_1); break;
                case Opcode::V_CMPX_GT_U16:  cond = (u16_0 > u16_1); break;
                case Opcode::V_CMPX_NE_U16:  cond = (u16_0 != u16_1); break;
                case Opcode::V_CMPX_GE_U16:  cond = (u16_0 >= u16_1); break;
                case Opcode::V_CMPX_LT_I32:  cond = ((int32_t)u0 < (int32_t)u1); break;
                case Opcode::V_CMPX_EQ_I32:  cond = ((int32_t)u0 == (int32_t)u1); break;
                case Opcode::V_CMPX_LE_I32:  cond = ((int32_t)u0 <= (int32_t)u1); break;
                case Opcode::V_CMPX_GT_I32:  cond = ((int32_t)u0 > (int32_t)u1); break;
                case Opcode::V_CMPX_NE_I32:  cond = ((int32_t)u0 != (int32_t)u1); break;
                case Opcode::V_CMPX_GE_I32:  cond = ((int32_t)u0 >= (int32_t)u1); break;
                case Opcode::V_CMPX_LT_U32:  cond = (u0 < u1); break;
                case Opcode::V_CMPX_EQ_U32:  cond = (u0 == u1); break;
                case Opcode::V_CMPX_LE_U32:  cond = (u0 <= u1); break;
                case Opcode::V_CMPX_GT_U32:  cond = (u0 > u1); break;
                case Opcode::V_CMPX_NE_U32:  cond = (u0 != u1); break;
                case Opcode::V_CMPX_GE_U32:  cond = (u0 >= u1); break;
                case Opcode::V_CMPX_LT_I64:  cond = ((int64_t)u64_0 < (int64_t)u64_1); break;
                case Opcode::V_CMPX_EQ_I64:  cond = ((int64_t)u64_0 == (int64_t)u64_1); break;
                case Opcode::V_CMPX_LE_I64:  cond = ((int64_t)u64_0 <= (int64_t)u64_1); break;
                case Opcode::V_CMPX_GT_I64:  cond = ((int64_t)u64_0 > (int64_t)u64_1); break;
                case Opcode::V_CMPX_NE_I64:  cond = ((int64_t)u64_0 != (int64_t)u64_1); break;
                case Opcode::V_CMPX_GE_I64:  cond = ((int64_t)u64_0 >= (int64_t)u64_1); break;
                case Opcode::V_CMPX_LT_U64:  cond = (u64_0 < u64_1); break;
                case Opcode::V_CMPX_EQ_U64:  cond = (u64_0 == u64_1); break;
                case Opcode::V_CMPX_LE_U64:  cond = (u64_0 <= u64_1); break;
                case Opcode::V_CMPX_GT_U64:  cond = (u64_0 > u64_1); break;
                case Opcode::V_CMPX_NE_U64:  cond = (u64_0 != u64_1); break;
                case Opcode::V_CMPX_GE_U64:  cond = (u64_0 >= u64_1); break;
                default: break;
            }
            if (cond) mask |= (1ULL << lane);
        }
        wave.exec = (wave.wave_size == 32) ? (mask & 0xFFFFFFFFULL) : mask;
        if (inst.dst.kind == Operand::Kind::SGPR) {
            write_lane_mask(wave, inst.dst, mask);
        }
        break;
    }

    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
