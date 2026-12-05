#pragma once
#include "gcnsim/wavefront.h"
#include "gcnsim/isa_decoder.h"
#include "gcnsim/memory_model.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace gcnsim {

inline constexpr uint64_t PRIVATE_APERTURE_BASE  = 0x0002000000000000ULL;
inline constexpr uint64_t PRIVATE_APERTURE_LIMIT = 0x00020000FFFFFFFFULL;
inline constexpr uint64_t SHARED_APERTURE_BASE   = 0x0001000000000000ULL;
inline constexpr uint64_t SHARED_APERTURE_LIMIT  = 0x000100000000FFFFULL;

// ---------------------------------------------------------------------------
// Helpers: read scalar / vector sources
// ---------------------------------------------------------------------------

inline uint32_t read_src_scalar(const WavefrontState& w, const Operand& op) {
    switch (op.kind) {
        case Operand::Kind::SGPR:       return w.sgpr[op.index];
        case Operand::Kind::VCC:
        case Operand::Kind::VCC_LO:    return (uint32_t)(w.vcc & 0xFFFFFFFFULL);
        case Operand::Kind::VCC_HI:    return (uint32_t)(w.vcc >> 32);
        case Operand::Kind::EXEC:
        case Operand::Kind::EXEC_LO:   return (uint32_t)(w.exec & 0xFFFFFFFFULL);
        case Operand::Kind::EXEC_HI:   return (uint32_t)(w.exec >> 32);
        case Operand::Kind::VCCZ:      return (w.vcc == 0) ? 1u : 0u;
        case Operand::Kind::EXECZ:     return (w.exec == 0) ? 1u : 0u;
        case Operand::Kind::SCC:       return w.scc;
        case Operand::Kind::M0:        return w.m0;
        case Operand::Kind::SRC_PRIVATE_BASE:  return (uint32_t)(PRIVATE_APERTURE_BASE & 0xFFFFFFFF);
        case Operand::Kind::SRC_PRIVATE_LIMIT: return (uint32_t)(PRIVATE_APERTURE_LIMIT & 0xFFFFFFFF);
        case Operand::Kind::SRC_SHARED_BASE:   return (uint32_t)(SHARED_APERTURE_BASE & 0xFFFFFFFF);
        case Operand::Kind::SRC_SHARED_LIMIT:  return (uint32_t)(SHARED_APERTURE_LIMIT & 0xFFFFFFFF);
        case Operand::Kind::INLINE_CONST:
        case Operand::Kind::LITERAL:   return (uint32_t)op.imm;
        default:                       return 0;
    }
}

inline uint64_t read_src_scalar64(const WavefrontState& w, const Operand& op) {
    if (op.kind == Operand::Kind::SGPR) {
        uint64_t lo = (op.index < NUM_SGPR) ? w.sgpr[op.index] : 0;
        uint64_t hi = (op.index + 1 < NUM_SGPR) ? w.sgpr[op.index + 1] : 0;
        return (hi << 32) | lo;
    }
    if (op.kind == Operand::Kind::VCC || op.kind == Operand::Kind::VCC_LO) {
        return w.vcc;
    }
    if (op.kind == Operand::Kind::EXEC || op.kind == Operand::Kind::EXEC_LO) {
        return w.exec;
    }
    if (op.kind == Operand::Kind::SRC_PRIVATE_BASE)  return PRIVATE_APERTURE_BASE;
    if (op.kind == Operand::Kind::SRC_PRIVATE_LIMIT) return PRIVATE_APERTURE_LIMIT;
    if (op.kind == Operand::Kind::SRC_SHARED_BASE)   return SHARED_APERTURE_BASE;
    if (op.kind == Operand::Kind::SRC_SHARED_LIMIT)  return SHARED_APERTURE_LIMIT;
    // For inline constants and literals, sign-extend the 32-bit value to 64 bits
    // so that -1 (0xFFFFFFFF) becomes 0xFFFFFFFFFFFFFFFF for B64 operations.
    if (op.kind == Operand::Kind::INLINE_CONST ||
        op.kind == Operand::Kind::LITERAL) {
        return (uint64_t)(int64_t)(int32_t)(uint32_t)op.imm;
    }
    return (uint64_t)read_src_scalar(w, op);
}

inline uint32_t read_vsrc(const WavefrontState& w, const Operand& op, int lane) {
    switch (op.kind) {
        case Operand::Kind::VGPR:
            return w.vgpr[op.index][lane];
        case Operand::Kind::SGPR:
            return w.sgpr[op.index];
        case Operand::Kind::VCC:
        case Operand::Kind::VCC_LO:
            return (uint32_t)(w.vcc & 0xFFFFFFFFULL);
        case Operand::Kind::VCC_HI:
            return (uint32_t)(w.vcc >> 32);
        case Operand::Kind::EXEC:
        case Operand::Kind::EXEC_LO:
            return (uint32_t)(w.exec & 0xFFFFFFFFULL);
        case Operand::Kind::EXEC_HI:
            return (uint32_t)(w.exec >> 32);
        case Operand::Kind::VCCZ:
            return (w.vcc == 0) ? 1u : 0u;
        case Operand::Kind::EXECZ:
            return (w.exec == 0) ? 1u : 0u;
        case Operand::Kind::SCC:
            return w.scc;
        case Operand::Kind::M0:
            return w.m0;
        case Operand::Kind::SRC_PRIVATE_BASE:  return (uint32_t)(PRIVATE_APERTURE_BASE & 0xFFFFFFFF);
        case Operand::Kind::SRC_PRIVATE_LIMIT: return (uint32_t)(PRIVATE_APERTURE_LIMIT & 0xFFFFFFFF);
        case Operand::Kind::SRC_SHARED_BASE:   return (uint32_t)(SHARED_APERTURE_BASE & 0xFFFFFFFF);
        case Operand::Kind::SRC_SHARED_LIMIT:  return (uint32_t)(SHARED_APERTURE_LIMIT & 0xFFFFFFFF);
        case Operand::Kind::INLINE_CONST:
        case Operand::Kind::LITERAL:
            return (uint32_t)op.imm;
        default:
            return 0;
    }
}

inline uint32_t read_vsrc_elem(const WavefrontState& w, const Operand& op, int lane, int elem) {
    if (op.kind == Operand::Kind::VGPR) {
        uint32_t reg = op.index + elem;
        return (reg < NUM_VGPR) ? w.vgpr[reg][lane] : 0;
    } else if (op.kind == Operand::Kind::AGPR) {
        uint32_t reg = op.index + elem;
        return (reg < NUM_AGPR) ? w.agpr[reg][lane] : 0;
    } else if (op.kind == Operand::Kind::SGPR) {
        uint32_t reg = op.index + elem;
        return (reg < NUM_SGPR) ? w.sgpr[reg] : 0;
    } else {
        return read_vsrc(w, op, lane);
    }
}

inline uint64_t read_vsrc64(const WavefrontState& w, const Operand& op, int lane) {
    if (op.kind == Operand::Kind::SGPR) {
        uint32_t lo = w.sgpr[op.index];
        uint32_t hi = (op.index + 1 < NUM_SGPR) ? w.sgpr[op.index + 1] : 0;
        return ((uint64_t)hi << 32) | lo;
    } else if (op.kind == Operand::Kind::VGPR) {
        uint32_t lo = w.vgpr[op.index][lane];
        uint32_t hi = (op.index + 1 < NUM_VGPR) ? w.vgpr[op.index + 1][lane] : 0;
        return ((uint64_t)hi << 32) | lo;
    } else if (op.kind == Operand::Kind::AGPR) {
        uint32_t lo = w.agpr[op.index][lane];
        uint32_t hi = (op.index + 1 < NUM_AGPR) ? w.agpr[op.index + 1][lane] : 0;
        return ((uint64_t)hi << 32) | lo;
    } else if (op.kind == Operand::Kind::INLINE_CONST || op.kind == Operand::Kind::LITERAL) {
        return (uint64_t)(int64_t)(int32_t)(uint32_t)op.imm;
    }
    return (uint64_t)read_vsrc(w, op, lane);
}

// Write scalar dst (scalar register or VCC/EXEC pair)
inline void write_sdst(WavefrontState& w, const Operand& op, uint32_t val) {
    switch (op.kind) {
        case Operand::Kind::SGPR:
            w.sgpr[op.index] = val;
            break;
        case Operand::Kind::VCC:
        case Operand::Kind::VCC_LO:
            w.vcc = (w.vcc & ~0xFFFFFFFFULL) | val;
            break;
        case Operand::Kind::VCC_HI:
            w.vcc = (w.vcc & 0xFFFFFFFFULL) | ((uint64_t)val << 32);
            break;
        case Operand::Kind::EXEC:
        case Operand::Kind::EXEC_LO:
            w.exec = (w.exec & ~0xFFFFFFFFULL) | val;
            break;
        case Operand::Kind::EXEC_HI:
            w.exec = (w.exec & 0xFFFFFFFFULL) | ((uint64_t)val << 32);
            break;
        case Operand::Kind::M0:
            w.m0 = val;
            break;
        default: break;
    }
}

inline void write_sdst64(WavefrontState& w, const Operand& op, uint64_t val) {
    if (op.kind == Operand::Kind::SGPR) {
        if (op.index < NUM_SGPR)     w.sgpr[op.index]     = (uint32_t)(val & 0xFFFFFFFF);
        if (op.index + 1 < NUM_SGPR) w.sgpr[op.index + 1] = (uint32_t)(val >> 32);
    } else if (op.kind == Operand::Kind::VCC || op.kind == Operand::Kind::VCC_LO) {
        w.vcc = val;
    } else if (op.kind == Operand::Kind::EXEC || op.kind == Operand::Kind::EXEC_LO) {
        w.exec = (w.wave_size == 32) ? (val & 0xFFFFFFFFULL) : val;
    }
}

inline void write_lane_mask(WavefrontState& w, const Operand& op, uint64_t val) {
    if (w.wave_size == 32) {
        write_sdst(w, op, (uint32_t)(val & 0xFFFFFFFFULL));
    } else {
        write_sdst64(w, op, val);
    }
}

inline uint64_t read_lane_mask(const WavefrontState& w, const Operand& op) {
    if (w.wave_size == 32) {
        return (uint64_t)read_src_scalar(w, op);
    } else {
        return read_src_scalar64(w, op);
    }
}

// ---------------------------------------------------------------------------
// SDWA byte/word extraction helper
// ---------------------------------------------------------------------------

inline uint32_t apply_sdwa_sel(uint32_t val, uint8_t sel, bool sext) {
    uint32_t result;
    switch (sel) {
        case 0: result = val & 0xFF;         break; // BYTE_0
        case 1: result = (val >> 8) & 0xFF;  break; // BYTE_1
        case 2: result = (val >> 16) & 0xFF; break; // BYTE_2
        case 3: result = (val >> 24) & 0xFF; break; // BYTE_3
        case 4: result = val & 0xFFFF;       break; // WORD_0
        case 5: result = (val >> 16) & 0xFFFF; break; // WORD_1
        default: return val;                        // DWORD (6)
    }
    if (sext) {
        if (sel <= 3) result = (uint32_t)(int32_t)(int8_t)result;
        else if (sel <= 5) result = (uint32_t)(int32_t)(int16_t)result;
    }
    return result;
}

inline uint32_t apply_sdwa_dst_sel(uint32_t new_val, uint32_t old_val, uint8_t sel, uint8_t unused) {
    // unused: 0=PAD(zero), 1=SEXT, 2=PRESERVE
    switch (sel) {
        case 0: { // BYTE_0
            uint32_t v = new_val & 0xFF;
            if (unused == 1) v = (uint32_t)(int32_t)(int8_t)v;
            else if (unused == 2) v = (old_val & 0xFFFFFF00) | v;
            return v;
        }
        case 1: { // BYTE_1
            uint32_t v = (new_val & 0xFF) << 8;
            if (unused == 2) v = (old_val & 0xFFFF00FF) | v;
            return v;
        }
        case 2: { // BYTE_2
            uint32_t v = (new_val & 0xFF) << 16;
            if (unused == 2) v = (old_val & 0xFF00FFFF) | v;
            return v;
        }
        case 3: { // BYTE_3
            uint32_t v = (new_val & 0xFF) << 24;
            if (unused == 2) v = (old_val & 0x00FFFFFF) | v;
            return v;
        }
        case 4: { // WORD_0
            uint32_t v = new_val & 0xFFFF;
            if (unused == 1) v = (uint32_t)(int32_t)(int16_t)v;
            else if (unused == 2) v = (old_val & 0xFFFF0000) | v;
            return v;
        }
        case 5: { // WORD_1
            uint32_t v = (new_val & 0xFFFF) << 16;
            if (unused == 2) v = (old_val & 0x0000FFFF) | v;
            return v;
        }
        default: return new_val; // DWORD
    }
}

// ---------------------------------------------------------------------------
// DPP lane mapping helper
// ---------------------------------------------------------------------------

// Returns the source lane for a given destination lane, or -1 if bound.
inline int dpp_src_lane(uint16_t ctrl, int lane) {
    int row = lane >> 4;       // which row (0-3), 16 lanes per row
    int lane_in_row = lane & 0xF;
    int quad = (lane >> 2) & 0x3; // quad within row
    int lane_in_quad = lane & 0x3;

    if (ctrl <= 0xFF) {
        // Quad permute: ctrl[7:0], 2 bits per lane position
        int src_in_quad = (ctrl >> (lane_in_quad * 2)) & 0x3;
        return (row * 16) + (quad * 4) + src_in_quad;
    }
    if (ctrl >= 0x101 && ctrl <= 0x10F) {
        // row_shl:N (shift left within row of 16 lanes)
        int n = ctrl & 0xF;
        int src = lane_in_row - n;
        if (src < 0) return -1;
        return row * 16 + src;
    }
    if (ctrl >= 0x111 && ctrl <= 0x11F) {
        // row_shr:N
        int n = ctrl & 0xF;
        int src = lane_in_row + n;
        if (src >= 16) return -1;
        return row * 16 + src;
    }
    if (ctrl >= 0x121 && ctrl <= 0x12F) {
        // row_ror:N (rotate right within row)
        int n = ctrl & 0xF;
        int src = (lane_in_row - n + 16) % 16;
        return row * 16 + src;
    }
    if (ctrl == 0x130) {
        // wave_shl:1 — shift left across full wavefront
        return (lane > 0) ? lane - 1 : -1;
    }
    if (ctrl == 0x134) {
        // wave_shr:1
        return (lane < WAVE_SIZE - 1) ? lane + 1 : -1;
    }
    if (ctrl == 0x138) {
        // wave_rol:1
        return (lane > 0) ? lane - 1 : WAVE_SIZE - 1;
    }
    if (ctrl == 0x13C) {
        // wave_ror:1
        return (lane < WAVE_SIZE - 1) ? lane + 1 : 0;
    }
    if (ctrl == 0x142) {
        // row_bcast:15 — broadcast lane 15 of current row
        return row * 16 + 15;
    }
    if (ctrl == 0x143) {
        // row_bcast:31 — broadcast lane 31
        return 31;
    }
    if (ctrl == 0x140) {
        // row_mirror — reverse lanes within half-row
        return row * 16 + (lane_in_row ^ 0xF);
    }
    if (ctrl == 0x141) {
        // row_half_mirror
        int half = lane_in_row >> 3;
        int pos = lane_in_row & 0x7;
        return row * 16 + half * 8 + (7 - pos);
    }
    // Unknown DPP ctrl — return same lane
    return lane;
}

// ---------------------------------------------------------------------------
// SDWA/DPP-aware source reading
// ---------------------------------------------------------------------------

// Read src0 for lane, applying SDWA selection if active
inline uint32_t read_vsrc_sdwa(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
    uint32_t val = read_vsrc(w, inst.src[src_idx], lane);
    if (inst.is_sdwa) {
        if (src_idx == 0) {
            val = apply_sdwa_sel(val, inst.sdwa_src0_sel, inst.sdwa_src0_sext);
        } else if (src_idx == 1) {
            val = apply_sdwa_sel(val, inst.sdwa_src1_sel, inst.sdwa_src1_sext);
        }
    }
    return val;
}

// Read src0 for DPP: reads from the mapped source lane
inline uint32_t read_vsrc_dpp(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
    if (src_idx == 0) {
        int src_lane = dpp_src_lane(inst.dpp_ctrl, lane);
        if (src_lane < 0) {
            // Out-of-bounds: if bound_ctrl, return 0; else return own lane
            return inst.dpp_bound_ctrl ? 0 : read_vsrc(w, inst.src[0], lane);
        }
        return read_vsrc(w, inst.src[0], src_lane);
    }
    // src1 is not remapped by DPP
    return read_vsrc(w, inst.src[src_idx], lane);
}

// Unified source read: handles normal/SDWA/DPP
inline uint32_t read_vsrc_ex(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
    if (inst.is_sdwa) return read_vsrc_sdwa(w, inst, src_idx, lane);
    if (inst.is_dpp) return read_vsrc_dpp(w, inst, src_idx, lane);
    return read_vsrc(w, inst.src[src_idx], lane);
}

// Write dst with SDWA dst_sel
inline void write_vdst_sdwa(WavefrontState& w, const Instruction& inst, int lane, uint32_t val) {
    if (inst.is_sdwa) {
        uint32_t old = w.vgpr[inst.dst.index][lane];
        w.vgpr[inst.dst.index][lane] = apply_sdwa_dst_sel(val, old, inst.sdwa_dst_sel, inst.sdwa_dst_unused);
    } else {
        w.vgpr[inst.dst.index][lane] = val;
    }
}

// ---------------------------------------------------------------------------
// VOP3 source/destination modifier helpers
// ---------------------------------------------------------------------------

inline float apply_src_mod_f32(float val, bool neg, bool abs_) {
    if (abs_) val = fabsf(val);
    if (neg) val = -val;
    return val;
}

[[maybe_unused]] static double apply_src_mod_f64(double val, bool neg, bool abs_) {
    if (abs_) val = fabs(val);
    if (neg) val = -val;
    return val;
}

inline float apply_dst_mod_f32(float val, bool clamp, uint8_t omod) {
    if (omod == 1) val *= 2.0f;
    else if (omod == 2) val *= 4.0f;
    else if (omod == 3) val *= 0.5f;
    if (clamp) val = fminf(fmaxf(val, 0.0f), 1.0f);
    return val;
}

[[maybe_unused]] static double apply_dst_mod_f64(double val, bool clamp, uint8_t omod) {
    if (omod == 1) val *= 2.0;
    else if (omod == 2) val *= 4.0;
    else if (omod == 3) val *= 0.5;
    if (clamp) val = fmin(fmax(val, 0.0), 1.0);
    return val;
}

// Read a float VOP3 source with neg/abs modifiers applied (also SDWA/DPP aware)
inline float read_vsrc_f32_mod(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
    uint32_t bits = read_vsrc_ex(w, inst, src_idx, lane);
    float val;
    memcpy(&val, &bits, 4);
    bool neg = (inst.neg >> src_idx) & 1;
    bool abs_ = (inst.abs_ >> src_idx) & 1;
    // SDWA/DPP also have their own neg/abs for src0/src1
    if (inst.is_sdwa) {
        if (src_idx == 0) { neg |= inst.sdwa_src0_neg; abs_ |= inst.sdwa_src0_abs; }
        else if (src_idx == 1) { neg |= inst.sdwa_src1_neg; abs_ |= inst.sdwa_src1_abs; }
    }
    if (inst.is_dpp) {
        if (src_idx == 0) { neg |= inst.dpp_src0_neg; abs_ |= inst.dpp_src0_abs; }
        else if (src_idx == 1) { neg |= inst.dpp_src1_neg; abs_ |= inst.dpp_src1_abs; }
    }
    return apply_src_mod_f32(val, neg, abs_);
}

// Write a float VOP3 result with clamp/omod applied
inline void write_vdst_f32_mod(WavefrontState& w, const Instruction& inst, int lane, float val) {
    val = apply_dst_mod_f32(val, inst.clamp != 0, inst.omod);
    uint32_t bits;
    memcpy(&bits, &val, 4);
    w.vgpr[inst.dst.index][lane] = bits;
}

// Helpers for unified register file / AGPR dynamic remap on CDNA3/CDNA4 (GFX942/GFX950)
inline uint32_t read_acc(const WavefrontState& wave, bool use_agpr, uint32_t reg_idx, int lane) {
    if (use_agpr) {
        if ((wave.is_gfx942 || wave.is_gfx950) && wave.accum_offset > 0) {
            uint32_t phys = wave.accum_offset + reg_idx;
            if (phys < NUM_VGPR) return wave.vgpr[phys][lane];
        }
        if (reg_idx < NUM_AGPR) return wave.agpr[reg_idx][lane];
        return 0;
    }
    if (reg_idx < NUM_VGPR) return wave.vgpr[reg_idx][lane];
    return 0;
}

inline void write_acc(WavefrontState& wave, bool use_agpr, uint32_t reg_idx, int lane, uint32_t val) {
    if (use_agpr) {
        if ((wave.is_gfx942 || wave.is_gfx950) && wave.accum_offset > 0) {
            uint32_t phys = wave.accum_offset + reg_idx;
            if (phys < NUM_VGPR) {
                wave.vgpr[phys][lane] = val;
                return;
            }
        }
        if (reg_idx < NUM_AGPR) wave.agpr[reg_idx][lane] = val;
        return;
    }
    if (reg_idx < NUM_VGPR) wave.vgpr[reg_idx][lane] = val;
}

// F16 conversion helpers
inline float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s << 31;
            float r; memcpy(&r, &bits, 4);
            return r;
        }
        // Denorm: normalize
        float val = (float)m / (float)(1 << 10) * (1.0f / 16384.0f);
        return s ? -val : val;
    }
    if (e == 31) {
        uint32_t bits = (s << 31) | 0x7F800000 | (m << 13);
        float r; memcpy(&r, &bits, 4);
        return r;
    }
    uint32_t bits = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r; memcpy(&r, &bits, 4);
    return r;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f; memcpy(&f, &bits, 4); return f;
}

// CDNA3 FP8 (OCP E4M3 and E5M2) conversion helpers
inline float fp8_e4m3_to_f32(uint8_t u) {
    uint32_t s = (u >> 7) & 1;
    uint32_t e = (u >> 3) & 0xF;
    uint32_t m = u & 0x7;
    if (e == 15 && m == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s << 31;
            float r; memcpy(&r, &bits, 4);
            return r;
        }
        float val = std::ldexp((float)m / 8.0f, -6);
        return s ? -val : val;
    }
    float val = std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    return s ? -val : val;
}

inline float fp8_e5m2_to_f32(uint8_t u) {
    uint32_t s = (u >> 7) & 1;
    uint32_t e = (u >> 2) & 0x1F;
    uint32_t m = u & 0x3;
    if (e == 31) {
        if (m == 0) return s ? -INFINITY : INFINITY;
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s << 31;
            float r; memcpy(&r, &bits, 4);
            return r;
        }
        float val = std::ldexp((float)m / 4.0f, -14);
        return s ? -val : val;
    }
    float val = std::ldexp(1.0f + (float)m / 4.0f, (int)e - 15);
    return s ? -val : val;
}

// CDNA4 (GFX950) Microscaling FP4 (E2M1) and FP6 (E3M2) conversion helpers
inline float fp4_e2m1_to_f32(uint8_t u) {
    uint32_t s = (u >> 3) & 1;
    uint32_t e = (u >> 1) & 0x3;
    uint32_t m = u & 1;
    float val = 0.0f;
    if (e == 0) {
        val = m ? 0.5f : 0.0f;
    } else {
        val = std::ldexp(1.0f + (float)m * 0.5f, (int)e - 1);
    }
    return s ? -val : val;
}

[[maybe_unused]] static float fp6_e3m2_to_f32(uint8_t u) {
    uint32_t s = (u >> 5) & 1;
    uint32_t e = (u >> 2) & 0x7;
    uint32_t m = u & 0x3;
    float val = 0.0f;
    if (e == 0) {
        val = std::ldexp((float)m / 4.0f, -2);
    } else {
        val = std::ldexp(1.0f + (float)m / 4.0f, (int)e - 3);
    }
    return s ? -val : val;
}

// CDNA3 XF32 (TensorFloat-32: 19-bit float, truncating lower 13 mantissa bits)
inline float xf32_truncate(uint32_t u) {
    uint32_t truncated = u & ~0x1FFFu;
    float res;
    memcpy(&res, &truncated, sizeof(res));
    return res;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t bits; memcpy(&bits, &f, 4);
    uint32_t s = bits >> 31;
    int32_t e = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t m = bits & 0x7FFFFF;
    if (e <= 0) return (uint16_t)(s << 15);
    if (e >= 31) return (uint16_t)((s << 15) | (31 << 10));
    return (uint16_t)((s << 15) | (e << 10) | (m >> 13));
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t bits; memcpy(&bits, &f, 4);
    if (std::isnan(f)) return 0x7FC0u;
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding_bias) >> 16);
}


// ---------------------------------------------------------------------------
// Scratch address helper
// ---------------------------------------------------------------------------

// Compute flat/scratch address for a given lane.
// For FLAT_SCRATCH: addr = scratch_ptr + lane * scratch_per_lane + vaddr_offset + flat_offset
// For FLAT (regular): addr = VGPR-pair 64-bit address + flat_offset
inline uint64_t flat_addr(const WavefrontState& w, const Instruction& inst, int lane) {
    if (inst.format == InstFormat::FLAT_SCRATCH) {
        // VADDR contains per-lane offset within scratch segment
        uint32_t vaddr_off = w.vgpr[inst.src[0].index][lane];
        return (uint64_t)(uintptr_t)w.scratch_ptr +
               (uint64_t)lane * w.scratch_per_lane +
               vaddr_off + inst.flat_offset;
    }
    uint64_t addr = ((uint64_t)w.vgpr[inst.src[0].index+1][lane] << 32) |
                     w.vgpr[inst.src[0].index][lane];
    addr += inst.flat_offset;

    // Check Apertures for generic FLAT:
    uint32_t addr_hi = (uint32_t)(addr >> 32);
    if (addr_hi == (uint32_t)(PRIVATE_APERTURE_BASE >> 32)) {
        if (w.scratch_ptr) {
            uint32_t scratch_off = (uint32_t)(addr & 0xFFFFFFFFULL);
            return (uint64_t)(uintptr_t)w.scratch_ptr +
                   (uint64_t)lane * w.scratch_per_lane +
                   scratch_off;
        }
    } else if (addr_hi == (uint32_t)(SHARED_APERTURE_BASE >> 32)) {
        if (w.lds_ptr) {
            uint32_t lds_off = (uint32_t)(addr & 0xFFFFFFFFULL);
            return (uint64_t)(uintptr_t)w.lds_ptr + lds_off;
        }
    }

    return addr;
}

inline uint64_t global_saddr_or_flat_addr(const WavefrontState& w, const Instruction& inst, int lane) {
    if (inst.format == InstFormat::FLAT_GLOBAL && inst.src[1].kind == Operand::Kind::SGPR) {
        uint64_t base = read_src_scalar64(w, inst.src[1]);
        int64_t off = static_cast<int64_t>(static_cast<int32_t>(w.vgpr[inst.src[0].index][lane]));
        return static_cast<uint64_t>(static_cast<int64_t>(base) + off + inst.flat_offset);
    }
    return flat_addr(w, inst, lane);
}

// ---------------------------------------------------------------------------

struct MubufAddr {
    uint64_t addr;
    bool     oob;
};

inline constexpr uint8_t mubuf_oob_zero[64] = {};

inline bool addr_is_valid(uint64_t addr) {
    return addr >= 4096 && addr < 0x0000800000000000ULL;
}

inline MubufAddr mubuf_addr(const WavefrontState& wave, const Instruction& inst, int lane) {
    uint32_t srd_idx = inst.src[1].index;
    uint32_t srd_w0 = (srd_idx < NUM_SGPR) ? wave.sgpr[srd_idx] : 0;
    uint32_t srd_w1 = (srd_idx + 1 < NUM_SGPR) ? wave.sgpr[srd_idx + 1] : 0;
    uint32_t srd_w2 = (srd_idx + 2 < NUM_SGPR) ? wave.sgpr[srd_idx + 2] : 0;
    uint32_t srd_w3 = (srd_idx + 3 < NUM_SGPR) ? wave.sgpr[srd_idx + 3] : 0;

    uint64_t base = (uint64_t)srd_w0 | ((uint64_t)(srd_w1 & 0xFFFF) << 32);
    uint32_t stride = (srd_w1 >> 16) & 0x3FFF;
    uint32_t num_records = srd_w2;

    uint32_t vindex = 0;
    uint32_t voffset = 0;

    if (inst.mubuf_idxen && inst.mubuf_offen) {
        vindex = wave.vgpr[inst.src[0].index][lane];
        voffset = wave.vgpr[inst.src[0].index + 1][lane];
    } else if (inst.mubuf_idxen) {
        vindex = wave.vgpr[inst.src[0].index][lane];
    } else if (inst.mubuf_offen) {
        voffset = wave.vgpr[inst.src[0].index][lane];
    }

    uint32_t soff = read_src_scalar(wave, inst.mubuf_soffset);

    bool oob = (base == 0);
    uint64_t effective_offset = 0;

    if (stride == 0) {
        effective_offset = (uint64_t)voffset + (uint64_t)soff + (uint64_t)inst.mubuf_offset;
        // In AMD GPU, offsets with bit 31 set (>= 0x80000000) or >= num_records when SRD is valid are OOB.
        bool check_num_records = (num_records > 0);
        if (voffset >= 0x80000000u || (check_num_records && effective_offset >= num_records)) {
            oob = true;
        }
    } else {
        if ((wave.is_gfx1201 ? (srd_w3 != 0 || num_records > 0) : (num_records > 0)) && vindex >= num_records) {
            oob = true;
        }
        effective_offset = (uint64_t)vindex * stride + (uint64_t)voffset + (uint64_t)soff + (uint64_t)inst.mubuf_offset;
    }

    uint64_t addr = base + effective_offset;
    if (!oob && (base >> 32) == 0xF002ULL && wave.scratch_ptr != nullptr) {
        if (effective_offset >= wave.scratch_per_lane) {
            oob = true;
        } else {
            addr = reinterpret_cast<uint64_t>(wave.scratch_ptr) +
                   static_cast<uint64_t>(lane) * wave.scratch_per_lane +
                   effective_offset;
        }
    }
    if (!addr_is_valid(addr)) {
        oob = true;
    }

    if (oob) addr = (uint64_t)(uintptr_t)mubuf_oob_zero;
    return { addr, oob };
}

inline uint64_t smem_addr(const WavefrontState& wave, const Instruction& inst) {
    uint64_t base = read_src_scalar64(wave, inst.src[0]);
    uint64_t soff = (inst.src[1].kind == Operand::Kind::SGPR)
        ? (uint64_t)read_src_scalar(wave, inst.src[1])
        : (uint64_t)(int64_t)inst.smem_offset;
    return base + soff;
}

namespace exec_detail {

bool exec_scalar(WavefrontState& wave, const Instruction& inst);
bool exec_smem(WavefrontState& wave, const Instruction& inst);
bool exec_valu(WavefrontState& wave, const Instruction& inst);
bool exec_valu_ext(WavefrontState& wave, const Instruction& inst);
bool exec_vmem(WavefrontState& wave, const Instruction& inst);
bool exec_ds(WavefrontState& wave, const Instruction& inst);
bool exec_mfma_wmma(WavefrontState& wave, const Instruction& inst);

} // namespace exec_detail
} // namespace gcnsim
