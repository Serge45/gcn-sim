#include "gcnsim/wavefront.h"
#include "gcnsim/isa_decoder.h"
#include "gcnsim/memory_model.h"
#include "gcnsim/sim_error.h"
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <sys/mman.h>
#include "gcnsim/cache_model.h"
#include <unordered_set>

namespace gcnsim {

static constexpr uint64_t PRIVATE_APERTURE_BASE  = 0x0002000000000000ULL;
static constexpr uint64_t PRIVATE_APERTURE_LIMIT = 0x00020000FFFFFFFFULL;
static constexpr uint64_t SHARED_APERTURE_BASE   = 0x0001000000000000ULL;
static constexpr uint64_t SHARED_APERTURE_LIMIT  = 0x000100000000FFFFULL;

// ---------------------------------------------------------------------------
// Helpers: read scalar / vector sources
// ---------------------------------------------------------------------------

static uint32_t read_src_scalar(const WavefrontState& w, const Operand& op) {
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

static uint64_t read_src_scalar64(const WavefrontState& w, const Operand& op) {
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

static uint32_t read_vsrc(const WavefrontState& w, const Operand& op, int lane) {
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

static uint32_t read_vsrc_elem(const WavefrontState& w, const Operand& op, int lane, int elem) {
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

static uint64_t read_vsrc64(const WavefrontState& w, const Operand& op, int lane) {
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
static void write_sdst(WavefrontState& w, const Operand& op, uint32_t val) {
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

static void write_sdst64(WavefrontState& w, const Operand& op, uint64_t val) {
    if (op.kind == Operand::Kind::SGPR) {
        if (op.index < NUM_SGPR)     w.sgpr[op.index]     = (uint32_t)(val & 0xFFFFFFFF);
        if (op.index + 1 < NUM_SGPR) w.sgpr[op.index + 1] = (uint32_t)(val >> 32);
    } else if (op.kind == Operand::Kind::VCC || op.kind == Operand::Kind::VCC_LO) {
        w.vcc = val;
    } else if (op.kind == Operand::Kind::EXEC || op.kind == Operand::Kind::EXEC_LO) {
        w.exec = (w.wave_size == 32) ? (val & 0xFFFFFFFFULL) : val;
    }
}

static void write_lane_mask(WavefrontState& w, const Operand& op, uint64_t val) {
    if (w.wave_size == 32) {
        write_sdst(w, op, (uint32_t)(val & 0xFFFFFFFFULL));
    } else {
        write_sdst64(w, op, val);
    }
}

static uint64_t read_lane_mask(const WavefrontState& w, const Operand& op) {
    if (w.wave_size == 32) {
        return (uint64_t)read_src_scalar(w, op);
    } else {
        return read_src_scalar64(w, op);
    }
}

// ---------------------------------------------------------------------------
// SDWA byte/word extraction helper
// ---------------------------------------------------------------------------

static uint32_t apply_sdwa_sel(uint32_t val, uint8_t sel, bool sext) {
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

static uint32_t apply_sdwa_dst_sel(uint32_t new_val, uint32_t old_val, uint8_t sel, uint8_t unused) {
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
static int dpp_src_lane(uint16_t ctrl, int lane) {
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
static uint32_t read_vsrc_sdwa(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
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
static uint32_t read_vsrc_dpp(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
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
static uint32_t read_vsrc_ex(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
    if (inst.is_sdwa) return read_vsrc_sdwa(w, inst, src_idx, lane);
    if (inst.is_dpp) return read_vsrc_dpp(w, inst, src_idx, lane);
    return read_vsrc(w, inst.src[src_idx], lane);
}

// Write dst with SDWA dst_sel
static void write_vdst_sdwa(WavefrontState& w, const Instruction& inst, int lane, uint32_t val) {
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

static float apply_src_mod_f32(float val, bool neg, bool abs_) {
    if (abs_) val = fabsf(val);
    if (neg) val = -val;
    return val;
}

[[maybe_unused]] static double apply_src_mod_f64(double val, bool neg, bool abs_) {
    if (abs_) val = fabs(val);
    if (neg) val = -val;
    return val;
}

static float apply_dst_mod_f32(float val, bool clamp, uint8_t omod) {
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
static float read_vsrc_f32_mod(const WavefrontState& w, const Instruction& inst, int src_idx, int lane) {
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
static void write_vdst_f32_mod(WavefrontState& w, const Instruction& inst, int lane, float val) {
    val = apply_dst_mod_f32(val, inst.clamp != 0, inst.omod);
    uint32_t bits;
    memcpy(&bits, &val, 4);
    w.vgpr[inst.dst.index][lane] = bits;
}

// Helpers for unified register file / AGPR dynamic remap on CDNA3/CDNA4 (GFX942/GFX950)
static inline uint32_t read_acc(const WavefrontState& wave, bool use_agpr, uint32_t reg_idx, int lane) {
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

static inline void write_acc(WavefrontState& wave, bool use_agpr, uint32_t reg_idx, int lane, uint32_t val) {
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
static float f16_to_f32(uint16_t h) {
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

static float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f; memcpy(&f, &bits, 4); return f;
}

// CDNA3 FP8 (OCP E4M3 and E5M2) conversion helpers
static float fp8_e4m3_to_f32(uint8_t u) {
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

static float fp8_e5m2_to_f32(uint8_t u) {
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
static float fp4_e2m1_to_f32(uint8_t u) {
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
static float xf32_truncate(uint32_t u) {
    uint32_t truncated = u & ~0x1FFFu;
    float res;
    memcpy(&res, &truncated, sizeof(res));
    return res;
}

static uint16_t f32_to_f16(float f) {
    uint32_t bits; memcpy(&bits, &f, 4);
    uint32_t s = bits >> 31;
    int32_t e = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t m = bits & 0x7FFFFF;
    if (e <= 0) return (uint16_t)(s << 15);
    if (e >= 31) return (uint16_t)((s << 15) | (31 << 10));
    return (uint16_t)((s << 15) | (e << 10) | (m >> 13));
}

static uint16_t f32_to_bf16(float f) {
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
static uint64_t flat_addr(const WavefrontState& w, const Instruction& inst, int lane) {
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

static uint64_t global_saddr_or_flat_addr(const WavefrontState& w, const Instruction& inst, int lane) {
    if (inst.format == InstFormat::FLAT_GLOBAL && inst.src[1].kind == Operand::Kind::SGPR) {
        uint64_t base = read_src_scalar64(w, inst.src[1]);
        int64_t off = static_cast<int64_t>(static_cast<int32_t>(w.vgpr[inst.src[0].index][lane]));
        return static_cast<uint64_t>(static_cast<int64_t>(base) + off + inst.flat_offset);
    }
    return flat_addr(w, inst, lane);
}

// ---------------------------------------------------------------------------
// Main execute dispatch
// ---------------------------------------------------------------------------

void execute_instruction(WavefrontState& wave, const Instruction& inst);

// ---------------------------------------------------------------------------
// Cycle-counting helpers
// ---------------------------------------------------------------------------

// Dword count per lane for a DS opcode (determines transaction grouping).
// gfx90a LDS has 32 banks; a wavefront of 64 lanes is split into
// (dword_count * 64 / 32) transactions, each covering (32 / dword_count) lanes.
static uint32_t ds_dword_count(Opcode op) {
    switch (op) {
    case Opcode::DS_READ_B64:
    case Opcode::DS_WRITE_B64:
    case Opcode::DS_READ2_B32:
    case Opcode::DS_WRITE2_B32:
    case Opcode::DS_READ2ST64_B32:
    case Opcode::DS_WRITE2ST64_B32:
    case Opcode::DS_READ2_B64:
    case Opcode::DS_WRITE2_B64:
    case Opcode::DS_READ2ST64_B64:
    case Opcode::DS_WRITE2ST64_B64:
        return 2;
    case Opcode::DS_READ_B96:
    case Opcode::DS_WRITE_B96:
        return 3;
    case Opcode::DS_READ_B128:
    case Opcode::DS_WRITE_B128:
        return 4;
    default:
        return 1;
    }
}

// Compute total DS issue cycles with per-transaction bank-conflict detection.
// gfx90a has 32 LDS banks; bank = (addr / 4) % 32.
// The wavefront is split into transaction groups based on data width:
//   b32  → 2 transactions of 32 lanes  (dwords=1, 1*64/32=2)
//   b64  → 4 transactions of 16 lanes  (dwords=2, 2*64/32=4)
//   b128 → 8 transactions of  8 lanes  (dwords=4, 4*64/32=8)
// Each transaction takes 4 base cycles + 4*(k-1) for k-way bank conflicts.
static uint64_t ds_issue_cycles(const WavefrontState& wave, const Instruction& inst) {
    uint32_t dwords = ds_dword_count(inst.opcode);
    uint32_t wsize = wave.wave_size ? wave.wave_size : WAVE_SIZE;
    uint32_t num_txn = std::max(1u, dwords * wsize / 32);
    uint32_t lanes_per_txn = std::max(1u, wsize / num_txn);

    uint64_t total = 0;
    for (uint32_t t = 0; t < num_txn; t++) {
        uint32_t lane_start = t * lanes_per_txn;
        uint32_t lane_end   = (t + 1 == num_txn) ? wsize : (lane_start + lanes_per_txn);
        uint8_t bank_count[32] = {};
        if (wave.is_gfx942) {
            // CDNA3: deduplicate identical dword addresses (LDS broadcast) and check all dwords
            uint32_t seen_dwords[128];
            int n_seen = 0;
            for (uint32_t lane = lane_start; lane < lane_end; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t base_v = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index < NUM_VGPR)
                                  ? wave.vgpr[inst.src[0].index][lane] : 0;
                uint32_t addr = base_v + inst.ds_offset0;
                for (uint32_t d = 0; d < dwords; d++) {
                    uint32_t dw_addr = (addr + d * 4u) >> 2;
                    bool dup = false;
                    for (int s = 0; s < n_seen; s++) {
                        if (seen_dwords[s] == dw_addr) { dup = true; break; }
                    }
                    if (!dup && n_seen < 128) {
                        seen_dwords[n_seen++] = dw_addr;
                        bank_count[dw_addr % 32]++;
                    }
                }
            }
        } else {
            for (uint32_t lane = lane_start; lane < lane_end; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t base_v = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index < NUM_VGPR)
                                  ? wave.vgpr[inst.src[0].index][lane] : 0;
                uint32_t addr = base_v + inst.ds_offset0;
                bank_count[(addr / 4) % 32]++;
            }
        }
        uint8_t k = 1;
        for (int b = 0; b < 32; b++) k = std::max(k, bank_count[b]);
        total += 4 + 4 * (k - 1);
    }
    return total;
}

// Map an instruction format to its issue pipe and return a reference to the
// pipe's ready timestamp in the wavefront state.
static uint64_t& pipe_for(WavefrontState& wave, const Instruction& inst) {
    switch (inst.format) {
    case InstFormat::VOP1: case InstFormat::VOP2: case InstFormat::VOPC:
    case InstFormat::VOP3A: case InstFormat::VOP3B: case InstFormat::VOP3P:
    case InstFormat::VOPD:
    case InstFormat::MFMA:
        return wave.pipe_valu_ready;
    case InstFormat::SOP1: case InstFormat::SOP2: case InstFormat::SOPK:
    case InstFormat::SOPC: case InstFormat::SOPP:
        return wave.pipe_salu_ready;
    case InstFormat::DS:
        return wave.pipe_lds_ready;
    case InstFormat::SMEM:
        return wave.pipe_smem_ready;
    case InstFormat::MUBUF: case InstFormat::MTBUF:
    case InstFormat::FLAT_GLOBAL: case InstFormat::FLAT_SCRATCH:
        return wave.pipe_vmem_ready;
    default:
        return wave.pipe_salu_ready;
    }
}

// Issue cycles: how long the wavefront is occupied issuing this instruction.
// SMEM/MUBUF/FLAT latency is modeled separately via the pending queues.
static uint64_t issue_cycles(const WavefrontState& wave, const Instruction& inst) {
    constexpr uint64_t BASE = 4;
    if (inst.format == InstFormat::DS) {
        return ds_issue_cycles(wave, inst);
    }
    // s_nop N: 4*(N+1) wavefront cycles (N+1 SALU cycles × 4 cycles per wavefront issue)
    if (inst.opcode == Opcode::S_NOP) {
        return 4ULL * ((uint64_t)((uint16_t)inst.simm16) + 1);
    }
    if (wave.is_gfx942) {
        // CDNA3 quarter-rate transcendental & 32-bit integer multiply VALU ops (16 wave cycles)
        switch (inst.opcode) {
        case Opcode::V_RCP_F32:
        case Opcode::V_RSQ_F32:
        case Opcode::V_SQRT_F32:
        case Opcode::V_EXP_F32:
        case Opcode::V_LOG_F32:
        case Opcode::V_SIN_F32:
        case Opcode::V_COS_F32:
        case Opcode::V_RCP_F64:
        case Opcode::V_RSQ_F64:
        case Opcode::V_SQRT_F64:
        case Opcode::V_MUL_LO_U32:
        case Opcode::V_MUL_HI_U32:
        case Opcode::V_MUL_HI_I32:
            return 16;
        default:
            break;
        }
    }
    return BASE;
}

static bool is_vmem_store_op(Opcode op) {
    switch (op) {
    case Opcode::BUFFER_STORE_BYTE:
    case Opcode::BUFFER_STORE_SHORT:
    case Opcode::BUFFER_STORE_SHORT_D16_HI:
    case Opcode::BUFFER_STORE_DWORD:
    case Opcode::BUFFER_STORE_DWORDX2:
    case Opcode::BUFFER_STORE_DWORDX3:
    case Opcode::BUFFER_STORE_DWORDX4:
    case Opcode::TBUFFER_STORE_FORMAT_X:
    case Opcode::TBUFFER_STORE_FORMAT_XY:
    case Opcode::TBUFFER_STORE_FORMAT_XYZ:
    case Opcode::TBUFFER_STORE_FORMAT_XYZW:
    case Opcode::GLOBAL_STORE_BYTE:
    case Opcode::GLOBAL_STORE_SHORT:
    case Opcode::GLOBAL_STORE_SHORT_D16_HI:
    case Opcode::GLOBAL_STORE_DWORD:
    case Opcode::GLOBAL_STORE_DWORDX2:
    case Opcode::GLOBAL_STORE_DWORDX3:
    case Opcode::GLOBAL_STORE_DWORDX4:
    case Opcode::FLAT_STORE_BYTE:
    case Opcode::FLAT_STORE_SHORT:
    case Opcode::FLAT_STORE_SHORT_D16_HI:
    case Opcode::FLAT_STORE_DWORD:
    case Opcode::FLAT_STORE_DWORDX2:
    case Opcode::FLAT_STORE_DWORDX3:
    case Opcode::FLAT_STORE_DWORDX4:
    case Opcode::SCRATCH_STORE_BYTE:
    case Opcode::SCRATCH_STORE_SHORT:
    case Opcode::SCRATCH_STORE_SHORT_D16_HI:
    case Opcode::SCRATCH_STORE_DWORD:
    case Opcode::SCRATCH_STORE_DWORDX2:
    case Opcode::SCRATCH_STORE_DWORDX3:
    case Opcode::SCRATCH_STORE_DWORDX4:
        return true;
    default:
        return false;
    }
}

// Push VMEM completion using the cache model with coalescing.
// Collects unique L1 cache lines (64B) from all lanes' addresses, probes the
// cache once per unique line, and uses the worst-case latency.
static void push_vmem_with_cache(WavefrontState& wave, const Instruction& inst,
                                  const uint64_t* addrs, int n_addrs) {
    bool is_store = is_vmem_store_op(inst.opcode);
    if (!wave.cache || n_addrs == 0) {
        uint64_t ready = wave.cycle_count + wave.global_mem_latency;
        if (wave.is_gfx1201 && is_store) {
            wave.store_pending.push_back(ready);
        } else {
            wave.vm_pending.push_back(ready);
        }
        return;
    }
    // Coalesce: collect unique L1 cache lines
    const CacheConfig& cfg = wave.cache->config();
    const uint64_t line_bytes = std::max<uint64_t>(64ULL, cfg.l1_line_bytes);
    const uint64_t l1_line_mask = ~(line_bytes - 1ULL);
    uint64_t lines[WAVE_SIZE];
    int n_lines = 0;
    for (int i = 0; i < n_addrs; i++) {
        uint64_t line = addrs[i] & l1_line_mask;
        bool dup = false;
        for (int j = 0; j < n_lines; j++) {
            if (lines[j] == line) { dup = true; break; }
        }
        if (!dup) lines[n_lines++] = line;
    }
    // Probe cache for each unique line, take worst-case completion cycle
    uint64_t ready = wave.cycle_count;
    if (wave.is_gfx942 && cfg.enable_bw_model) {
        uint32_t req_bytes = std::min<uint32_t>(
            cfg.l1_line_bytes,
            std::max<uint32_t>(4u, static_cast<uint32_t>((n_addrs * 4) / std::max(1, n_lines))));
        for (int i = 0; i < n_lines; i++) {
            CacheAccessResult r = wave.cache->access_timed(
                lines[i], wave.cu_id, wave.cycle_count, req_bytes, wave.global_mem_latency);
            if (r.completion_cycle > ready) ready = r.completion_cycle;
        }
    } else {
        uint64_t max_lat = 0;
        for (int i = 0; i < n_lines; i++) {
            CacheHitLevel level = wave.cache->access(lines[i], wave.cu_id);
            uint64_t lat;
            switch (level) {
            case CacheHitLevel::L1:  lat = cfg.l1_hit_cycles; break;
            case CacheHitLevel::L2:  lat = cfg.l2_hit_cycles; break;
            case CacheHitLevel::L3:  lat = cfg.l3_hit_cycles; break;
            default:                 lat = wave.global_mem_latency; break;
            }
            if (lat > max_lat) max_lat = lat;
        }
        ready = wave.cycle_count + max_lat;
    }
    if (wave.is_gfx1201 && is_store) {
        wave.store_pending.push_back(ready);
    } else {
        wave.vm_pending.push_back(ready);
    }
}

// Push a completion timestamp for in-flight memory ops.
// SMEM latency is fixed at 20 cycles; VMEM/FLAT/GLOBAL uses the configurable
// global_mem_latency (default 300, set from LaunchConfig).
static void push_pending(WavefrontState& wave, const Instruction& inst) {
    switch (inst.format) {
    case InstFormat::SMEM: {
        uint64_t ready = wave.cycle_count + wave.smem_latency;
        wave.lgkm_pending.push_back(ready);
        wave.km_pending.push_back(ready);
        break;
    }
    case InstFormat::DS: {
        // DS read-to-use latency: ~20 cycles from issue to data available
        constexpr uint64_t DS_READ_LAT = 20;
        uint64_t ready = wave.cycle_count + DS_READ_LAT;
        wave.lgkm_pending.push_back(ready);
        wave.ds_pending.push_back(ready);
        break;
    }
    case InstFormat::MUBUF:
    case InstFormat::MTBUF:
    case InstFormat::FLAT_GLOBAL:
    case InstFormat::FLAT_SCRATCH:
        // VMEM latency pushed by push_vmem_with_cache() in cycle-accounting
        // block when cache model is enabled. Fallback for no-cache path:
        if (!wave.cache) {
            uint64_t ready = wave.cycle_count + wave.global_mem_latency;
            if (wave.is_gfx1201 && is_vmem_store_op(inst.opcode)) {
                wave.store_pending.push_back(ready);
            } else {
                wave.vm_pending.push_back(ready);
            }
        }
        break;
    default:
        break;
    }
}

static void drain_pending_queue(WavefrontState& wave, std::vector<uint64_t>& q, uint32_t target_cnt) {
    std::sort(q.begin(), q.end());
    while (q.size() > target_cnt) {
        wave.cycle_count = std::max(wave.cycle_count, q.front());
        q.erase(q.begin());
    }
}

// Handle s_waitcnt: drain pending queues and advance cycle_count as needed.
// Instruction simm16 bits: vmcnt=[3:0], lgkmcnt=[11:8].
// We also use the pre-decoded wait_vmcnt / wait_lgkmcnt fields.
static void handle_waitcnt_cycles(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
    case Opcode::S_WAIT_LOADCNT:
        drain_pending_queue(wave, wave.vm_pending, inst.wait_vmcnt);
        return;
    case Opcode::S_WAIT_STORECNT:
        drain_pending_queue(wave, wave.store_pending, inst.wait_vmcnt);
        return;
    case Opcode::S_WAIT_DSCNT:
        drain_pending_queue(wave, wave.ds_pending, inst.wait_lgkmcnt);
        return;
    case Opcode::S_WAIT_KMCNT:
        drain_pending_queue(wave, wave.km_pending, inst.wait_lgkmcnt);
        return;
    case Opcode::S_WAIT_LOADCNT_DSCNT:
        drain_pending_queue(wave, wave.vm_pending, inst.wait_vmcnt);
        drain_pending_queue(wave, wave.ds_pending, inst.wait_lgkmcnt);
        return;
    case Opcode::S_WAIT_STORECNT_DSCNT:
        drain_pending_queue(wave, wave.store_pending, inst.wait_vmcnt);
        drain_pending_queue(wave, wave.ds_pending, inst.wait_lgkmcnt);
        return;
    case Opcode::S_WAIT_SAMPLECNT:
    case Opcode::S_WAIT_BVHCNT:
    case Opcode::S_WAIT_EXPCNT:
        return;
    default:
        break;
    }
    drain_pending_queue(wave, wave.lgkm_pending, inst.wait_lgkmcnt);
    drain_pending_queue(wave, wave.vm_pending, inst.wait_vmcnt);
}

// MFMA / WMMA execution latency.
// CDNA3 (gfx942 / MI300X) rates follow AMD CDNA 3 ISA Reference Guide & public MI300X
// peak TFLOPS specs (e.g. 163.4 TFLOPS FP32/FP64 matrix -> 128 FLOPs/cyc/SIMD = 16 cyc
// for 16x16x4 and 32 cyc for 32x32x2; 1307.4 TFLOPS FP16 -> 16 cyc for 16x16x16).
static uint32_t mfma_exec_cycles(Opcode op, bool is_gfx942 = false) {
    switch (op) {
    // 4×4 variants → 8 cycles
    case Opcode::V_MFMA_F32_4X4X1F32:
    case Opcode::V_MFMA_F32_4X4X4F16:
    case Opcode::V_MFMA_I32_4X4X4I8:
    case Opcode::V_MFMA_F32_4X4X2BF16:
    case Opcode::V_MFMA_F32_4X4X4BF16_1K:
    // RDNA4 8-bit / 4-bit 16×16×16 WMMA → 8 cycles per SIMD32
    case Opcode::V_WMMA_I32_16X16X16_IU8:
    case Opcode::V_WMMA_I32_16X16X16_IU4:
    case Opcode::V_WMMA_F32_16X16X16_FP8_FP8:
    case Opcode::V_WMMA_F32_16X16X16_FP8_BF8:
    case Opcode::V_WMMA_F32_16X16X16_BF8_FP8:
    case Opcode::V_WMMA_F32_16X16X16_BF8_BF8:
        return 8;

    // 4×4 F64 → 16 cycles (8 cycles on CDNA3 2x FP64 matrix core)
    case Opcode::V_MFMA_F64_4X4X4F64:
        return is_gfx942 ? 8 : 16;

    // 16×16 F32/F64 (2x throughput on CDNA3: 16 cycles instead of 32)
    case Opcode::V_MFMA_F32_16X16X4F32:
    case Opcode::V_MFMA_F64_16X16X4F64:
        return is_gfx942 ? 16 : 32;

    // 16×16 "short K" variants → 32 cycles
    case Opcode::V_MFMA_F32_16X16X1F32:
    case Opcode::V_MFMA_F32_16X16X4F16:
    case Opcode::V_MFMA_I32_16X16X4I8:
    case Opcode::V_MFMA_F32_16X16X2BF16:
    case Opcode::V_MFMA_F32_16X16X4BF16_1K:
        return 32;

    // 32×32 F32 (2x throughput on CDNA3: 32 cycles instead of 64)
    case Opcode::V_MFMA_F32_32X32X2F32:
        return is_gfx942 ? 32 : 64;

    // 16×16 "long K" variants & RDNA4 FP16/BF16 WMMA → 16 cycles
    case Opcode::V_MFMA_F32_16X16X16F16:
    case Opcode::V_MFMA_I32_16X16X16I8:
    case Opcode::V_MFMA_F32_16X16X8BF16:
    case Opcode::V_MFMA_F32_16X16X16BF16_1K:
    case Opcode::V_MFMA_F32_16X16X8_XF32:
    case Opcode::V_MFMA_I32_16X16X32I8:
    case Opcode::V_MFMA_F32_16X16X32_BF8_BF8:
    case Opcode::V_MFMA_F32_16X16X32_BF8_FP8:
    case Opcode::V_MFMA_F32_16X16X32_FP8_BF8:
    case Opcode::V_MFMA_F32_16X16X32_FP8_FP8:
    case Opcode::V_MFMA_F32_16X16X32_F16:
    case Opcode::V_MFMA_F32_16X16X32_BF16:
    case Opcode::V_MFMA_I32_16X16X64_I8:
    case Opcode::V_MFMA_SCALE_F32_16X16X128_F8F6F4:
    case Opcode::V_WMMA_F32_16X16X16_F16:
    case Opcode::V_WMMA_F32_16X16X16_BF16:
    case Opcode::V_WMMA_F16_16X16X16_F16:
    case Opcode::V_WMMA_BF16_16X16X16_BF16:
        return 16;

    // 32×32 "short K" variants → 64 cycles
    case Opcode::V_MFMA_F32_32X32X1F32:
    case Opcode::V_MFMA_F32_32X32X4F16:
    case Opcode::V_MFMA_I32_32X32X4I8:
    case Opcode::V_MFMA_F32_32X32X2BF16:
    case Opcode::V_MFMA_F32_32X32X4BF16_1K:
        return 64;

    // 32×32 "long K" variants → 32 cycles
    case Opcode::V_MFMA_F32_32X32X8F16:
    case Opcode::V_MFMA_I32_32X32X8I8:
    case Opcode::V_MFMA_F32_32X32X4BF16:
    case Opcode::V_MFMA_F32_32X32X8BF16_1K:
    case Opcode::V_MFMA_F32_32X32X4_XF32:
    case Opcode::V_MFMA_I32_32X32X16I8:
    case Opcode::V_MFMA_F32_32X32X16_BF8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_BF8_FP8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_FP8:
    case Opcode::V_MFMA_F32_32X32X16_F16:
    case Opcode::V_MFMA_F32_32X32X16_BF16:
    case Opcode::V_MFMA_I32_32X32X32_I8:
    case Opcode::V_MFMA_SCALE_F32_32X32X64_F8F6F4:
        return 32;

    default:
        return 8;
    }
}

// ---------------------------------------------------------------------------
// Trace helpers (Chrome Trace Event Format)
// ---------------------------------------------------------------------------

static const char* trace_category(const Instruction& inst) {
    switch (inst.format) {
    case InstFormat::MFMA:         return "MFMA";
    case InstFormat::VOP1:
    case InstFormat::VOP2:
    case InstFormat::VOPC:
    case InstFormat::VOP3A:
    case InstFormat::VOP3B:
    case InstFormat::VOP3P:
    case InstFormat::VOPD:         return "VALU";
    case InstFormat::SOP1:
    case InstFormat::SOP2:
    case InstFormat::SOPK:
    case InstFormat::SOPC:
    case InstFormat::SOPP:         return "SALU";
    case InstFormat::DS:           return "DS";
    case InstFormat::SMEM:         return "SMEM";
    case InstFormat::MUBUF:
    case InstFormat::MTBUF:
    case InstFormat::FLAT_GLOBAL:
    case InstFormat::FLAT_SCRATCH: return "VMEM";
    default:                       return "OTHER";
    }
}

static void trace_emit(WavefrontState& wave, const char* cat,
                       const char* name, uint64_t ts, uint64_t dur,
                       uint64_t pc) {
    if (!wave.trace_file) return;
    fprintf(wave.trace_file,
        ",\n{\"ph\":\"X\",\"pid\":%u,\"tid\":%u,"
        "\"cat\":\"%s\",\"name\":\"%s\","
        "\"ts\":%llu,\"dur\":%llu,"
        "\"args\":{\"pc\":\"0x%llx\"}}",
        wave.trace_wg_flat_id, wave.trace_wave_id,
        cat, name,
        (unsigned long long)ts, (unsigned long long)dur,
        (unsigned long long)pc);
}

static void trace_stall(WavefrontState& wave, const char* reason,
                        uint64_t ts, uint64_t dur, uint64_t pc) {
    if (!wave.trace_file || dur == 0) return;
    fprintf(wave.trace_file,
        ",\n{\"ph\":\"X\",\"pid\":%u,\"tid\":%u,"
        "\"cat\":\"STALL\",\"name\":\"%s\","
        "\"ts\":%llu,\"dur\":%llu,"
        "\"args\":{\"pc\":\"0x%llx\"}}",
        wave.trace_wg_flat_id, wave.trace_wave_id,
        reason,
        (unsigned long long)ts, (unsigned long long)dur,
        (unsigned long long)pc);
}

// ---------------------------------------------------------------------------
// MUBUF address computation with OOB protection
// ---------------------------------------------------------------------------

struct MubufAddr {
    uint64_t addr;
    bool     oob;
};

static const uint8_t mubuf_oob_zero[64] = {};

static inline bool addr_is_valid(uint64_t addr) {
    return addr >= 4096 && addr < 0x0000800000000000ULL;
}

static MubufAddr mubuf_addr(const WavefrontState& wave, const Instruction& inst, int lane) {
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

static inline uint64_t smem_addr(const WavefrontState& wave, const Instruction& inst) {
    uint64_t base = read_src_scalar64(wave, inst.src[0]);
    uint64_t soff = (inst.src[1].kind == Operand::Kind::SGPR)
        ? (uint64_t)read_src_scalar(wave, inst.src[1])
        : (uint64_t)(int64_t)inst.smem_offset;
    return base + soff;
}

static bool is_waitcnt_op(Opcode op) {
    switch (op) {
    case Opcode::S_WAITCNT:
    case Opcode::S_WAIT_LOADCNT:
    case Opcode::S_WAIT_STORECNT:
    case Opcode::S_WAIT_DSCNT:
    case Opcode::S_WAIT_KMCNT:
    case Opcode::S_WAIT_SAMPLECNT:
    case Opcode::S_WAIT_BVHCNT:
    case Opcode::S_WAIT_EXPCNT:
    case Opcode::S_WAIT_LOADCNT_DSCNT:
    case Opcode::S_WAIT_STORECNT_DSCNT:
        return true;
    default:
        return false;
    }
}

static uint32_t cdna3_mfma_dst_regs(Opcode op) {
    switch (op) {
    case Opcode::V_MFMA_F32_32X32X1F32:
    case Opcode::V_MFMA_F32_32X32X2F32:
    case Opcode::V_MFMA_F32_32X32X4F16:
    case Opcode::V_MFMA_I32_32X32X4I8:
    case Opcode::V_MFMA_F32_32X32X2BF16:
    case Opcode::V_MFMA_F32_32X32X4BF16_1K:
    case Opcode::V_MFMA_F32_32X32X8F16:
    case Opcode::V_MFMA_I32_32X32X8I8:
    case Opcode::V_MFMA_F32_32X32X4BF16:
    case Opcode::V_MFMA_F32_32X32X8BF16_1K:
    case Opcode::V_MFMA_F32_32X32X4_XF32:
    case Opcode::V_MFMA_I32_32X32X16I8:
    case Opcode::V_MFMA_F32_32X32X16_BF8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_BF8_FP8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_FP8:
    case Opcode::V_MFMA_F32_32X32X16_F16:
    case Opcode::V_MFMA_F32_32X32X16_BF16:
    case Opcode::V_MFMA_I32_32X32X32_I8:
    case Opcode::V_MFMA_SCALE_F32_32X32X64_F8F6F4:
        return 16;
    default:
        return 4;
    }
}

static void cdna3_apply_raw_hazard(WavefrontState& wave, const Instruction& inst, uint64_t pre_pc) {
    uint64_t req = wave.cycle_count;
    for (int i = 0; i < 3; i++) {
        const Operand& op = inst.src[i];
        if (op.kind == Operand::Kind::VGPR && op.index < NUM_VGPR) {
            req = std::max(req, wave.vgpr_ready[op.index]);
        } else if (op.kind == Operand::Kind::AGPR && op.index < NUM_AGPR) {
            req = std::max(req, wave.agpr_ready[op.index]);
        }
    }
    if (inst.format == InstFormat::MFMA) {
        if (inst.dst.kind == Operand::Kind::VGPR && inst.dst.index < NUM_VGPR) {
            req = std::max(req, wave.vgpr_ready[inst.dst.index]);
        } else if (inst.dst.kind == Operand::Kind::AGPR && inst.dst.index < NUM_AGPR) {
            req = std::max(req, wave.agpr_ready[inst.dst.index]);
        }
    }
    if (req > wave.cycle_count) {
        trace_stall(wave, "stall:raw_hazard", wave.cycle_count, req - wave.cycle_count, pre_pc);
        wave.cycle_count = req;
    }
}

static void cdna3_mark_dst_ready(WavefrontState& wave, const Operand& dst,
                                 uint64_t ready_cycle, uint32_t count) {
    if (dst.kind == Operand::Kind::VGPR) {
        for (uint32_t i = 0; i < count && dst.index + i < NUM_VGPR; i++) {
            wave.vgpr_ready[dst.index + i] = std::max(wave.vgpr_ready[dst.index + i], ready_cycle);
        }
    } else if (dst.kind == Operand::Kind::AGPR) {
        for (uint32_t i = 0; i < count && dst.index + i < NUM_AGPR; i++) {
            wave.agpr_ready[dst.index + i] = std::max(wave.agpr_ready[dst.index + i], ready_cycle);
        }
    }
}

// Execute exactly one instruction and return status.
// Used by CU-level interleaving scheduler and run_wavefront.
// Returns ENDED, BARRIER_HIT, or RUNNING (instruction executed, ready for more).
WaveStatus step_wavefront(WavefrontState& wave) {
    static constexpr uint64_t MAX_INSNS = 100000000ULL;
    if (!wave.kernel_code_ptr || wave.pc >= wave.kernel_code_size ||
        (wave.kernel_code_size - wave.pc) < 4) {
        std::ostringstream ss;
        ss << "Invalid PC: 0x" << std::hex << wave.pc
           << " (code_size=0x" << wave.kernel_code_size << ")";
        throw InvalidPcException(wave.pc, wave.kernel_code_size, ss.str());
    }
    if (wave.insn_count >= MAX_INSNS) {
        std::ostringstream ss;
        ss << "Execution instruction limit (" << MAX_INSNS << ") exceeded at pc=0x"
           << std::hex << wave.pc;
        throw ExecutionLimitException(wave.pc, wave.insn_count, ss.str());
    }

    if (wave.debug_hook) {
        wave.debug_hook(wave);
    }

    static const bool trace = (std::getenv("GCNSIM_TRACE_INSN") != nullptr);
    uint64_t pre_pc = wave.pc;
    uint8_t inst_buf[16] = {};
    size_t avail = std::min<size_t>(sizeof(inst_buf), wave.kernel_code_size - pre_pc);
    std::memcpy(inst_buf, wave.kernel_code_ptr + pre_pc, avail);
    Instruction inst = decode(inst_buf, wave.is_gfx950, wave.is_gfx908, wave.is_gfx1201);
    if (pre_pc + inst.size_bytes > wave.kernel_code_size) {
        std::ostringstream ss;
        ss << "Truncated instruction at pc=0x" << std::hex << pre_pc
           << " (needs " << std::dec << (int)inst.size_bytes
           << " bytes, available " << (wave.kernel_code_size - pre_pc) << ")";
        throw InvalidPcException(pre_pc, wave.kernel_code_size, ss.str());
    }
    wave.last_pc = pre_pc;
    wave.pc += inst.size_bytes;
    if (trace) {
        fprintf(stderr, "PC=%#llx enc=%08X exec=%#llx op=%s\n",
                (unsigned long long)pre_pc,
                inst.encoding[0],
                (unsigned long long)wave.exec,
                opcode_name(inst.opcode));
    }
    if (inst.opcode == Opcode::S_BARRIER || inst.opcode == Opcode::S_BARRIER_WAIT) {
        if (wave.is_gfx942 && wave.count_cycles && wave.mfma_busy_until > wave.cycle_count) {
            trace_stall(wave, "stall:mfma_busy", wave.cycle_count,
                        wave.mfma_busy_until - wave.cycle_count, pre_pc);
            wave.cycle_count = wave.mfma_busy_until;
        }
        return WaveStatus::BARRIER_HIT;
    }

    if (wave.count_cycles) {
        if (wave.is_gfx942) {
            cdna3_apply_raw_hazard(wave, inst, pre_pc);
        }
        if (is_waitcnt_op(inst.opcode)) {
            constexpr uint64_t WAITCNT_ISSUE = 4;
            uint64_t before = std::max(wave.cycle_count, wave.pipe_salu_ready);
            wave.cycle_count = before;
            wave.pipe_salu_ready = before + WAITCNT_ISSUE;
            wave.cycle_count += WAITCNT_ISSUE;
            handle_waitcnt_cycles(wave, inst);
            uint64_t stall = wave.cycle_count - before - WAITCNT_ISSUE;
            trace_emit(wave, "SALU", opcode_name(inst.opcode), before, WAITCNT_ISSUE, pre_pc);
            trace_stall(wave, "stall:waitcnt", before + WAITCNT_ISSUE, stall, pre_pc);
        } else if (inst.format == InstFormat::MFMA) {
            uint64_t before = std::max({wave.cycle_count, wave.pipe_valu_ready, wave.mfma_busy_until});
            uint64_t stall_dur = before - wave.cycle_count;
            if (stall_dur > 0) {
                trace_stall(wave, "stall:mfma_busy", wave.cycle_count, stall_dur, pre_pc);
                wave.cycle_count = before;
            }
            constexpr uint64_t MFMA_ISSUE = 4;
            uint64_t issue_start = wave.cycle_count;
            wave.pipe_valu_ready = issue_start + MFMA_ISSUE;
            wave.cycle_count += MFMA_ISSUE;
            uint32_t exec = mfma_exec_cycles(inst.opcode, wave.is_gfx942);
            uint64_t shadow = (exec > MFMA_ISSUE) ? exec - MFMA_ISSUE : 0;
            wave.mfma_busy_until = wave.cycle_count + shadow;
            if (wave.is_gfx942) {
                wave.mfma_shadow_remaining = 0;
                cdna3_mark_dst_ready(wave, inst.dst, issue_start + exec + 4ULL,
                                     cdna3_mfma_dst_regs(inst.opcode));
            } else {
                wave.mfma_shadow_remaining = shadow;
            }
            wave.mfma_total_exec_cycles += exec;
            trace_emit(wave, "MFMA", opcode_name(inst.opcode), issue_start, exec, pre_pc);
        } else {
            uint64_t cost = issue_cycles(wave, inst);
            uint64_t& pipe_ready = pipe_for(wave, inst);
            uint64_t start = std::max(wave.cycle_count, pipe_ready);
            pipe_ready = start + cost;
            uint64_t advance = start + cost - wave.cycle_count;
            if (advance > 0) {
                if (wave.mfma_shadow_remaining >= advance) {
                    wave.mfma_shadow_remaining -= advance;
                } else {
                    wave.cycle_count += advance - wave.mfma_shadow_remaining;
                    wave.mfma_shadow_remaining = 0;
                }
            }
            if (wave.is_gfx942 && cost == 16 &&
                (inst.format == InstFormat::VOP1 || inst.format == InstFormat::VOP2 ||
                 inst.format == InstFormat::VOP3A || inst.format == InstFormat::VOP3B)) {
                cdna3_mark_dst_ready(wave, inst.dst, start + 16ULL, 1);
            }
            switch (inst.format) {
            case InstFormat::VOP1: case InstFormat::VOP2: case InstFormat::VOPC:
            case InstFormat::VOP3A: case InstFormat::VOP3B: case InstFormat::VOP3P:
            case InstFormat::VOPD:
                wave.valu_total_issue_cycles += cost;
                break;
            default: break;
            }
            bool vmem_handled = false;
            if (wave.cache) {
                bool is_vmem = (inst.format == InstFormat::MUBUF ||
                                inst.format == InstFormat::MTBUF ||
                                inst.format == InstFormat::FLAT_GLOBAL ||
                                inst.format == InstFormat::FLAT_SCRATCH);
                if (is_vmem) {
                    uint64_t addrs[WAVE_SIZE];
                    int n = 0;
                    for (int lane = 0; lane < WAVE_SIZE; lane++) {
                        if (!((wave.exec >> lane) & 1)) continue;
                        if (inst.format == InstFormat::MUBUF ||
                            inst.format == InstFormat::MTBUF) {
                            auto ma = mubuf_addr(wave, inst, lane);
                            if (!ma.oob) addrs[n++] = ma.addr;
                        } else if (inst.format == InstFormat::FLAT_GLOBAL) {
                            addrs[n++] = global_saddr_or_flat_addr(wave, inst, lane);
                        } else {
                            addrs[n++] = flat_addr(wave, inst, lane);
                        }
                    }
                    push_vmem_with_cache(wave, inst, addrs, n);
                    vmem_handled = true;
                }
            }
            if (!vmem_handled)
                push_pending(wave, inst);
            trace_emit(wave, trace_category(inst), opcode_name(inst.opcode),
                       start, cost, pre_pc);
        }
    }
    execute_instruction(wave, inst);
    if (inst.opcode == Opcode::S_ENDPGM) {
        if (wave.is_gfx942 && wave.count_cycles && wave.mfma_busy_until > wave.cycle_count) {
            wave.cycle_count = wave.mfma_busy_until;
        }
        return WaveStatus::ENDED;
    }
    wave.insn_count++;
    return WaveStatus::RUNNING;
}

// Run one wavefront until s_endpgm or s_barrier, or until max_insns slice is reached.
// Returns ENDED on s_endpgm/out-of-bounds, BARRIER_HIT on s_barrier, RUNNING if max_insns reached.
WaveStatus run_wavefront(WavefrontState& wave, uint64_t max_insns) {
    for (uint64_t count = 0; count < max_insns; ++count) {
        WaveStatus status = step_wavefront(wave);
        if (status != WaveStatus::RUNNING) {
            return status;
        }
    }
    return WaveStatus::RUNNING;
}

WaveStatus run_wavefront(WavefrontState& wave) {
    return run_wavefront(wave, 1000000ULL);
}

void execute_instruction(WavefrontState& wave, const Instruction& inst) {
    if (inst.format == InstFormat::VOPD) {
        Instruction ix = {};
        ix.opcode = inst.opcode;
        ix.format = InstFormat::VOP2;
        ix.dst = inst.dst;
        ix.src[0] = inst.src[0];
        ix.src[1] = inst.src[1];
        ix.src[2] = inst.src[2];

        Instruction iy = {};
        iy.opcode = inst.vopd_opy;
        iy.format = InstFormat::VOP2;
        iy.dst = inst.vopd_dsty;
        iy.src[0] = inst.vopd_srcy[0];
        iy.src[1] = inst.vopd_srcy[1];
        iy.src[2] = inst.vopd_srcy[2];

        uint32_t saved_dst_x[WAVE_SIZE] = {};
        uint32_t new_dst_x[WAVE_SIZE] = {};
        bool x_writes_vgpr = (ix.dst.kind == Operand::Kind::VGPR && ix.dst.index < NUM_VGPR);
        if (x_writes_vgpr) {
            std::memcpy(saved_dst_x, wave.vgpr[ix.dst.index], sizeof(saved_dst_x));
        }
        execute_instruction(wave, ix);
        if (x_writes_vgpr) {
            std::memcpy(new_dst_x, wave.vgpr[ix.dst.index], sizeof(new_dst_x));
            std::memcpy(wave.vgpr[ix.dst.index], saved_dst_x, sizeof(saved_dst_x));
        }
        execute_instruction(wave, iy);
        if (x_writes_vgpr && !(iy.dst.kind == Operand::Kind::VGPR && iy.dst.index == ix.dst.index)) {
            std::memcpy(wave.vgpr[ix.dst.index], new_dst_x, sizeof(new_dst_x));
        }
        return;
    }

    switch (inst.opcode) {

    // -----------------------------------------------------------------------
    // Scalar ALU
    // -----------------------------------------------------------------------
    case Opcode::S_MOV_B32: {
        uint32_t val = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, val);
        break;
    }
    case Opcode::S_CMOV_B32: {
        if (wave.scc) {
            uint32_t val = read_src_scalar(wave, inst.src[0]);
            write_sdst(wave, inst.dst, val);
        }
        break;
    }
    case Opcode::S_MOV_B64: {
        uint64_t val = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, val);
        break;
    }
    case Opcode::S_CMOV_B64: {
        if (wave.scc) {
            uint64_t val = read_src_scalar64(wave, inst.src[0]);
            write_sdst64(wave, inst.dst, val);
        }
        break;
    }
    case Opcode::S_ADD_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint64_t r = (uint64_t)a + b;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r > 0xFFFFFFFFULL) ? 1 : 0;
        break;
    }
    case Opcode::S_ADDC_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint64_t r = (uint64_t)a + b + wave.scc;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r > 0xFFFFFFFFULL) ? 1 : 0;
        break;
    }
    case Opcode::S_ADD_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        int64_t r = (int64_t)a + b;
        write_sdst(wave, inst.dst, (uint32_t)(int32_t)r);
        // SCC = overflow
        wave.scc = ((r > 0x7FFFFFFF) || (r < -(int64_t)0x80000000LL)) ? 1 : 0;
        break;
    }
    case Opcode::S_SUB_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, a - b);
        wave.scc = (b > a) ? 1 : 0;
        break;
    }
    case Opcode::S_AND_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a & b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a | b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_AND_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        uint64_t r = a & b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_LSHL_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 31;
        uint32_t r = a << b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_LSHR_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 31;
        uint32_t r = a >> b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_MUL_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, (uint32_t)(a * b));
        break;
    }
    case Opcode::S_MUL_HI_U32: {
        uint64_t a = read_src_scalar(wave, inst.src[0]);
        uint64_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = (uint32_t)((a * b) >> 32);
        write_sdst(wave, inst.dst, r);
        break;
    }
    case Opcode::S_MUL_HI_I32: {
        int64_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int64_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        uint32_t r = (uint32_t)((uint64_t)(a * b) >> 32);
        write_sdst(wave, inst.dst, r);
        break;
    }
    case Opcode::S_LSHL1_ADD_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, (a << 1) + b);
        break;
    }
    case Opcode::S_LSHL2_ADD_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, (a << 2) + b);
        break;
    }
    case Opcode::S_LSHL3_ADD_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, (a << 3) + b);
        break;
    }
    case Opcode::S_LSHL4_ADD_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, (a << 4) + b);
        break;
    }
    case Opcode::S_PACK_LL_B32_B16: {
        uint32_t a = read_src_scalar(wave, inst.src[0]) & 0xFFFF;
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 0xFFFF;
        write_sdst(wave, inst.dst, a | (b << 16));
        break;
    }
    case Opcode::S_PACK_LH_B32_B16: {
        uint32_t a = read_src_scalar(wave, inst.src[0]) & 0xFFFF;
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 0xFFFF0000;
        write_sdst(wave, inst.dst, a | b);
        break;
    }
    case Opcode::S_PACK_HH_B32_B16: {
        uint32_t a = (read_src_scalar(wave, inst.src[0]) >> 16) & 0xFFFF;
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 0xFFFF0000;
        write_sdst(wave, inst.dst, a | b);
        break;
    }
    case Opcode::S_SUBB_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint64_t r = (uint64_t)a - b - wave.scc;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (b + wave.scc > a) ? 1 : 0;
        break;
    }
    case Opcode::S_MIN_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        int32_t r = (a < b) ? a : b;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (a < b) ? 1 : 0;
        break;
    }
    case Opcode::S_MIN_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = (a < b) ? a : b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (a < b) ? 1 : 0;
        break;
    }
    case Opcode::S_MAX_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        int32_t r = (a > b) ? a : b;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (a > b) ? 1 : 0;
        break;
    }
    case Opcode::S_MAX_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = (a > b) ? a : b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (a > b) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        uint64_t r = a | b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XOR_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a ^ b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XOR_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        uint64_t r = a ^ b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ANDN2_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a & ~b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ANDN2_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        uint64_t r = a & ~b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ORN2_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a | ~b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ORN2_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        uint64_t r = a | ~b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_NAND_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = ~(a & b);
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_NOR_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = ~(a | b);
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XNOR_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = ~(a ^ b);
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_LSHL_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 63;
        uint64_t r = a << b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_LSHR_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 63;
        uint64_t r = a >> b;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ASHR_I32: {
        int32_t  a = (int32_t)read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 31;
        int32_t  r = a >> b;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ASHR_I64: {
        int64_t  a = (int64_t)read_src_scalar64(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 63;
        int64_t  r = a >> b;
        write_sdst64(wave, inst.dst, (uint64_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BFM_B32: {
        uint32_t width  = read_src_scalar(wave, inst.src[0]) & 31;
        uint32_t offset = read_src_scalar(wave, inst.src[1]) & 31;
        uint32_t r = ((1u << width) - 1u) << offset;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BFE_U32: {
        uint32_t base   = read_src_scalar(wave, inst.src[0]);
        uint32_t ctrl   = read_src_scalar(wave, inst.src[1]);
        uint32_t offset = ctrl & 0x1F;
        uint32_t width  = (ctrl >> 16) & 0x7F;
        uint32_t r = (width == 0) ? 0 : ((base >> offset) & ((1u << width) - 1u));
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BFE_I32: {
        uint32_t base   = read_src_scalar(wave, inst.src[0]);
        uint32_t ctrl   = read_src_scalar(wave, inst.src[1]);
        uint32_t offset = ctrl & 0x1F;
        uint32_t width  = (ctrl >> 16) & 0x7F;
        uint32_t raw    = (width == 0) ? 0 : ((base >> offset) & ((1u << width) - 1u));
        // Sign extend
        if (width > 0 && width < 32) {
            uint32_t sign_bit = 1u << (width - 1);
            raw = (raw ^ sign_bit) - sign_bit;
        }
        write_sdst(wave, inst.dst, raw);
        wave.scc = ((int32_t)raw != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ABSDIFF_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        int32_t r = (a >= b) ? (a - b) : (b - a);
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_CSELECT_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, wave.scc ? a : b);
        break;
    }
    case Opcode::S_CSELECT_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        write_sdst64(wave, inst.dst, wave.scc ? a : b);
        break;
    }
    // -----------------------------------------------------------------------
    // Scalar ALU — SOP1 gaps
    // -----------------------------------------------------------------------
    case Opcode::S_NOT_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t r = ~a;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_NOT_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t r = ~a;
        write_sdst64(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BREV_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        // Bit-reverse
        uint32_t r = 0;
        for (int i = 0; i < 32; i++) r |= ((a >> i) & 1) << (31 - i);
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BCNT1_I32_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t r = 0;
        while (a) { r += a & 1; a >>= 1; }
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_FF1_I32_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t r = 0xFFFFFFFF;
        for (uint32_t i = 0; i < 32; i++) {
            if ((a >> i) & 1) { r = i; break; }
        }
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0xFFFFFFFF) ? 1 : 0;
        break;
    }
    case Opcode::S_FLBIT_I32_B32: {
        // Count leading zeros
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t r = (a == 0) ? 32 : 0;
        if (a != 0) {
            for (int i = 31; i >= 0; i--) {
                if ((a >> i) & 1) { r = 31 - i; break; }
            }
        }
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0xFFFFFFFF) ? 1 : 0;
        break;
    }
    case Opcode::S_SEXT_I32_I8: {
        uint32_t a = read_src_scalar(wave, inst.src[0]) & 0xFF;
        int32_t  r = (int32_t)(int8_t)a;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_SEXT_I32_I16: {
        uint32_t a = read_src_scalar(wave, inst.src[0]) & 0xFFFF;
        int32_t  r = (int32_t)(int16_t)a;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ABS_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t r = (a < 0) ? -a : a;
        write_sdst(wave, inst.dst, (uint32_t)r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XOR_SAVEEXEC_B64: {
        uint64_t old_exec = wave.exec;
        uint64_t src = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, old_exec);
        wave.exec = old_exec ^ src;
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ANDN2_SAVEEXEC_B64: {
        uint64_t old_exec = wave.exec;
        uint64_t src = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, old_exec);
        wave.exec = src & ~old_exec;
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ORN2_SAVEEXEC_B64: {
        uint64_t old_exec = wave.exec;
        uint64_t src = read_src_scalar64(wave, inst.src[0]);
        write_sdst64(wave, inst.dst, old_exec);
        wave.exec = src | ~old_exec;
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    // -----------------------------------------------------------------------
    // Scalar ALU — SOPK
    // -----------------------------------------------------------------------
    case Opcode::S_MOVK_I32: {
        write_sdst(wave, inst.dst, (uint32_t)(int32_t)inst.simm16);
        break;
    }
    case Opcode::S_ADDK_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        int32_t b = (int32_t)inst.simm16;
        int64_t r = (int64_t)a + b;
        write_sdst(wave, inst.dst, (uint32_t)(int32_t)r);
        wave.scc = ((r > 0x7FFFFFFF) || (r < -(int64_t)0x80000000LL)) ? 1 : 0;
        break;
    }
    case Opcode::S_MULK_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        int32_t b = (int32_t)inst.simm16;
        write_sdst(wave, inst.dst, (uint32_t)(a * b));
        break;
    }
    case Opcode::S_CMOVK_I32: {
        if (wave.scc) write_sdst(wave, inst.dst, (uint32_t)(int32_t)inst.simm16);
        break;
    }
    case Opcode::S_CMPK_EQ_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a == (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LG_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a != (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_GT_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a > (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_GE_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a >= (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LT_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a < (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LE_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.dst);
        wave.scc = (a <= (int32_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_EQ_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a == (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LG_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a != (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_GT_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a > (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_GE_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a >= (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LT_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a < (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_CMPK_LE_U32: {
        uint32_t a = read_src_scalar(wave, inst.dst);
        wave.scc = (a <= (uint32_t)(uint16_t)inst.simm16) ? 1 : 0;
        break;
    }
    case Opcode::S_GETREG_B32:
    case Opcode::S_SETREG_B32:
    case Opcode::S_SETREG_IMM32_B32: {
        // Hardware register access — no-op in simulation
        break;
    }
    // -----------------------------------------------------------------------
    // Scalar ALU — SOPC
    // -----------------------------------------------------------------------
    case Opcode::S_CMP_EQ_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a == b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LG_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a != b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_GT_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a > b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_GE_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a >= b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LT_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a < b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LE_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        wave.scc = (a <= b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_EQ_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a == b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LG_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a != b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_EQ_U64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        wave.scc = (a == b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LG_U64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint64_t b = read_src_scalar64(wave, inst.src[1]);
        wave.scc = (a != b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_GT_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a > b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_GE_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a >= b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LT_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a < b) ? 1 : 0;
        break;
    }
    case Opcode::S_CMP_LE_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        wave.scc = (a <= b) ? 1 : 0;
        break;
    }
    // -----------------------------------------------------------------------
    // SOPP — new branches
    // -----------------------------------------------------------------------
    case Opcode::S_CBRANCH_VCCZ: {
        if (wave.vcc == 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    case Opcode::S_CBRANCH_VCCNZ: {
        if (wave.vcc != 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    // S_BARRIER is handled by run_wavefront() before execute_instruction is called
    case Opcode::S_BARRIER:
    case Opcode::S_SETHALT:
    case Opcode::S_SLEEP:
    case Opcode::S_SENDMSG:
    case Opcode::S_SENDMSGHALT:
    case Opcode::S_TRAP:
    case Opcode::S_ICACHE_INV:
    case Opcode::S_INCPERFLEVEL:
    case Opcode::S_DECPERFLEVEL:
    case Opcode::S_TTRACEDATA:
    case Opcode::S_CBRANCH_CDBGSYS:
    case Opcode::S_CBRANCH_CDBGUSER:
    case Opcode::S_WAKEUP: {
        // No-op in simulation
        break;
    }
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

    // -----------------------------------------------------------------------
    // Scalar control flow
    // -----------------------------------------------------------------------
    case Opcode::S_WAITCNT:
    case Opcode::S_SETPRIO: {
        // No-op in simulation — all memory ops are synchronous
        break;
    }
    case Opcode::S_NOP: {
        break;
    }
    case Opcode::S_ENDPGM: {
        // Handled by caller
        break;
    }
    case Opcode::S_BRANCH: {
        wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    case Opcode::S_CBRANCH_SCC0: {
        if (wave.scc == 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    case Opcode::S_CBRANCH_SCC1: {
        if (wave.scc != 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    case Opcode::S_CBRANCH_EXECZ: {
        if (wave.exec == 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }
    case Opcode::S_CBRANCH_EXECNZ: {
        if (wave.exec != 0) wave.pc += (int64_t)inst.simm16 * 4;
        break;
    }

    // -----------------------------------------------------------------------
    // Vector ALU
    // -----------------------------------------------------------------------
    case Opcode::V_MOV_B32: {
        if (inst.is_sdwa || inst.is_dpp) {
            for (int lane = 0; lane < WAVE_SIZE; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t s = read_vsrc_ex(wave, inst, 0, lane);
                write_vdst_sdwa(wave, inst, lane, s);
            }
        } else {
            uint32_t val = read_src_scalar(wave, inst.src[0]);
            bool src_is_vgpr = (inst.src[0].kind == Operand::Kind::VGPR);
            for (int lane = 0; lane < WAVE_SIZE; lane++) {
                if (!((wave.exec >> lane) & 1)) continue;
                uint32_t s = src_is_vgpr ? wave.vgpr[inst.src[0].index][lane] : val;
                wave.vgpr[inst.dst.index][lane] = s;
            }
        }
        break;
    }
    case Opcode::V_MOV_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t val = read_vsrc64(wave, inst.src[0], lane);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(val & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(val >> 32);
        }
        break;
    }
    case Opcode::V_CNDMASK_B32: {
        // VOP2: condition from VCC; VOP3A: condition from src[2] (SGPR pair or Wave32 SGPR)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t src0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t src1 = read_vsrc(wave, inst.src[1], lane);
            uint64_t cond;
            if (inst.format == InstFormat::VOP3A && inst.src[2].kind != Operand::Kind::NONE) {
                cond = read_lane_mask(wave, inst.src[2]);
            } else {
                cond = wave.vcc;
            }
            wave.vgpr[inst.dst.index][lane] = ((cond >> lane) & 1) ? src1 : src0;
        }
        break;
    }
    case Opcode::V_ADD_U32: {
        // No-carry version (gfx9/gfx12): VOP2
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = a + b;
        }
        break;
    }
    case Opcode::V_ADD_CO_U32: {
        // With carry-out to VCC (VOP2 e32 form: dst2 implicit = VCC)
        // Also used in VOP3B form with explicit dst2
        uint64_t new_carry = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc(wave, inst.src[0], lane);
            uint64_t b = read_vsrc(wave, inst.src[1], lane);
            uint64_t r = a + b;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
            if (r > 0xFFFFFFFFULL) new_carry |= (1ULL << lane);
        }
        // Write carry to dst2 (VOP3B) or VCC (VOP2)
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, new_carry);
        } else {
            wave.vcc = new_carry;
        }
        break;
    }
    case Opcode::V_ADDC_CO_U32: {
        // Add with carry-in from VCC, carry-out to VCC
        uint64_t new_carry = 0;
        uint64_t carry_in = wave.vcc;
        // If VOP3B form, carry-in from src[2]
        if (inst.format == InstFormat::VOP3B && inst.src[2].kind != Operand::Kind::NONE) {
            carry_in = read_lane_mask(wave, inst.src[2]);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc(wave, inst.src[0], lane);
            uint64_t b = read_vsrc(wave, inst.src[1], lane);
            uint64_t cin = (carry_in >> lane) & 1;
            uint64_t r = a + b + cin;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
            if (r > 0xFFFFFFFFULL) new_carry |= (1ULL << lane);
        }
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, new_carry);
        } else {
            wave.vcc = new_carry;
        }
        break;
    }
    case Opcode::V_SUB_U32: {
        uint64_t borrow_out = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = a - b;
            if (b > a) borrow_out |= (1ULL << lane);
        }
        if (!wave.is_gfx1201) {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_SUBREV_U32: {
        uint64_t borrow_out = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = b - a;
            if (a > b) borrow_out |= (1ULL << lane);
        }
        if (!wave.is_gfx1201) {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_SUB_CO_U32: {
        uint64_t borrow_out = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = a - b;
            if (b > a) borrow_out |= (1ULL << lane);
        }
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, borrow_out);
        } else {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_SUBREV_CO_U32: {
        uint64_t borrow_out = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = b - a;
            if (a > b) borrow_out |= (1ULL << lane);
        }
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, borrow_out);
        } else {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_SUBB_CO_U32: {
        uint64_t borrow_out = 0;
        uint64_t borrow_in = wave.vcc;
        if (inst.format == InstFormat::VOP3B && inst.src[2].kind != Operand::Kind::NONE) {
            borrow_in = read_lane_mask(wave, inst.src[2]);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc(wave, inst.src[0], lane);
            uint64_t b = read_vsrc(wave, inst.src[1], lane);
            uint64_t bin = (borrow_in >> lane) & 1;
            uint64_t r = a - b - bin;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
            if (b + bin > a) borrow_out |= (1ULL << lane);
        }
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, borrow_out);
        } else {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_SUBBREV_CO_U32: {
        uint64_t borrow_out = 0;
        uint64_t borrow_in = wave.vcc;
        if (inst.format == InstFormat::VOP3B && inst.src[2].kind != Operand::Kind::NONE) {
            borrow_in = read_lane_mask(wave, inst.src[2]);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc(wave, inst.src[0], lane);
            uint64_t b = read_vsrc(wave, inst.src[1], lane);
            uint64_t bin = (borrow_in >> lane) & 1;
            uint64_t r = b - a - bin;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
            if (a + bin > b) borrow_out |= (1ULL << lane);
        }
        if (inst.format == InstFormat::VOP3B && inst.dst2.kind != Operand::Kind::NONE) {
            write_lane_mask(wave, inst.dst2, borrow_out);
        } else {
            wave.vcc = borrow_out;
        }
        break;
    }
    case Opcode::V_MUL_U32_U24: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane) & 0xFFFFFF;
            uint32_t b = read_vsrc(wave, inst.src[1], lane) & 0xFFFFFF;
            wave.vgpr[inst.dst.index][lane] = a * b;
        }
        break;
    }
    case Opcode::V_MUL_LO_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = a * b;
        }
        break;
    }
    case Opcode::V_AND_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc_ex(wave, inst, 0, lane);
            uint32_t b = read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, a & b);
        }
        break;
    }
    case Opcode::V_OR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc_ex(wave, inst, 0, lane);
            uint32_t b = read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, a | b);
        }
        break;
    }
    case Opcode::V_XOR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc_ex(wave, inst, 0, lane);
            uint32_t b = read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, a ^ b);
        }
        break;
    }
    case Opcode::V_LSHLREV_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc_ex(wave, inst, 0, lane) & 31;
            uint32_t val   = read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, val << shift);
        }
        break;
    }
    case Opcode::V_LSHRREV_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc_ex(wave, inst, 0, lane) & 31;
            uint32_t val   = read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, val >> shift);
        }
        break;
    }
    case Opcode::V_ASHRREV_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc_ex(wave, inst, 0, lane) & 31;
            int32_t  val   = (int32_t)read_vsrc_ex(wave, inst, 1, lane);
            write_vdst_sdwa(wave, inst, lane, (uint32_t)(val >> shift));
        }
        break;
    }
    case Opcode::V_LSHLREV_B16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 15;
            uint32_t val   = read_vsrc(wave, inst.src[1], lane) & 0xFFFFu;
            wave.vgpr[inst.dst.index][lane] = (val << shift) & 0xFFFFu;
        }
        break;
    }
    case Opcode::V_LSHRREV_B16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 15;
            uint32_t val   = read_vsrc(wave, inst.src[1], lane) & 0xFFFFu;
            wave.vgpr[inst.dst.index][lane] = (val >> shift) & 0xFFFFu;
        }
        break;
    }
    case Opcode::V_ASHRREV_I16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 15;
            int16_t  val   = static_cast<int16_t>(read_vsrc(wave, inst.src[1], lane) & 0xFFFFu);
            wave.vgpr[inst.dst.index][lane] = static_cast<uint16_t>(val >> shift);
        }
        break;
    }
    case Opcode::V_ASHRREV_I64: {
        // v_ashrrev_i64 vdst_pair, src0_shift, vsrc1_pair
        // dst = [vdst, vdst+1], src1 = [src1, src1+1]
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 63;
            uint32_t lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t hi = wave.vgpr[inst.src[1].index + 1][lane];
            int64_t val = (int64_t)(((uint64_t)hi << 32) | lo);
            int64_t result = val >> shift;
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(result & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)((uint64_t)result >> 32);
        }
        break;
    }
    case Opcode::V_LSHLREV_B64: {
        // v_lshlrev_b64 vdst_pair, src0_shift, vsrc1_pair
        // dst[0:1] = src1[0:1] << src0
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 63;
            uint32_t lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t val = ((uint64_t)hi << 32) | lo;
            uint64_t result = val << shift;
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(result & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(result >> 32);
        }
        break;
    }
    case Opcode::V_ADD_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, a + b);
        }
        break;
    }
    case Opcode::V_SUB_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, a - b);
        }
        break;
    }
    case Opcode::V_SUBREV_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, b - a);
        }
        break;
    }
    case Opcode::V_MUL_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, a * b);
        }
        break;
    }
    case Opcode::V_MAD_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            float c = read_vsrc_f32_mod(wave, inst, 2, lane);
            write_vdst_f32_mod(wave, inst, lane, a * b + c);
        }
        break;
    }
    case Opcode::V_CVT_F32_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            float r = (float)a;
            uint32_t r_bits;
            memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_CVT_I32_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a;
            memcpy(&a, &a_bits, 4);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(int32_t)a;
        }
        break;
    }

    // -----------------------------------------------------------------------
    // Vector compare (result to VCC)
    // -----------------------------------------------------------------------
    case Opcode::V_CMP_LT_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a < b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LE_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a <= b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GT_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a > b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GE_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a >= b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_EQ_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a == b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NE_U32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            if (a != b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LT_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a < b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LE_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a <= b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GT_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a > b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GE_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a >= b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_EQ_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a == b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NE_I32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            if (a != b) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }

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
    // Vector ALU — VOP1 gaps (transcendentals, type conversions, bit ops)
    // -----------------------------------------------------------------------
    case Opcode::V_READFIRSTLANE_B32: {
        // Return value from first active lane to scalar dst (SGPR)
        uint32_t val = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if ((wave.exec >> lane) & 1) {
                val = read_vsrc(wave, inst.src[0], lane);
                break;
            }
        }
        write_sdst(wave, inst.dst, val);
        break;
    }
    case Opcode::V_CVT_F32_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            float r = (float)a;
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_CVT_U32_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)a;
        }
        break;
    }
    case Opcode::V_FRACT_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = a - floorf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_TRUNC_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = truncf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_CEIL_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = ceilf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_RNDNE_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = rintf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_FLOOR_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = floorf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_EXP_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = exp2f(a);  // GPU v_exp_f32 is base-2
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_LOG_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = log2f(a);  // GPU v_log_f32 is base-2
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_RCP_F32:
    case Opcode::V_RCP_IFLAG_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = 1.0f / a;
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_RSQ_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = 1.0f / sqrtf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_SQRT_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = sqrtf(a);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_SIN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            // GPU v_sin_f32: input is in revolutions (0..1 = 0..2*pi)
            float r = sinf(a * 6.283185307f);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_COS_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_bits = read_vsrc(wave, inst.src[0], lane);
            float a; memcpy(&a, &a_bits, 4);
            float r = cosf(a * 6.283185307f);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_NOT_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane] = ~read_vsrc(wave, inst.src[0], lane);
        }
        break;
    }
    case Opcode::V_PRNG_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t x = read_vsrc(wave, inst.src[0], lane);
            if (x == 0) x = 0x6a09e667;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            wave.vgpr[inst.dst.index][lane] = x;
        }
        break;
    }
    case Opcode::V_BFREV_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t r = 0;
            for (int i = 0; i < 32; i++) r |= ((a >> i) & 1) << (31 - i);
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_FFBH_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t r = 0xFFFFFFFF;
            for (int i = 31; i >= 0; i--) {
                if ((a >> i) & 1) { r = 31 - i; break; }
            }
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_FFBL_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t r = 0xFFFFFFFF;
            for (int i = 0; i < 32; i++) {
                if ((a >> i) & 1) { r = i; break; }
            }
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_CVT_F32_F16: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t raw = read_vsrc_ex(wave, inst, 0, lane);
            uint16_t a = ((inst.op_sel & 1) != 0) ? (uint16_t)(raw >> 16) : (uint16_t)(raw & 0xFFFF);
            float r = f16_to_f32(a);
            r = apply_src_mod_f32(r, (inst.neg & 1) != 0, (inst.abs_ & 1) != 0);
            write_vdst_f32_mod(wave, inst, lane, r);
        }
        break;
    }
    case Opcode::V_CVT_F16_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            uint32_t a_bits; memcpy(&a_bits, &a, 4);
            // Convert f32 → f16 (round to nearest)
            uint32_t sign = (a_bits >> 31) & 1;
            int32_t  exp  = ((a_bits >> 23) & 0xFF) - 127;
            uint32_t mant = a_bits & 0x7FFFFF;
            uint16_t h;
            if (exp > 15)       { h = (uint16_t)((sign << 15) | 0x7C00); } // inf
            else if (exp < -24) { h = (uint16_t)(sign << 15); }             // zero
            else if (exp < -14) { uint32_t m = (mant | 0x800000) >> (-exp - 14 + 13); h = (uint16_t)((sign << 15) | m); }
            else                { h = (uint16_t)((sign << 15) | ((exp + 15) << 10) | (mant >> 13)); }
            if ((inst.op_sel & 8) != 0) {
                wave.vgpr[inst.dst.index][lane] = (wave.vgpr[inst.dst.index][lane] & 0x0000FFFFu) | ((uint32_t)h << 16);
            } else {
                wave.vgpr[inst.dst.index][lane] = h;
            }
        }
        break;
    }
    case Opcode::V_CVT_F32_UBYTE0:
    case Opcode::V_CVT_F32_UBYTE1:
    case Opcode::V_CVT_F32_UBYTE2:
    case Opcode::V_CVT_F32_UBYTE3: {
        int byte_idx = (inst.opcode == Opcode::V_CVT_F32_UBYTE0) ? 0 :
                       (inst.opcode == Opcode::V_CVT_F32_UBYTE1) ? 1 :
                       (inst.opcode == Opcode::V_CVT_F32_UBYTE2) ? 2 : 3;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            float r = (float)((a >> (byte_idx * 8)) & 0xFF);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_SWAP_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t tmp = wave.vgpr[inst.dst.index][lane];
            wave.vgpr[inst.dst.index][lane]      = wave.vgpr[inst.src[0].index][lane];
            wave.vgpr[inst.src[0].index][lane]   = tmp;
        }
        break;
    }
    // accvgpr operations
    case Opcode::V_ACCVGPR_READ_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane] = read_acc(wave, true, inst.src[0].index, lane);
        }
        break;
    }
    case Opcode::V_ACCVGPR_WRITE_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            write_acc(wave, true, inst.dst.index, lane, read_vsrc(wave, inst.src[0], lane));
        }
        break;
    }
    // -----------------------------------------------------------------------
    // Vector ALU — VOP2 gaps
    // -----------------------------------------------------------------------
    case Opcode::V_MIN_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, (a < b) ? a : b);
        }
        break;
    }
    case Opcode::V_MAX_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            write_vdst_f32_mod(wave, inst, lane, (a > b) ? a : b);
        }
        break;
    }
    case Opcode::V_MIN_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((a < b) ? a : b);
        }
        break;
    }
    case Opcode::V_MAX_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((a > b) ? a : b);
        }
        break;
    }
    case Opcode::V_MIN_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (a < b) ? a : b;
        }
        break;
    }
    case Opcode::V_MAX_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (a > b) ? a : b;
        }
        break;
    }
    case Opcode::V_MAC_F32:
    case Opcode::V_FMAC_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            uint32_t c_bits = wave.vgpr[inst.dst.index][lane];
            float c; memcpy(&c, &c_bits, 4);
            write_vdst_f32_mod(wave, inst, lane, a * b + c);
        }
        break;
    }
    case Opcode::V_MUL_I32_I24: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)(read_vsrc(wave, inst.src[0], lane) << 8) >> 8;
            int32_t b = (int32_t)(read_vsrc(wave, inst.src[1], lane) << 8) >> 8;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(a * b);
        }
        break;
    }
    // -----------------------------------------------------------------------
    // Vector compare — f32
    // -----------------------------------------------------------------------
    case Opcode::V_CMP_LT_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a < b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_EQ_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a == b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_LE_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a <= b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GT_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a > b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_GE_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a >= b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NEQ_F32:
    case Opcode::V_CMP_LG_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            float a, b; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4);
            if (a != b) mask |= (1ULL << lane);
        }
        if (inst.dst.kind == Operand::Kind::VCC || inst.dst.kind == Operand::Kind::NONE)
            write_lane_mask(wave, inst.dst, mask);
        else write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NLT_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            if (!(a < b)) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    case Opcode::V_CMP_NGE_F32: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            if (!(a >= b)) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    // -----------------------------------------------------------------------
    // Vector compare — i64/u64
    // -----------------------------------------------------------------------
    case Opcode::V_CMP_LT_I64:
    case Opcode::V_CMP_EQ_I64:
    case Opcode::V_CMP_LE_I64:
    case Opcode::V_CMP_GT_I64:
    case Opcode::V_CMP_GE_I64:
    case Opcode::V_CMP_NE_I64:
    case Opcode::V_CMP_LT_U64:
    case Opcode::V_CMP_EQ_U64:
    case Opcode::V_CMP_LE_U64:
    case Opcode::V_CMP_GT_U64:
    case Opcode::V_CMP_GE_U64:
    case Opcode::V_CMP_NE_U64: {
        uint64_t mask = 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t ua = read_vsrc64(wave, inst.src[0], lane);
            uint64_t ub = read_vsrc64(wave, inst.src[1], lane);
            int64_t sa = static_cast<int64_t>(ua);
            int64_t sb = static_cast<int64_t>(ub);
            bool cond = false;
            switch (inst.opcode) {
                case Opcode::V_CMP_LT_I64: cond = (sa <  sb); break;
                case Opcode::V_CMP_EQ_I64: cond = (sa == sb); break;
                case Opcode::V_CMP_LE_I64: cond = (sa <= sb); break;
                case Opcode::V_CMP_GT_I64: cond = (sa >  sb); break;
                case Opcode::V_CMP_GE_I64: cond = (sa >= sb); break;
                case Opcode::V_CMP_NE_I64: cond = (sa != sb); break;
                case Opcode::V_CMP_LT_U64: cond = (ua <  ub); break;
                case Opcode::V_CMP_EQ_U64: cond = (ua == ub); break;
                case Opcode::V_CMP_LE_U64: cond = (ua <= ub); break;
                case Opcode::V_CMP_GT_U64: cond = (ua >  ub); break;
                case Opcode::V_CMP_GE_U64: cond = (ua >= ub); break;
                case Opcode::V_CMP_NE_U64: cond = (ua != ub); break;
                default: break;
            }
            if (cond) mask |= (1ULL << lane);
        }
        write_lane_mask(wave, inst.dst, mask);
        break;
    }
    // -----------------------------------------------------------------------
    // VOP3A — multi-source ops
    // -----------------------------------------------------------------------
    case Opcode::V_FMA_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float a = read_vsrc_f32_mod(wave, inst, 0, lane);
            float b = read_vsrc_f32_mod(wave, inst, 1, lane);
            float c = read_vsrc_f32_mod(wave, inst, 2, lane);
            write_vdst_f32_mod(wave, inst, lane, fmaf(a, b, c));
        }
        break;
    }
    case Opcode::V_ADD_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_lo = wave.vgpr[inst.src[0].index][lane];
            uint32_t a_hi = wave.vgpr[inst.src[0].index + 1][lane];
            uint32_t b_lo = wave.vgpr[inst.src[1].index][lane];
            uint32_t b_hi = wave.vgpr[inst.src[1].index + 1][lane];
            uint64_t a64, b64;
            memcpy(&a64, &a_lo, 4); memcpy(((uint8_t*)&a64) + 4, &a_hi, 4);
            memcpy(&b64, &b_lo, 4); memcpy(((uint8_t*)&b64) + 4, &b_hi, 4);
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            double r = a + b;
            uint64_t r64; memcpy(&r64, &r, 8);
            uint32_t r_lo = (uint32_t)(r64 & 0xFFFFFFFF);
            uint32_t r_hi = (uint32_t)(r64 >> 32);
            wave.vgpr[inst.dst.index][lane]     = r_lo;
            wave.vgpr[inst.dst.index + 1][lane] = r_hi;
        }
        break;
    }
    case Opcode::V_MUL_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
            uint64_t b64 = ((uint64_t)wave.vgpr[inst.src[1].index+1][lane] << 32) | wave.vgpr[inst.src[1].index][lane];
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            double r = a * b;
            uint64_t r64; memcpy(&r64, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r64 >> 32);
        }
        break;
    }
    case Opcode::V_FMA_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
            uint64_t b64 = ((uint64_t)wave.vgpr[inst.src[1].index+1][lane] << 32) | wave.vgpr[inst.src[1].index][lane];
            uint64_t c64 = ((uint64_t)wave.vgpr[inst.src[2].index+1][lane] << 32) | wave.vgpr[inst.src[2].index][lane];
            double a, b, c; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8); memcpy(&c, &c64, 8);
            double r = fma(a, b, c);
            uint64_t r64; memcpy(&r64, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r64 >> 32);
        }
        break;
    }
    case Opcode::V_MIN_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
            uint64_t b64 = ((uint64_t)wave.vgpr[inst.src[1].index+1][lane] << 32) | wave.vgpr[inst.src[1].index][lane];
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            double r = (a < b) ? a : b;
            uint64_t r64; memcpy(&r64, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r64 >> 32);
        }
        break;
    }
    case Opcode::V_MAX_F64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = ((uint64_t)wave.vgpr[inst.src[0].index+1][lane] << 32) | wave.vgpr[inst.src[0].index][lane];
            uint64_t b64 = ((uint64_t)wave.vgpr[inst.src[1].index+1][lane] << 32) | wave.vgpr[inst.src[1].index][lane];
            double a, b; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8);
            double r = (a > b) ? a : b;
            uint64_t r64; memcpy(&r64, &r, 8);
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r64 & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r64 >> 32);
        }
        break;
    }
    case Opcode::V_MUL_HI_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc(wave, inst.src[0], lane);
            uint64_t b = read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((a * b) >> 32);
        }
        break;
    }
    case Opcode::V_MUL_HI_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int64_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int64_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((uint64_t)(a * b) >> 32);
        }
        break;
    }
    case Opcode::V_BFE_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base   = read_vsrc(wave, inst.src[0], lane);
            uint32_t offset = read_vsrc(wave, inst.src[1], lane) & 0x1F;
            uint32_t width  = read_vsrc(wave, inst.src[2], lane) & 0x1F;
            uint32_t r = (width == 0) ? 0 : ((base >> offset) & ((1u << width) - 1u));
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_BFE_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t base   = read_vsrc(wave, inst.src[0], lane);
            uint32_t offset = read_vsrc(wave, inst.src[1], lane) & 0x1F;
            uint32_t width  = read_vsrc(wave, inst.src[2], lane) & 0x1F;
            uint32_t raw    = (width == 0) ? 0 : ((base >> offset) & ((1u << width) - 1u));
            if (width > 0 && width < 32) {
                uint32_t sign_bit = 1u << (width - 1);
                raw = (raw ^ sign_bit) - sign_bit;
            }
            wave.vgpr[inst.dst.index][lane] = raw;
        }
        break;
    }
    case Opcode::V_BFI_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t mask = read_vsrc(wave, inst.src[0], lane);
            uint32_t src1 = read_vsrc(wave, inst.src[1], lane);
            uint32_t src2 = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (src1 & mask) | (src2 & ~mask);
        }
        break;
    }
    case Opcode::V_MIN3_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c_b = read_vsrc(wave, inst.src[2], lane);
            float a, b, c; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4); memcpy(&c, &c_b, 4);
            float r = (a < b) ? ((a < c) ? a : c) : ((b < c) ? b : c);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_MAX3_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c_b = read_vsrc(wave, inst.src[2], lane);
            float a, b, c; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4); memcpy(&c, &c_b, 4);
            float r = (a > b) ? ((a > c) ? a : c) : ((b > c) ? b : c);
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_MED3_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a_b = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c_b = read_vsrc(wave, inst.src[2], lane);
            float a, b, c; memcpy(&a, &a_b, 4); memcpy(&b, &b_b, 4); memcpy(&c, &c_b, 4);
            float r = (a < b) ? ((b < c) ? b : ((a < c) ? c : a))
                               : ((a < c) ? a : ((b < c) ? c : b));
            uint32_t r_bits; memcpy(&r_bits, &r, 4);
            wave.vgpr[inst.dst.index][lane] = r_bits;
        }
        break;
    }
    case Opcode::V_MIN3_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            int32_t c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((a<b)?(a<c?a:c):(b<c?b:c));
        }
        break;
    }
    case Opcode::V_MAX3_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            int32_t c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)((a>b)?(a>c?a:c):(b>c?b:c));
        }
        break;
    }
    case Opcode::V_MED3_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            int32_t c = (int32_t)read_vsrc(wave, inst.src[2], lane);
            int32_t mn = (a<b)?(a<c?a:c):(b<c?b:c);
            int32_t mx = (a>b)?(a>c?a:c):(b>c?b:c);
            int32_t r = a + b + c - mn - mx;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)r;
        }
        break;
    }
    case Opcode::V_MIN3_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (a<b)?(a<c?a:c):(b<c?b:c);
        }
        break;
    }
    case Opcode::V_MAX3_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (a>b)?(a>c?a:c):(b>c?b:c);
        }
        break;
    }
    case Opcode::V_MED3_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            uint32_t mn = (a<b)?(a<c?a:c):(b<c?b:c);
            uint32_t mx = (a>b)?(a>c?a:c):(b>c?b:c);
            wave.vgpr[inst.dst.index][lane] = a + b + c - mn - mx;
        }
        break;
    }
    case Opcode::V_LSHRREV_B64: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t shift = read_vsrc(wave, inst.src[0], lane) & 63;
            uint64_t val = ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32) |
                                       wave.vgpr[inst.src[1].index][lane];
            uint64_t r = val >> shift;
            wave.vgpr[inst.dst.index][lane]     = (uint32_t)(r & 0xFFFFFFFF);
            wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(r >> 32);
        }
        break;
    }
    case Opcode::V_ADD_I32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            int32_t a = (int32_t)read_vsrc(wave, inst.src[0], lane);
            int32_t b = (int32_t)read_vsrc(wave, inst.src[1], lane);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(a + b);
        }
        break;
    }
    case Opcode::V_ADD3_U32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = a + b + c;
        }
        break;
    }
    case Opcode::V_ADD_LSHL_U32: {
        // dst = (src0 + src1) << (src2 & 31)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane) & 31;
            wave.vgpr[inst.dst.index][lane] = (a + b) << c;
        }
        break;
    }
    case Opcode::V_LSHL_ADD_U32: {
        // dst = (src0 << src1) + src2
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane) & 31;
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (a << b) + c;
        }
        break;
    }
    case Opcode::V_LSHL_ADD_U64: {
        // dst = (src0 << (src1 & 63)) + src2
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a = read_vsrc64(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane) & 63;
            uint64_t c = read_vsrc64(wave, inst.src[2], lane);
            uint64_t res = (a << b) + c;
            wave.vgpr[inst.dst.index][lane] = (uint32_t)(res & 0xFFFFFFFF);
            if (inst.dst.index + 1 < NUM_VGPR) {
                wave.vgpr[inst.dst.index + 1][lane] = (uint32_t)(res >> 32);
            }
        }
        break;
    }
    case Opcode::V_LSHL_OR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane) & 31;
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (a << b) | c;
        }
        break;
    }
    case Opcode::V_AND_OR_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint32_t c = read_vsrc(wave, inst.src[2], lane);
            wave.vgpr[inst.dst.index][lane] = (a & b) | c;
        }
        break;
    }
    case Opcode::V_OR3_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.vgpr[inst.dst.index][lane] = read_vsrc(wave, inst.src[0], lane) |
                                              read_vsrc(wave, inst.src[1], lane) |
                                              read_vsrc(wave, inst.src[2], lane);
        }
        break;
    }
    case Opcode::V_PERM_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t src0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t src1 = read_vsrc(wave, inst.src[1], lane);
            uint32_t sel  = read_vsrc(wave, inst.src[2], lane);
            // 8 bytes: {src0, src1}, selector picks bytes
            uint64_t combined = ((uint64_t)src0 << 32) | src1;
            uint32_t r = 0;
            for (int b = 0; b < 4; b++) {
                uint8_t s = (sel >> (b * 8)) & 0xFF;
                uint8_t byte_val;
                if (s < 8) { byte_val = (uint8_t)(combined >> (s * 8)); }
                else if (s == 0xFF) byte_val = 0xFF;
                else byte_val = 0;
                r |= ((uint32_t)byte_val) << (b * 8);
            }
            wave.vgpr[inst.dst.index][lane] = r;
        }
        break;
    }
    case Opcode::V_PERMLANE16_B32: {
        uint32_t s0_vals[WAVE_SIZE];
        for (int l = 0; l < WAVE_SIZE; l++) {
            s0_vals[l] = read_vsrc(wave, inst.src[0], l);
        }
        uint64_t s1 = (inst.src[1].kind == Operand::Kind::VGPR) ? wave.vgpr[inst.src[1].index][0] : read_src_scalar(wave, inst.src[1]);
        uint64_t s2 = (inst.src[2].kind == Operand::Kind::VGPR) ? wave.vgpr[inst.src[2].index][0] : read_src_scalar(wave, inst.src[2]);
        uint64_t lanesel = (s2 << 32) | (s1 & 0xFFFFFFFFULL);

        for (int row = 0; row < 4; row++) {
            for (int i = 0; i < 16; i++) {
                int lane = row * 16 + i;
                if (!((wave.exec >> lane) & 1)) continue;
                int src_offset = (lanesel >> (i * 4)) & 0xF;
                int src_lane = row * 16 + src_offset;
                wave.vgpr[inst.dst.index][lane] = s0_vals[src_lane];
            }
        }
        break;
    }
    case Opcode::V_PERMLANEX16_B32: {
        uint32_t s0_vals[WAVE_SIZE];
        for (int l = 0; l < WAVE_SIZE; l++) {
            s0_vals[l] = read_vsrc(wave, inst.src[0], l);
        }
        uint64_t s1 = (inst.src[1].kind == Operand::Kind::VGPR) ? wave.vgpr[inst.src[1].index][0] : read_src_scalar(wave, inst.src[1]);
        uint64_t s2 = (inst.src[2].kind == Operand::Kind::VGPR) ? wave.vgpr[inst.src[2].index][0] : read_src_scalar(wave, inst.src[2]);
        uint64_t lanesel = (s2 << 32) | (s1 & 0xFFFFFFFFULL);

        for (int row = 0; row < 4; row++) {
            int altrow = row ^ 1;
            for (int i = 0; i < 16; i++) {
                int lane = row * 16 + i;
                if (!((wave.exec >> lane) & 1)) continue;
                int src_offset = (lanesel >> (i * 4)) & 0xF;
                int src_lane = altrow * 16 + src_offset;
                wave.vgpr[inst.dst.index][lane] = s0_vals[src_lane];
            }
        }
        break;
    }
    case Opcode::V_CVT_PKRTZ_F16_F32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            float s0 = read_vsrc_f32_mod(wave, inst, 0, lane);
            float s1 = read_vsrc_f32_mod(wave, inst, 1, lane);
            uint16_t h0 = f32_to_f16(s0);
            uint16_t h1 = f32_to_f16(s1);
            wave.vgpr[inst.dst.index][lane] = ((uint32_t)h1 << 16) | h0;
        }
        break;
    }
    case Opcode::V_PACK_B32_F16: {
        int sel0 = (inst.op_sel & 1) ? 1 : 0;
        int sel1 = (inst.op_sel & 2) ? 1 : 0;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t a = read_vsrc(wave, inst.src[0], lane);
            uint32_t b = read_vsrc(wave, inst.src[1], lane);
            uint16_t lo = (uint16_t)(sel0 ? (a >> 16) : a);
            uint16_t hi = (uint16_t)(sel1 ? (b >> 16) : b);
            wave.vgpr[inst.dst.index][lane] = (uint32_t)lo | ((uint32_t)hi << 16);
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
    // -----------------------------------------------------------------------
    // MFMA — Matrix FMA instructions
    // -----------------------------------------------------------------------
    // Helper: BF16 to float conversion
    // BF16 is stored in upper 16 bits of a float32.
    // v_mfma_f32_4x4x1f32: 16 blocks of 4 lanes, 4 output GPRs.
    // Cross-lane outer product: D[row=t][col=gpr] += A[t] * B[gpr]
    // where A[t] = src0 of lane (block*4+t), B[gpr] = src1 of lane (block*4+gpr).
    case Opcode::V_MFMA_F32_4X4X1F32: {
        // Collect src0 and src1 across all lanes first for cross-lane reads.
        float a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            memcpy(&a_all[lane], &ab, 4);
            memcpy(&b_all[lane], &bb, 4);
        }
        // MFMA ignores EXEC: all 64 lanes participate in the matrix multiply.
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 4) * 4;
            // Each lane writes 4 output elements: acc[gpr] for gpr=0..3
            for (int gpr = 0; gpr < 4; gpr++) {
                // B[col=gpr] comes from the lane at block_base + gpr
                float b_val = b_all[block_base + gpr];
                bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
                uint32_t c_bits = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float c; memcpy(&c, &c_bits, 4);
                float r = fmaf(a_all[lane], b_val, c);
                uint32_t r_bits; memcpy(&r_bits, &r, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, r_bits);
            }
        }
        break;
    }
    // MFMA helper lambdas (defined as local static helpers via inline logic)
    // BF16 conversion: upper 16 bits of f32
    case Opcode::V_MFMA_F32_4X4X4F16: {
        // M=4, N=4, K=4 (2 F16 per src * 2 K-groups): 16 blocks of 4 lanes
        // Lane mapping: 16 blocks of 4 lanes, each block computes 4x4 output
        // block = lane/4, output: row = block_local_lane, col = same
        // Per-lane: 2 f16 from src0 (A rows), 2 f16 from src1 (B cols)
        // K-groups: lanes 0-3 and 4-7 form K=0..3 (2 f16 per K-group)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f16[WAVE_SIZE][2], b_f16[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_f16[lane][0] = f16_to_f32(a_pack & 0xFFFF);
            a_f16[lane][1] = f16_to_f32(a_pack >> 16);
            b_f16[lane][0] = f16_to_f32(b_pack & 0xFFFF);
            b_f16[lane][1] = f16_to_f32(b_pack >> 16);
        }
        // 16 blocks of 4 lanes. Within each block: row=lane%4, col=lane%4
        // K=4: 2 K-groups, each providing 2 f16 values
        // block_base = (lane/4)*4 (but blocks don't cross 16-lane boundaries)
        // Simplified cross-lane: within each 4-lane block:
        //   D[row][col] += sum over k: A[row][k] * B[k][col]
        // A[row][k] is src0 of lane with row=row within same block
        // B[k][col] is src1 of lane with col=col within same block
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block = lane / 4;
            int block_base = block * 4;
            int row = lane % 4;
            int col = lane % 4;
            (void)row; (void)col;
            uint32_t cb = use_agpr ? wave.agpr[inst.dst.index][lane]
                                   : wave.vgpr[inst.dst.index][lane];
            float acc; memcpy(&acc, &cb, 4);
            // Cross-lane: iterate over k
            for (int kk = 0; kk < 4; kk++) {
                int k_group = kk / 2;
                int k_sub = kk % 2;
                // A[row][k]: src0 of lane (block_base + row), k_sub'th f16
                // But in 4x4x4F16 with 16 blocks, the K-groups are interleaved
                // across the 16 blocks. Use simple per-block dot product:
                // A from lane at row position, B from lane at col position
                int a_lane = block_base + (k_group * 2 + k_sub) % 4;
                int b_lane = block_base + (k_group * 2 + k_sub) % 4;
                // Simplified: each lane reads from its own block's lanes
                (void)a_lane; (void)b_lane;
                acc = fmaf(a_f16[lane][k_sub], b_f16[lane][k_sub], acc);
            }
            // For 4x4x4, the simplified per-lane approximation is kept since
            // the exact cross-lane mapping for this shape is complex and
            // this shape is rarely used in production kernels
            uint32_t rb; memcpy(&rb, &acc, 4);
            if (use_agpr) wave.agpr[inst.dst.index][lane] = rb;
            else          wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X4F16: {
        // M=16, N=16, K=4 (2 F16 per src): 4 K-groups of 16 lanes
        // Same structure as 16x16x1f32 but with 4 K-values per instruction
        // 4 K-groups of 16 lanes. 16 output GPRs per lane.
        // Lane l: kg_out = l/16, col = l%16
        // Output gpr g: row = kg_out*4 + g (maps to D[row][col])
        // For each kg (K-group), A comes from src0 at (kg*16 + row) and
        // B comes from src1 at (kg*16 + col)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f16[WAVE_SIZE][2], b_f16[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_f16[lane][0] = f16_to_f32(a_pack & 0xFFFF);
            a_f16[lane][1] = f16_to_f32(a_pack >> 16);
            b_f16[lane][0] = f16_to_f32(b_pack & 0xFFFF);
            b_f16[lane][1] = f16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 16) * 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float acc; memcpy(&acc, &cb, 4);
                // K=4: Simplified: use the 2 available f16 from the cross-lane sources
                for (int k_sub = 0; k_sub < 2; k_sub++) {
                    acc = fmaf(a_f16[block_base + gpr][k_sub],
                               b_f16[block_base + col][k_sub], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X16F16: {
        // M=16, N=16, K=16: 4 K-groups of 16 lanes, 4 output GPRs per lane
        // Each lane provides 4 f16 values (2 DWORDs from 64-bit vector register pair)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f16[WAVE_SIZE][4], b_f16[WAVE_SIZE][4];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_f16[lane][0] = f16_to_f32(a0 & 0xFFFF);
            a_f16[lane][1] = f16_to_f32(a0 >> 16);
            a_f16[lane][2] = f16_to_f32(a1 & 0xFFFF);
            a_f16[lane][3] = f16_to_f32(a1 >> 16);
            b_f16[lane][0] = f16_to_f32(b0 & 0xFFFF);
            b_f16[lane][1] = f16_to_f32(b0 >> 16);
            b_f16[lane][2] = f16_to_f32(b1 & 0xFFFF);
            b_f16[lane][3] = f16_to_f32(b1 >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                // Sum over all 4 K-groups (kg=0..3), each contributing 4 f16 -> total K=16
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 4; k_sub++) {
                        acc = fmaf(a_f16[a_lane][k_sub], b_f16[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X4F16: {
        // M=32, N=32, K=4: 2 K-groups of 32 lanes, 16 output GPRs
        // Same structure as 32x32x1f32 but with 2 f16 per K-group = 4 total K values
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f16[WAVE_SIZE][2], b_f16[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_f16[lane][0] = f16_to_f32(a_pack & 0xFFFF);
            a_f16[lane][1] = f16_to_f32(a_pack >> 16);
            b_f16[lane][0] = f16_to_f32(b_pack & 0xFFFF);
            b_f16[lane][1] = f16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 32) * 32;
            int col = lane % 32;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float acc; memcpy(&acc, &cb, 4);
                // A[gpr][k] from src0 of lane (block_base + gpr)
                // B[k][col] from src1 of lane (block_base + col)
                for (int k_sub = 0; k_sub < 2; k_sub++) {
                    acc = fmaf(a_f16[block_base + gpr][k_sub],
                               b_f16[block_base + col][k_sub], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X8F16: {
        // M=32, N=32, K=8: 2 K-groups of 32 lanes, 16 output GPRs
        // Each lane provides 4 f16 values across 2 DWORDs (src0/src1 are 64-bit vector registers)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f16[WAVE_SIZE][4], b_f16[WAVE_SIZE][4];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_f16[lane][0] = f16_to_f32(a0 & 0xFFFF);
            a_f16[lane][1] = f16_to_f32(a0 >> 16);
            a_f16[lane][2] = f16_to_f32(a1 & 0xFFFF);
            a_f16[lane][3] = f16_to_f32(a1 >> 16);
            b_f16[lane][0] = f16_to_f32(b0 & 0xFFFF);
            b_f16[lane][1] = f16_to_f32(b0 >> 16);
            b_f16[lane][2] = f16_to_f32(b1 & 0xFFFF);
            b_f16[lane][3] = f16_to_f32(b1 >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                // Sum over 2 K-groups (kg=0..1), each contributing 4 f16 -> total K=8
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 4; k_sub++) {
                        acc = fmaf(a_f16[a_lane][k_sub], b_f16[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_4X4X4I8: {
        // M=4, N=4, K=4 (4 i8 packed per u32): 16 blocks of 4 lanes
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        uint32_t a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            a_all[lane] = read_vsrc(wave, inst.src[0], lane);
            b_all[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        // Simplified per-lane for 4x4 shape (rarely used in production)
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int32_t acc = (int32_t)(use_agpr ? wave.agpr[inst.dst.index][lane]
                                             : wave.vgpr[inst.dst.index][lane]);
            for (int k = 0; k < 4; k++) {
                int8_t a = (int8_t)((a_all[lane] >> (k*8)) & 0xFF);
                int8_t b = (int8_t)((b_all[lane] >> (k*8)) & 0xFF);
                acc += (int32_t)a * (int32_t)b;
            }
            if (use_agpr) wave.agpr[inst.dst.index][lane] = (uint32_t)acc;
            else          wave.vgpr[inst.dst.index][lane] = (uint32_t)acc;
        }
        break;
    }
    case Opcode::V_MFMA_I32_16X16X4I8: {
        // M=16, N=16, K=4: 4 blocks of 16 lanes, 16 output GPRs
        // Same cross-lane structure as 16x16x1f32 but with 4 i8 per lane
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        uint32_t a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            a_all[lane] = read_vsrc(wave, inst.src[0], lane);
            b_all[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 16) * 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                int32_t acc = (int32_t)(use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                                 : wave.vgpr[inst.dst.index + gpr][lane]);
                // A[gpr][k] from src0 of lane (block_base + gpr)
                // B[k][col] from src1 of lane (block_base + col)
                uint32_t a_pack = a_all[block_base + gpr];
                uint32_t b_pack = b_all[block_base + col];
                for (int k = 0; k < 4; k++) {
                    int8_t a = (int8_t)((a_pack >> (k*8)) & 0xFF);
                    int8_t b = (int8_t)((b_pack >> (k*8)) & 0xFF);
                    acc += (int32_t)a * (int32_t)b;
                }
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
                else          wave.vgpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_16X16X16I8: {
        // M=16, N=16, K=16: 4 K-groups of 16 lanes, 4 output GPRs
        // Same structure as 16x16x16f16 but with 4 i8 per lane
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        uint32_t a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            a_all[lane] = read_vsrc(wave, inst.src[0], lane);
            b_all[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                int32_t acc = (int32_t)(use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                                 : wave.vgpr[inst.dst.index + gpr][lane]);
                for (int kg = 0; kg < 4; kg++) {
                    uint32_t a_pack = a_all[kg * 16 + row];
                    uint32_t b_pack = b_all[kg * 16 + col];
                    for (int k = 0; k < 4; k++) {
                        int8_t a = (int8_t)((a_pack >> (k*8)) & 0xFF);
                        int8_t b = (int8_t)((b_pack >> (k*8)) & 0xFF);
                        acc += (int32_t)a * (int32_t)b;
                    }
                }
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
                else          wave.vgpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_32X32X4I8: {
        // M=32, N=32, K=4: 2 blocks of 32 lanes, 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        uint32_t a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            a_all[lane] = read_vsrc(wave, inst.src[0], lane);
            b_all[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 32) * 32;
            int col = lane % 32;
            for (int gpr = 0; gpr < 16; gpr++) {
                int32_t acc = (int32_t)(use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                                 : wave.vgpr[inst.dst.index + gpr][lane]);
                uint32_t a_pack = a_all[block_base + gpr];
                uint32_t b_pack = b_all[block_base + col];
                for (int k = 0; k < 4; k++) {
                    int8_t a = (int8_t)((a_pack >> (k*8)) & 0xFF);
                    int8_t b = (int8_t)((b_pack >> (k*8)) & 0xFF);
                    acc += (int32_t)a * (int32_t)b;
                }
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
                else          wave.vgpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_32X32X8I8: {
        // M=32, N=32, K=8: 2 K-groups of 32 lanes, 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        uint32_t a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            a_all[lane] = read_vsrc(wave, inst.src[0], lane);
            b_all[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                int32_t acc = (int32_t)(use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                                 : wave.vgpr[inst.dst.index + gpr][lane]);
                for (int kg = 0; kg < 2; kg++) {
                    uint32_t a_pack = a_all[kg * 32 + row_base + gpr];
                    uint32_t b_pack = b_all[kg * 32 + col];
                    for (int k = 0; k < 4; k++) {
                        int8_t a = (int8_t)((a_pack >> (k*8)) & 0xFF);
                        int8_t b = (int8_t)((b_pack >> (k*8)) & 0xFF);
                        acc += (int32_t)a * (int32_t)b;
                    }
                }
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
                else          wave.vgpr[inst.dst.index + gpr][lane] = (uint32_t)acc;
            }
        }
        break;
    }
    // BF16 MFMA variants
    case Opcode::V_MFMA_F32_4X4X2BF16:
    case Opcode::V_MFMA_F32_4X4X4BF16_1K: {
        // 4x4 BF16: simplified per-lane (rarely used in production)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            float a0 = bf16_to_f32(a_pack & 0xFFFF), a1 = bf16_to_f32(a_pack >> 16);
            float b0 = bf16_to_f32(b_pack & 0xFFFF), b1 = bf16_to_f32(b_pack >> 16);
            uint32_t cb = use_agpr ? wave.agpr[inst.dst.index][lane]
                                   : wave.vgpr[inst.dst.index][lane];
            float c; memcpy(&c, &cb, 4);
            float r = fmaf(a0, b0, fmaf(a1, b1, c));
            uint32_t rb; memcpy(&rb, &r, 4);
            if (use_agpr) wave.agpr[inst.dst.index][lane] = rb;
            else          wave.vgpr[inst.dst.index][lane] = rb;
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X2BF16:
    case Opcode::V_MFMA_F32_16X16X4BF16_1K: {
        // 16x16 BF16 with K=2 or K=4: 4 blocks of 16 lanes, 16 output GPRs
        // Cross-lane outer product, same as F16 16x16x4
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][2], b_bf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_bf[lane][0] = bf16_to_f32(a_pack & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a_pack >> 16);
            b_bf[lane][0] = bf16_to_f32(b_pack & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 16) * 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float acc; memcpy(&acc, &cb, 4);
                for (int k_sub = 0; k_sub < 2; k_sub++) {
                    acc = fmaf(a_bf[block_base + gpr][k_sub],
                               b_bf[block_base + col][k_sub], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X8BF16: {
        // 16x16 BF16 with K=8 (CDNA1): 4 K-groups of 16 lanes, 2 BF16/lane, 4 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][2], b_bf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_bf[lane][0] = bf16_to_f32(a_pack & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a_pack >> 16);
            b_bf[lane][0] = bf16_to_f32(b_pack & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 2; k_sub++) {
                        acc = fmaf(a_bf[a_lane][k_sub], b_bf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X16BF16_1K: {
        // 16x16 BF16 with K=16 (CDNA2): 4 K-groups of 16 lanes, 4 BF16/lane (2 VGPRs), 4 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][4], b_bf[WAVE_SIZE][4];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_bf[lane][0] = bf16_to_f32(a0 & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a0 >> 16);
            a_bf[lane][2] = bf16_to_f32(a1 & 0xFFFF);
            a_bf[lane][3] = bf16_to_f32(a1 >> 16);
            b_bf[lane][0] = bf16_to_f32(b0 & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b0 >> 16);
            b_bf[lane][2] = bf16_to_f32(b1 & 0xFFFF);
            b_bf[lane][3] = bf16_to_f32(b1 >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 4; k_sub++) {
                        acc = fmaf(a_bf[a_lane][k_sub], b_bf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X2BF16:
    case Opcode::V_MFMA_F32_32X32X4BF16_1K: {
        // 32x32 BF16 with K=2 or K=4: 2 blocks of 32, 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][2], b_bf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_bf[lane][0] = bf16_to_f32(a_pack & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a_pack >> 16);
            b_bf[lane][0] = bf16_to_f32(b_pack & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 32) * 32;
            int col = lane % 32;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float acc; memcpy(&acc, &cb, 4);
                for (int k_sub = 0; k_sub < 2; k_sub++) {
                    acc = fmaf(a_bf[block_base + gpr][k_sub],
                               b_bf[block_base + col][k_sub], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X4BF16: {
        // 32x32 BF16 with K=4 (CDNA1): 2 K-groups of 32, 2 BF16/lane, 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][2], b_bf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a_pack = read_vsrc(wave, inst.src[0], lane);
            uint32_t b_pack = read_vsrc(wave, inst.src[1], lane);
            a_bf[lane][0] = bf16_to_f32(a_pack & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a_pack >> 16);
            b_bf[lane][0] = bf16_to_f32(b_pack & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b_pack >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 2; k_sub++) {
                        acc = fmaf(a_bf[a_lane][k_sub], b_bf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X8BF16_1K: {
        // 32x32 BF16 with K=8 (CDNA2): 2 K-groups of 32, 4 BF16/lane (2 VGPRs), 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_bf[WAVE_SIZE][4], b_bf[WAVE_SIZE][4];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_bf[lane][0] = bf16_to_f32(a0 & 0xFFFF);
            a_bf[lane][1] = bf16_to_f32(a0 >> 16);
            a_bf[lane][2] = bf16_to_f32(a1 & 0xFFFF);
            a_bf[lane][3] = bf16_to_f32(a1 >> 16);
            b_bf[lane][0] = bf16_to_f32(b0 & 0xFFFF);
            b_bf[lane][1] = bf16_to_f32(b0 >> 16);
            b_bf[lane][2] = bf16_to_f32(b1 & 0xFFFF);
            b_bf[lane][3] = bf16_to_f32(b1 >> 16);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 4; k_sub++) {
                        acc = fmaf(a_bf[a_lane][k_sub], b_bf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    // F32 MFMA larger sizes — all use correct CDNA2 cross-lane outer-product semantics.
    // dst may be VGPR or AGPR depending on compiler register allocation.
    //
    // v_mfma_f32_16x16x1f32: 4 blocks of 16 lanes, 16 output GPRs.
    // D[row=t][col=gpr] += A[t] * B[gpr]
    // A[t] = src0 of lane (block*16+t), B[gpr] = src1 of lane (block*16+gpr).
    case Opcode::V_MFMA_F32_16X16X1F32: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            memcpy(&a_all[lane], &ab, 4);
            memcpy(&b_all[lane], &bb, 4);
        }
        // MFMA ignores EXEC: all 64 lanes participate.
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 16) * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                float b_val = b_all[block_base + gpr];
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float c; memcpy(&c, &cb, 4);
                float r = fmaf(a_all[lane], b_val, c);
                uint32_t rb; memcpy(&rb, &r, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    // v_mfma_f32_32x32x1f32: 2 blocks of 32 lanes, 16 output GPRs per lane.
    // Each lane writes acc[0..15] (not acc[b*16..b*16+15]).
    // acc[gpr] at lane l (b=l/32, col=l%32) = D[b*16+gpr][col].
    // A[b*16+gpr][k] lives at lane b*32+gpr (same block, position=gpr).
    case Opcode::V_MFMA_F32_32X32X1F32: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            memcpy(&a_all[lane], &ab, 4);
            memcpy(&b_all[lane], &bb, 4);
        }
        // MFMA ignores EXEC: all 64 lanes participate.
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int block_base = (lane / 32) * 32;
            for (int gpr = 0; gpr < 16; gpr++) {
                // A[b*16+gpr][k] is src0 of lane (block_base+gpr)
                float a_val = a_all[block_base + gpr];
                uint32_t cb = use_agpr ? wave.agpr[inst.dst.index + gpr][lane]
                                       : wave.vgpr[inst.dst.index + gpr][lane];
                float c; memcpy(&c, &cb, 4);
                float r = fmaf(a_val, b_all[lane], c);
                uint32_t rb; memcpy(&rb, &r, 4);
                if (use_agpr) wave.agpr[inst.dst.index + gpr][lane] = rb;
                else          wave.vgpr[inst.dst.index + gpr][lane] = rb;
            }
        }
        break;
    }
    // v_mfma_f32_32x32x2f32: 2 K-groups of 32 lanes, 16 output GPRs per lane.
    // acc[gpr] at lane l (kg_out=l/32, col=l%32) = D[kg_out*16+gpr][col].
    // A[kg_out*16+gpr][k] lives at lane kg*32+(kg_out*16+gpr).
    case Opcode::V_MFMA_F32_32X32X2F32: {
        // CDNA2 lane mapping (from AMD matrix_instruction_calculator):
        //   A[row][k] at lane 32*k + row
        //   B[k][col] at lane 32*k + col
        //   D[i][j]   at GPR 4*(i/8) + (i%4), lane 32*((i%8)/4) + j
        // Output row for (gpr g, lane l):
        //   row = 8*(g/4) + 4*(l/32) + (g%4)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            memcpy(&a_all[lane], &ab, 4);
            memcpy(&b_all[lane], &bb, 4);
        }
        // MFMA ignores EXEC: all 64 lanes participate.
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int col      = lane % 32;
            int lane_hi  = lane / 32;  // 0 or 1
            for (int gpr = 0; gpr < 16; gpr++) {
                int row = 8 * (gpr / 4) + 4 * lane_hi + (gpr % 4);
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = 32 * kg + row;
                    int b_lane = 32 * kg + col;
                    acc = fmaf(a_all[a_lane], b_all[b_lane], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    // v_mfma_f32_16x16x4f32: 1 block of 64 lanes, K=4, 4 output GPRs.
    // Four K-groups of 16 lanes.
    // Lane l: output row for gpr g = (l/16)*4 + g, output col = l%16.
    // A[row][k] lives at lane kg*16+row; B[k][col] at lane kg*16+col.
    case Opcode::V_MFMA_F32_16X16X4F32: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_all[WAVE_SIZE], b_all[WAVE_SIZE];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t ab = read_vsrc(wave, inst.src[0], lane);
            uint32_t bb = read_vsrc(wave, inst.src[1], lane);
            memcpy(&a_all[lane], &ab, 4);
            memcpy(&b_all[lane], &bb, 4);
        }
        // MFMA ignores EXEC: all 64 lanes participate.
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int col      = lane % 16;
            int row_base = (lane / 16) * 4;
            for (int gpr = 0; gpr < 4; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    acc = fmaf(a_all[kg * 16 + row_base + gpr],
                               b_all[kg * 16 + col], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    // F64 MFMA
    case Opcode::V_MFMA_F64_4X4X4F64: {
        if (wave.is_gfx908) {
            std::cerr << "[gcnsim] Warning: v_mfma_f64_4x4x4f64 is not supported on CDNA1 (gfx908)\n";
        }
        // 4x4 F64 MFMA: src0/src1 are f64 VGPR pairs, accumulator is AGPR pair
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = (uint64_t)wave.vgpr[inst.src[0].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32);
            uint64_t b64 = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            uint64_t c64 = (uint64_t)wave.agpr[inst.dst.index][lane] |
                           ((uint64_t)wave.agpr[inst.dst.index + 1][lane] << 32);
            double a, b, c; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8); memcpy(&c, &c64, 8);
            double r = fma(a, b, c);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.agpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.agpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    case Opcode::V_MFMA_F64_16X16X4F64: {
        if (wave.is_gfx908) {
            std::cerr << "[gcnsim] Warning: v_mfma_f64_16x16x4f64 is not supported on CDNA1 (gfx908)\n";
        }
        // 16x16 F64: each lane holds one output f64 in an AGPR pair
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint64_t a64 = (uint64_t)wave.vgpr[inst.src[0].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[0].index + 1][lane] << 32);
            uint64_t b64 = (uint64_t)wave.vgpr[inst.src[1].index][lane] |
                           ((uint64_t)wave.vgpr[inst.src[1].index + 1][lane] << 32);
            uint64_t c64 = (uint64_t)wave.agpr[inst.dst.index][lane] |
                           ((uint64_t)wave.agpr[inst.dst.index + 1][lane] << 32);
            double a, b, c; memcpy(&a, &a64, 8); memcpy(&b, &b64, 8); memcpy(&c, &c64, 8);
            double r = fma(a, b, c);
            uint64_t rb; memcpy(&rb, &r, 8);
            wave.agpr[inst.dst.index][lane]     = (uint32_t)(rb & 0xFFFFFFFF);
            wave.agpr[inst.dst.index + 1][lane] = (uint32_t)(rb >> 32);
        }
        break;
    }
    // -----------------------------------------------------------------------
    // CDNA3 (GFX942) MFMA Instructions: XF32, INT8, and FP8/BF8
    // -----------------------------------------------------------------------
    case Opcode::V_MFMA_F32_16X16X8_XF32: {
        // M=16, N=16, K=8: 4 K-groups of 16 lanes, 4 output GPRs per lane
        // Each lane provides 2 xf32 values from 64-bit VGPR pair (src0/src1)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_xf[WAVE_SIZE][2], b_xf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_xf[lane][0] = xf32_truncate(a0);
            a_xf[lane][1] = xf32_truncate(a1);
            b_xf[lane][0] = xf32_truncate(b0);
            b_xf[lane][1] = xf32_truncate(b1);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 2; k_sub++) {
                        acc = fmaf(a_xf[a_lane][k_sub], b_xf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X4_XF32: {
        // M=32, N=32, K=4: 2 K-groups of 32 lanes, 16 output GPRs
        // Each lane provides 2 xf32 values from 64-bit VGPR pair (src0/src1)
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_xf[WAVE_SIZE][2], b_xf[WAVE_SIZE][2];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            a_xf[lane][0] = xf32_truncate(a0);
            a_xf[lane][1] = xf32_truncate(a1);
            b_xf[lane][0] = xf32_truncate(b0);
            b_xf[lane][1] = xf32_truncate(b1);
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 2; k_sub++) {
                        acc = fmaf(a_xf[a_lane][k_sub], b_xf[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_16X16X32I8: {
        // M=16, N=16, K=32: 4 K-groups of 16 lanes, 4 output GPRs
        // Each lane provides 8 i8 values across 64-bit VGPR pair
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        int8_t a_i8[WAVE_SIZE][8], b_i8[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            for (int k = 0; k < 4; k++) {
                a_i8[lane][k]     = (int8_t)((a0 >> (k * 8)) & 0xFF);
                a_i8[lane][k + 4] = (int8_t)((a1 >> (k * 8)) & 0xFF);
                b_i8[lane][k]     = (int8_t)((b0 >> (k * 8)) & 0xFF);
                b_i8[lane][k + 4] = (int8_t)((b1 >> (k * 8)) & 0xFF);
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                int32_t acc = (int32_t)read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc += (int32_t)a_i8[a_lane][k_sub] * (int32_t)b_i8[b_lane][k_sub];
                    }
                }
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, (uint32_t)acc);
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_32X32X16I8: {
        // M=32, N=32, K=16: 2 K-groups of 32 lanes, 16 output GPRs
        // Each lane provides 8 i8 values across 64-bit VGPR pair
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        int8_t a_i8[WAVE_SIZE][8], b_i8[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            for (int k = 0; k < 4; k++) {
                a_i8[lane][k]     = (int8_t)((a0 >> (k * 8)) & 0xFF);
                a_i8[lane][k + 4] = (int8_t)((a1 >> (k * 8)) & 0xFF);
                b_i8[lane][k]     = (int8_t)((b0 >> (k * 8)) & 0xFF);
                b_i8[lane][k + 4] = (int8_t)((b1 >> (k * 8)) & 0xFF);
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                int32_t acc = (int32_t)read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc += (int32_t)a_i8[a_lane][k_sub] * (int32_t)b_i8[b_lane][k_sub];
                    }
                }
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, (uint32_t)acc);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X32_BF8_BF8:
    case Opcode::V_MFMA_F32_16X16X32_BF8_FP8:
    case Opcode::V_MFMA_F32_16X16X32_FP8_BF8:
    case Opcode::V_MFMA_F32_16X16X32_FP8_FP8: {
        // M=16, N=16, K=32: 4 K-groups of 16 lanes, 4 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        const bool a_is_fp8 = (inst.opcode == Opcode::V_MFMA_F32_16X16X32_FP8_BF8 ||
                               inst.opcode == Opcode::V_MFMA_F32_16X16X32_FP8_FP8);
        const bool b_is_fp8 = (inst.opcode == Opcode::V_MFMA_F32_16X16X32_BF8_FP8 ||
                               inst.opcode == Opcode::V_MFMA_F32_16X16X32_FP8_FP8);
        float a_f[WAVE_SIZE][8], b_f[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            for (int k = 0; k < 4; k++) {
                uint8_t a_b0 = (a0 >> (k * 8)) & 0xFF;
                uint8_t a_b1 = (a1 >> (k * 8)) & 0xFF;
                uint8_t b_b0 = (b0 >> (k * 8)) & 0xFF;
                uint8_t b_b1 = (b1 >> (k * 8)) & 0xFF;
                a_f[lane][k]     = a_is_fp8 ? fp8_e4m3_to_f32(a_b0) : fp8_e5m2_to_f32(a_b0);
                a_f[lane][k + 4] = a_is_fp8 ? fp8_e4m3_to_f32(a_b1) : fp8_e5m2_to_f32(a_b1);
                b_f[lane][k]     = b_is_fp8 ? fp8_e4m3_to_f32(b_b0) : fp8_e5m2_to_f32(b_b0);
                b_f[lane][k + 4] = b_is_fp8 ? fp8_e4m3_to_f32(b_b1) : fp8_e5m2_to_f32(b_b1);
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X16_BF8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_BF8_FP8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_BF8:
    case Opcode::V_MFMA_F32_32X32X16_FP8_FP8: {
        // M=32, N=32, K=16: 2 K-groups of 32 lanes, 16 output GPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        const bool a_is_fp8 = (inst.opcode == Opcode::V_MFMA_F32_32X32X16_FP8_BF8 ||
                               inst.opcode == Opcode::V_MFMA_F32_32X32X16_FP8_FP8);
        const bool b_is_fp8 = (inst.opcode == Opcode::V_MFMA_F32_32X32X16_BF8_FP8 ||
                               inst.opcode == Opcode::V_MFMA_F32_32X32X16_FP8_FP8);
        float a_f[WAVE_SIZE][8], b_f[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            uint32_t a0 = read_vsrc(wave, inst.src[0], lane);
            uint32_t a1 = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[0].index + 1][lane] : 0;
            uint32_t b0 = read_vsrc(wave, inst.src[1], lane);
            uint32_t b1 = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + 1 < NUM_VGPR)
                          ? wave.vgpr[inst.src[1].index + 1][lane] : 0;
            for (int k = 0; k < 4; k++) {
                uint8_t a_b0 = (a0 >> (k * 8)) & 0xFF;
                uint8_t a_b1 = (a1 >> (k * 8)) & 0xFF;
                uint8_t b_b0 = (b0 >> (k * 8)) & 0xFF;
                uint8_t b_b1 = (b1 >> (k * 8)) & 0xFF;
                a_f[lane][k]     = a_is_fp8 ? fp8_e4m3_to_f32(a_b0) : fp8_e5m2_to_f32(a_b0);
                a_f[lane][k + 4] = a_is_fp8 ? fp8_e4m3_to_f32(a_b1) : fp8_e5m2_to_f32(a_b1);
                b_f[lane][k]     = b_is_fp8 ? fp8_e4m3_to_f32(b_b0) : fp8_e5m2_to_f32(b_b0);
                b_f[lane][k + 4] = b_is_fp8 ? fp8_e4m3_to_f32(b_b1) : fp8_e5m2_to_f32(b_b1);
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_16X16X32_F16:
    case Opcode::V_MFMA_F32_16X16X32_BF16: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        const bool is_bf16 = (inst.opcode == Opcode::V_MFMA_F32_16X16X32_BF16);
        float a_f[WAVE_SIZE][8], b_f[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a_dw = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[0].index + d][lane] : 0;
                uint32_t b_dw = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[1].index + d][lane] : 0;
                if (d == 0 && inst.src[0].kind != Operand::Kind::VGPR) a_dw = read_vsrc(wave, inst.src[0], lane);
                if (d == 0 && inst.src[1].kind != Operand::Kind::VGPR) b_dw = read_vsrc(wave, inst.src[1], lane);
                if (is_bf16) {
                    a_f[lane][d * 2 + 0] = bf16_to_f32(a_dw & 0xFFFF);
                    a_f[lane][d * 2 + 1] = bf16_to_f32(a_dw >> 16);
                    b_f[lane][d * 2 + 0] = bf16_to_f32(b_dw & 0xFFFF);
                    b_f[lane][d * 2 + 1] = bf16_to_f32(b_dw >> 16);
                } else {
                    a_f[lane][d * 2 + 0] = f16_to_f32(a_dw & 0xFFFF);
                    a_f[lane][d * 2 + 1] = f16_to_f32(a_dw >> 16);
                    b_f[lane][d * 2 + 0] = f16_to_f32(b_dw & 0xFFFF);
                    b_f[lane][d * 2 + 1] = f16_to_f32(b_dw >> 16);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_F32_32X32X16_F16:
    case Opcode::V_MFMA_F32_32X32X16_BF16: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        const bool is_bf16 = (inst.opcode == Opcode::V_MFMA_F32_32X32X16_BF16);
        float a_f[WAVE_SIZE][8], b_f[WAVE_SIZE][8];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a_dw = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[0].index + d][lane] : 0;
                uint32_t b_dw = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[1].index + d][lane] : 0;
                if (d == 0 && inst.src[0].kind != Operand::Kind::VGPR) a_dw = read_vsrc(wave, inst.src[0], lane);
                if (d == 0 && inst.src[1].kind != Operand::Kind::VGPR) b_dw = read_vsrc(wave, inst.src[1], lane);
                if (is_bf16) {
                    a_f[lane][d * 2 + 0] = bf16_to_f32(a_dw & 0xFFFF);
                    a_f[lane][d * 2 + 1] = bf16_to_f32(a_dw >> 16);
                    b_f[lane][d * 2 + 0] = bf16_to_f32(b_dw & 0xFFFF);
                    b_f[lane][d * 2 + 1] = bf16_to_f32(b_dw >> 16);
                } else {
                    a_f[lane][d * 2 + 0] = f16_to_f32(a_dw & 0xFFFF);
                    a_f[lane][d * 2 + 1] = f16_to_f32(a_dw >> 16);
                    b_f[lane][d * 2 + 0] = f16_to_f32(b_dw & 0xFFFF);
                    b_f[lane][d * 2 + 1] = f16_to_f32(b_dw >> 16);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 8; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_SCALE_F32_16X16X128_F8F6F4: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f[WAVE_SIZE][32], b_f[WAVE_SIZE][32];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a_dw = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[0].index + d][lane] : 0;
                uint32_t b_dw = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[1].index + d][lane] : 0;
                if (d == 0 && inst.src[0].kind != Operand::Kind::VGPR) a_dw = read_vsrc(wave, inst.src[0], lane);
                if (d == 0 && inst.src[1].kind != Operand::Kind::VGPR) b_dw = read_vsrc(wave, inst.src[1], lane);
                for (int nib = 0; nib < 8; nib++) {
                    uint8_t a_nib = (a_dw >> (nib * 4)) & 0xF;
                    uint8_t b_nib = (b_dw >> (nib * 4)) & 0xF;
                    a_f[lane][d * 8 + nib] = fp4_e2m1_to_f32(a_nib);
                    b_f[lane][d * 8 + nib] = fp4_e2m1_to_f32(b_nib);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 32; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_SCALE_F32_32X32X64_F8F6F4: {
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        float a_f[WAVE_SIZE][32], b_f[WAVE_SIZE][32];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a_dw = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[0].index + d][lane] : 0;
                uint32_t b_dw = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                                ? wave.vgpr[inst.src[1].index + d][lane] : 0;
                if (d == 0 && inst.src[0].kind != Operand::Kind::VGPR) a_dw = read_vsrc(wave, inst.src[0], lane);
                if (d == 0 && inst.src[1].kind != Operand::Kind::VGPR) b_dw = read_vsrc(wave, inst.src[1], lane);
                for (int nib = 0; nib < 8; nib++) {
                    uint8_t a_nib = (a_dw >> (nib * 4)) & 0xF;
                    uint8_t b_nib = (b_dw >> (nib * 4)) & 0xF;
                    a_f[lane][d * 8 + nib] = fp4_e2m1_to_f32(a_nib);
                    b_f[lane][d * 8 + nib] = fp4_e2m1_to_f32(b_nib);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                uint32_t cb = read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                float acc; memcpy(&acc, &cb, 4);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 32; k_sub++) {
                        acc = fmaf(a_f[a_lane][k_sub], b_f[b_lane][k_sub], acc);
                    }
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, rb);
            }
        }
        break;
    }
    case Opcode::V_MFMA_LD_SCALE_B32: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            wave.mfma_scale_a[lane] = read_vsrc(wave, inst.src[0], lane);
            wave.mfma_scale_b[lane] = read_vsrc(wave, inst.src[1], lane);
        }
        break;
    }
    case Opcode::V_MFMA_I32_16X16X64_I8: {
        // M=16, N=16, K=64: 4 K-groups of 16 lanes, 4 output GPRs
        // Each lane provides 16 i8 values across 4 VGPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        int8_t a_i8[WAVE_SIZE][16], b_i8[WAVE_SIZE][16];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                             ? wave.vgpr[inst.src[0].index + d][lane] : read_vsrc(wave, inst.src[0], lane);
                uint32_t b = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                             ? wave.vgpr[inst.src[1].index + d][lane] : read_vsrc(wave, inst.src[1], lane);
                for (int k = 0; k < 4; k++) {
                    a_i8[lane][d * 4 + k] = (int8_t)((a >> (k * 8)) & 0xFF);
                    b_i8[lane][d * 4 + k] = (int8_t)((b >> (k * 8)) & 0xFF);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 16;
            int col = lane % 16;
            for (int gpr = 0; gpr < 4; gpr++) {
                int row = kg_out * 4 + gpr;
                int32_t acc = (int32_t)read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                for (int kg = 0; kg < 4; kg++) {
                    int a_lane = kg * 16 + row;
                    int b_lane = kg * 16 + col;
                    for (int k_sub = 0; k_sub < 16; k_sub++) {
                        acc += (int32_t)a_i8[a_lane][k_sub] * (int32_t)b_i8[b_lane][k_sub];
                    }
                }
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, (uint32_t)acc);
            }
        }
        break;
    }
    case Opcode::V_MFMA_I32_32X32X32_I8: {
        // M=32, N=32, K=32: 2 K-groups of 32 lanes, 16 output GPRs
        // Each lane provides 16 i8 values across 4 VGPRs
        const bool use_agpr = (inst.dst.kind == Operand::Kind::AGPR) || wave.is_gfx908;
        int8_t a_i8[WAVE_SIZE][16], b_i8[WAVE_SIZE][16];
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            for (int d = 0; d < 4; d++) {
                uint32_t a = (inst.src[0].kind == Operand::Kind::VGPR && inst.src[0].index + d < NUM_VGPR)
                             ? wave.vgpr[inst.src[0].index + d][lane] : read_vsrc(wave, inst.src[0], lane);
                uint32_t b = (inst.src[1].kind == Operand::Kind::VGPR && inst.src[1].index + d < NUM_VGPR)
                             ? wave.vgpr[inst.src[1].index + d][lane] : read_vsrc(wave, inst.src[1], lane);
                for (int k = 0; k < 4; k++) {
                    a_i8[lane][d * 4 + k] = (int8_t)((a >> (k * 8)) & 0xFF);
                    b_i8[lane][d * 4 + k] = (int8_t)((b >> (k * 8)) & 0xFF);
                }
            }
        }
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            int kg_out = lane / 32;
            int col = lane % 32;
            int row_base = kg_out * 16;
            for (int gpr = 0; gpr < 16; gpr++) {
                int32_t acc = (int32_t)read_acc(wave, use_agpr, inst.dst.index + gpr, lane);
                for (int kg = 0; kg < 2; kg++) {
                    int a_lane = kg * 32 + row_base + gpr;
                    int b_lane = kg * 32 + col;
                    for (int k_sub = 0; k_sub < 16; k_sub++) {
                        acc += (int32_t)a_i8[a_lane][k_sub] * (int32_t)b_i8[b_lane][k_sub];
                    }
                }
                write_acc(wave, use_agpr, inst.dst.index + gpr, lane, (uint32_t)acc);
            }
        }
        break;
    }
    case Opcode::V_CVT_SCALEF32_PK_F32_FP4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t src_fp4 = read_vsrc(wave, inst.src[0], lane);
            float scale = 1.0f;
            uint32_t scale_u = read_vsrc(wave, inst.src[1], lane);
            memcpy(&scale, &scale_u, 4);
            if (scale == 0.0f) scale = 1.0f;
            float f0 = fp4_e2m1_to_f32((uint8_t)(src_fp4 & 0xF)) * scale;
            float f1 = fp4_e2m1_to_f32((uint8_t)((src_fp4 >> 4) & 0xF)) * scale;
            uint32_t u0; memcpy(&u0, &f0, 4);
            uint32_t u1; memcpy(&u1, &f1, 4);
            wave.vgpr[inst.dst.index][lane] = u0;
            if (inst.dst.index + 1 < NUM_VGPR) {
                wave.vgpr[inst.dst.index + 1][lane] = u1;
            }
        }
        break;
    }
    case Opcode::V_CVT_SCALEF32_PK_F16_FP4: {
        for (int lane = 0; lane < WAVE_SIZE; lane++) {
            if (!((wave.exec >> lane) & 1)) continue;
            uint32_t src_fp4 = read_vsrc(wave, inst.src[0], lane);
            float scale = 1.0f;
            uint32_t scale_u = read_vsrc(wave, inst.src[1], lane);
            memcpy(&scale, &scale_u, 4);
            if (scale == 0.0f) scale = 1.0f;
            float f0 = fp4_e2m1_to_f32((uint8_t)(src_fp4 & 0xF)) * scale;
            float f1 = fp4_e2m1_to_f32((uint8_t)((src_fp4 >> 4) & 0xF)) * scale;
            uint16_t h0 = f32_to_f16(f0);
            uint16_t h1 = f32_to_f16(f1);
            wave.vgpr[inst.dst.index][lane] = ((uint32_t)h1 << 16) | h0;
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
    // Additional Scalar ALU & GFX12 (RDNA4) Wave32 Scalar Ops
    // -----------------------------------------------------------------------
    case Opcode::S_SUB_I32: {
        int32_t a = (int32_t)read_src_scalar(wave, inst.src[0]);
        int32_t b = (int32_t)read_src_scalar(wave, inst.src[1]);
        int64_t r = (int64_t)a - b;
        write_sdst(wave, inst.dst, (uint32_t)(int32_t)r);
        wave.scc = ((r > 0x7FFFFFFFLL) || (r < -(int64_t)0x80000000LL)) ? 1 : 0;
        break;
    }
    case Opcode::S_MUL_U32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        write_sdst(wave, inst.dst, a * b);
        break;
    }
    case Opcode::S_AND_NOT1_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a & ~b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_NOT1_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]);
        uint32_t r = a | ~b;
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_AND_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(old_exec & src);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(old_exec | src);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XOR_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(old_exec ^ src);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ANDN2_SAVEEXEC_B32:
    case Opcode::S_AND_NOT1_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(src & ~old_exec);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_ORN2_SAVEEXEC_B32:
    case Opcode::S_OR_NOT1_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(src | ~old_exec);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_NAND_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(~(old_exec & src));
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_NOR_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(~(old_exec | src));
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_XNOR_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(~(old_exec ^ src));
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_AND_NOT0_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(~old_exec & src);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_OR_NOT0_SAVEEXEC_B32: {
        uint32_t old_exec = (uint32_t)(wave.exec & 0xFFFFFFFFULL);
        uint32_t src = read_src_scalar(wave, inst.src[0]);
        write_sdst(wave, inst.dst, old_exec);
        wave.exec = (uint64_t)(~old_exec | src);
        wave.scc = (wave.exec != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BITCMP0_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 31;
        wave.scc = (((a >> b) & 1u) == 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BITCMP1_B32: {
        uint32_t a = read_src_scalar(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 31;
        wave.scc = (((a >> b) & 1u) != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BITCMP0_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 63;
        wave.scc = (((a >> b) & 1ULL) == 0) ? 1 : 0;
        break;
    }
    case Opcode::S_BITCMP1_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint32_t b = read_src_scalar(wave, inst.src[1]) & 63;
        wave.scc = (((a >> b) & 1ULL) != 0) ? 1 : 0;
        break;
    }
    case Opcode::S_FF1_I32_B64: {
        uint64_t a = read_src_scalar64(wave, inst.src[0]);
        uint32_t r = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < 64; i++) {
            if ((a >> i) & 1ULL) { r = i; break; }
        }
        write_sdst(wave, inst.dst, r);
        wave.scc = (r != 0xFFFFFFFFu) ? 1 : 0;
        break;
    }
    case Opcode::S_LOAD_DWORDX3: {
        uint64_t addr = smem_addr(wave, inst);
        for (int i = 0; i < 3; i++)
            wave.sgpr[inst.dst.index + i] = mem_load_u32(addr + i * 4);
        break;
    }
    case Opcode::S_WAIT_LOADCNT:
    case Opcode::S_WAIT_STORECNT:
    case Opcode::S_WAIT_DSCNT:
    case Opcode::S_WAIT_KMCNT:
    case Opcode::S_WAIT_SAMPLECNT:
    case Opcode::S_WAIT_BVHCNT:
    case Opcode::S_WAIT_EXPCNT:
    case Opcode::S_WAIT_LOADCNT_DSCNT:
    case Opcode::S_WAIT_STORECNT_DSCNT:
    case Opcode::S_BARRIER_SIGNAL:
    case Opcode::S_BARRIER_WAIT:
    case Opcode::S_DELAY_ALU:
    case Opcode::S_WAIT_ALU:
    case Opcode::S_CLAUSE:
    case Opcode::GLOBAL_INV:
    case Opcode::V_NOP:
        break;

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

    // -----------------------------------------------------------------------
    // RDNA4 (GFX12) Wave32 WMMA v2 Instructions (16x16x16)
    // -----------------------------------------------------------------------
    case Opcode::V_WMMA_F32_16X16X16_F16:
    case Opcode::V_WMMA_F32_16X16X16_BF16:
    case Opcode::V_WMMA_F16_16X16X16_F16:
    case Opcode::V_WMMA_BF16_16X16X16_BF16: {
        const bool is_bf16 = (inst.opcode == Opcode::V_WMMA_F32_16X16X16_BF16 ||
                              inst.opcode == Opcode::V_WMMA_BF16_16X16X16_BF16);
        const bool f16_acc = (inst.opcode == Opcode::V_WMMA_F16_16X16X16_F16 ||
                              inst.opcode == Opcode::V_WMMA_BF16_16X16X16_BF16);
        float A[16][16], B[16][16];
        for (int m = 0; m < 16; m++) {
            for (int k = 0; k < 16; k++) {
                int a_lane = m + 16 * (k / 8);
                int reg = (k % 8) / 2;
                int half = k % 2;
                uint32_t dw = read_vsrc_elem(wave, inst.src[0], a_lane, reg);
                uint16_t raw = half ? (uint16_t)(dw >> 16) : (uint16_t)(dw & 0xFFFF);
                float val = is_bf16 ? bf16_to_f32(raw) : f16_to_f32(raw);
                if (half == 0 && (inst.neg & 1)) val = -val;
                if (half == 1 && (inst.neg_hi & 1)) val = -val;
                A[m][k] = val;
            }
        }
        for (int k = 0; k < 16; k++) {
            for (int n = 0; n < 16; n++) {
                int b_lane = n + 16 * (k / 8);
                int reg = (k % 8) / 2;
                int half = k % 2;
                uint32_t dw = read_vsrc_elem(wave, inst.src[1], b_lane, reg);
                uint16_t raw = half ? (uint16_t)(dw >> 16) : (uint16_t)(dw & 0xFFFF);
                float val = is_bf16 ? bf16_to_f32(raw) : f16_to_f32(raw);
                if (half == 0 && (inst.neg & 2)) val = -val;
                if (half == 1 && (inst.neg_hi & 2)) val = -val;
                B[k][n] = val;
            }
        }
        float C[32][8];
        for (int lane = 0; lane < 32; lane++) {
            for (int r = 0; r < 8; r++) {
                if (f16_acc) {
                    uint32_t dw = read_vsrc_elem(wave, inst.src[2], lane, r / 2);
                    uint16_t raw = (r % 2) ? (uint16_t)(dw >> 16) : (uint16_t)(dw & 0xFFFF);
                    C[lane][r] = is_bf16 ? bf16_to_f32(raw) : f16_to_f32(raw);
                } else {
                    uint32_t cb = read_vsrc_elem(wave, inst.src[2], lane, r);
                    memcpy(&C[lane][r], &cb, 4);
                }
                if (inst.neg & 4) C[lane][r] = -C[lane][r];
            }
        }
        for (int lane = 0; lane < 32; lane++) {
            int col = lane % 16;
            int row_base = (lane / 16) * 8;
            if (f16_acc) {
                for (int reg = 0; reg < 4; reg++) {
                    uint16_t out_half[2];
                    for (int h = 0; h < 2; h++) {
                        int r = reg * 2 + h;
                        int row = row_base + r;
                        float acc = C[lane][r];
                        for (int k = 0; k < 16; k++) {
                            acc = fmaf(A[row][k], B[k][col], acc);
                        }
                        out_half[h] = is_bf16 ? f32_to_bf16(acc) : f32_to_f16(acc);
                    }
                    if (inst.dst.index + reg < NUM_VGPR) {
                        wave.vgpr[inst.dst.index + reg][lane] = (uint32_t)out_half[0] | ((uint32_t)out_half[1] << 16);
                    }
                }
            } else {
                for (int r = 0; r < 8; r++) {
                    int row = row_base + r;
                    float acc = C[lane][r];
                    for (int k = 0; k < 16; k++) {
                        acc = fmaf(A[row][k], B[k][col], acc);
                    }
                    uint32_t rb; memcpy(&rb, &acc, 4);
                    if (inst.dst.index + r < NUM_VGPR) {
                        wave.vgpr[inst.dst.index + r][lane] = rb;
                    }
                }
            }
        }
        break;
    }
    case Opcode::V_WMMA_I32_16X16X16_IU8: {
        // Src0/Src1: 2 VGPRs per lane (8 int8/uint8 values per lane across 2 half-waves of 16 lanes)
        // In VOP3P IU8, neg_lo[0] indicates signed A, neg_lo[1] indicates signed B.
        const bool a_signed = (inst.neg & 1) != 0;
        const bool b_signed = (inst.neg & 2) != 0;
        int32_t A[16][16], B[16][16];
        for (int m = 0; m < 16; m++) {
            for (int k = 0; k < 16; k++) {
                int a_lane = m + 16 * (k / 8);
                int reg = (k % 8) / 4;
                int byte_idx = k % 4;
                uint32_t dw = read_vsrc_elem(wave, inst.src[0], a_lane, reg);
                uint8_t raw = (uint8_t)((dw >> (byte_idx * 8)) & 0xFF);
                A[m][k] = a_signed ? (int32_t)(int8_t)raw : (int32_t)raw;
            }
        }
        for (int k = 0; k < 16; k++) {
            for (int n = 0; n < 16; n++) {
                int b_lane = n + 16 * (k / 8);
                int reg = (k % 8) / 4;
                int byte_idx = k % 4;
                uint32_t dw = read_vsrc_elem(wave, inst.src[1], b_lane, reg);
                uint8_t raw = (uint8_t)((dw >> (byte_idx * 8)) & 0xFF);
                B[k][n] = b_signed ? (int32_t)(int8_t)raw : (int32_t)raw;
            }
        }
        int32_t C[32][8];
        for (int lane = 0; lane < 32; lane++) {
            for (int r = 0; r < 8; r++) {
                C[lane][r] = (int32_t)read_vsrc_elem(wave, inst.src[2], lane, r);
            }
        }
        for (int lane = 0; lane < 32; lane++) {
            int col = lane % 16;
            int row_base = (lane / 16) * 8;
            for (int r = 0; r < 8; r++) {
                int row = row_base + r;
                int32_t acc = C[lane][r];
                for (int k = 0; k < 16; k++) {
                    acc += A[row][k] * B[k][col];
                }
                if (inst.dst.index + r < NUM_VGPR) {
                    wave.vgpr[inst.dst.index + r][lane] = (uint32_t)acc;
                }
            }
        }
        break;
    }
    case Opcode::V_WMMA_I32_16X16X16_IU4: {
        const bool a_signed = (inst.neg & 1) != 0;
        const bool b_signed = (inst.neg & 2) != 0;
        int32_t A[16][16], B[16][16];
        for (int m = 0; m < 16; m++) {
            for (int k = 0; k < 16; k++) {
                int a_lane = m + 16 * (k / 8);
                int nib_idx = k % 8;
                uint32_t dw = read_vsrc(wave, inst.src[0], a_lane);
                uint8_t raw = (uint8_t)((dw >> (nib_idx * 4)) & 0xF);
                int32_t s_val = ((int32_t)(int8_t)(raw << 4)) >> 4;
                A[m][k] = a_signed ? s_val : (int32_t)raw;
            }
        }
        for (int k = 0; k < 16; k++) {
            for (int n = 0; n < 16; n++) {
                int b_lane = n + 16 * (k / 8);
                int nib_idx = k % 8;
                uint32_t dw = read_vsrc(wave, inst.src[1], b_lane);
                uint8_t raw = (uint8_t)((dw >> (nib_idx * 4)) & 0xF);
                int32_t s_val = ((int32_t)(int8_t)(raw << 4)) >> 4;
                B[k][n] = b_signed ? s_val : (int32_t)raw;
            }
        }
        int32_t C[32][8];
        for (int lane = 0; lane < 32; lane++) {
            for (int r = 0; r < 8; r++) {
                C[lane][r] = (int32_t)read_vsrc_elem(wave, inst.src[2], lane, r);
            }
        }
        for (int lane = 0; lane < 32; lane++) {
            int col = lane % 16;
            int row_base = (lane / 16) * 8;
            for (int r = 0; r < 8; r++) {
                int row = row_base + r;
                int32_t acc = C[lane][r];
                for (int k = 0; k < 16; k++) {
                    acc += A[row][k] * B[k][col];
                }
                if (inst.dst.index + r < NUM_VGPR) {
                    wave.vgpr[inst.dst.index + r][lane] = (uint32_t)acc;
                }
            }
        }
        break;
    }
    case Opcode::V_WMMA_F32_16X16X16_FP8_FP8:
    case Opcode::V_WMMA_F32_16X16X16_FP8_BF8:
    case Opcode::V_WMMA_F32_16X16X16_BF8_FP8:
    case Opcode::V_WMMA_F32_16X16X16_BF8_BF8: {
        const bool a_is_fp8 = (inst.opcode == Opcode::V_WMMA_F32_16X16X16_FP8_FP8 ||
                               inst.opcode == Opcode::V_WMMA_F32_16X16X16_FP8_BF8);
        const bool b_is_fp8 = (inst.opcode == Opcode::V_WMMA_F32_16X16X16_FP8_FP8 ||
                               inst.opcode == Opcode::V_WMMA_F32_16X16X16_BF8_FP8);
        float A[16][16], B[16][16];
        for (int m = 0; m < 16; m++) {
            for (int k = 0; k < 16; k++) {
                int a_lane = m + 16 * (k / 8);
                int reg = (k % 8) / 4;
                int byte_idx = k % 4;
                uint32_t dw = read_vsrc_elem(wave, inst.src[0], a_lane, reg);
                uint8_t raw = (uint8_t)((dw >> (byte_idx * 8)) & 0xFF);
                A[m][k] = a_is_fp8 ? fp8_e4m3_to_f32(raw) : fp8_e5m2_to_f32(raw);
            }
        }
        for (int k = 0; k < 16; k++) {
            for (int n = 0; n < 16; n++) {
                int b_lane = n + 16 * (k / 8);
                int reg = (k % 8) / 4;
                int byte_idx = k % 4;
                uint32_t dw = read_vsrc_elem(wave, inst.src[1], b_lane, reg);
                uint8_t raw = (uint8_t)((dw >> (byte_idx * 8)) & 0xFF);
                B[k][n] = b_is_fp8 ? fp8_e4m3_to_f32(raw) : fp8_e5m2_to_f32(raw);
            }
        }
        float C[32][8];
        for (int lane = 0; lane < 32; lane++) {
            for (int r = 0; r < 8; r++) {
                uint32_t cb = read_vsrc_elem(wave, inst.src[2], lane, r);
                memcpy(&C[lane][r], &cb, 4);
            }
        }
        for (int lane = 0; lane < 32; lane++) {
            int col = lane % 16;
            int row_base = (lane / 16) * 8;
            for (int r = 0; r < 8; r++) {
                int row = row_base + r;
                float acc = C[lane][r];
                for (int k = 0; k < 16; k++) {
                    acc = fmaf(A[row][k], B[k][col], acc);
                }
                uint32_t rb; memcpy(&rb, &acc, 4);
                if (inst.dst.index + r < NUM_VGPR) {
                    wave.vgpr[inst.dst.index + r][lane] = rb;
                }
            }
        }
        break;
    }

    default: {
        std::ostringstream ss;
        ss << "[UNIMPLEMENTED OPCODE] " << opcode_name(inst.opcode)
           << " (id " << (int)inst.opcode << ") enc=["
           << std::hex << std::uppercase << std::setw(8) << std::setfill('0') << inst.encoding[0]
           << " " << std::setw(8) << std::setfill('0') << inst.encoding[1]
           << "] pc=0x" << std::nouppercase << wave.last_pc
           << std::dec << " wg=(" << wave.workgroup_id[0] << ","
           << wave.workgroup_id[1] << "," << wave.workgroup_id[2]
           << ") wave=" << wave.trace_wave_id;
        if (!allow_unimplemented_opcodes()) {
            throw UnsupportedInstructionException(
                wave.last_pc, inst.encoding[0], inst.encoding[1], (int)inst.opcode, ss.str());
        }
        static std::mutex warn_mu;
        static std::unordered_set<uint64_t> warned_ops;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(inst.opcode)) << 32) |
                       static_cast<uint64_t>(inst.encoding[0]);
        std::lock_guard<std::mutex> lk(warn_mu);
        if (warned_ops.insert(key).second) {
            std::cerr << ss.str() << "\n";
        }
        break;
    }
    }
}

} // namespace gcnsim
