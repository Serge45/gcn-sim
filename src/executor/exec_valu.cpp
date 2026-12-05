#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"

namespace gcnsim::exec_detail {

bool exec_valu(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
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
    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
