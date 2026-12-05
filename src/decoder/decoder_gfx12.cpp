#include "decoder_common.h"

namespace gcnsim::decoder_detail {

// ---------------------------------------------------------------------------
// GFX12 (RDNA4 / gfx1201) instruction decoder
// ---------------------------------------------------------------------------

static Opcode decode_gfx12_vop1_op(uint32_t op) {
    switch (op) {
        case 0x00: return Opcode::V_NOP;
        case 0x01: return Opcode::V_MOV_B32;
        case 0x02: return Opcode::V_READFIRSTLANE_B32;
        case 0x03: return Opcode::V_CVT_I32_F64;
        case 0x04: return Opcode::V_CVT_F64_I32;
        case 0x05: return Opcode::V_CVT_F32_I32;
        case 0x06: return Opcode::V_CVT_F32_U32;
        case 0x07: return Opcode::V_CVT_U32_F32;
        case 0x08: return Opcode::V_CVT_I32_F32;
        case 0x0A: return Opcode::V_CVT_F16_F32;
        case 0x0B: return Opcode::V_CVT_F32_F16;
        case 0x0C: return Opcode::V_CVT_RPI_I32_F32;
        case 0x0D: return Opcode::V_CVT_FLR_I32_F32;
        case 0x0E: return Opcode::V_CVT_OFF_F32_I4;
        case 0x0F: return Opcode::V_CVT_F32_F64;
        case 0x10: return Opcode::V_CVT_F64_F32;
        case 0x11: return Opcode::V_CVT_F32_UBYTE0;
        case 0x12: return Opcode::V_CVT_F32_UBYTE1;
        case 0x13: return Opcode::V_CVT_F32_UBYTE2;
        case 0x14: return Opcode::V_CVT_F32_UBYTE3;
        case 0x15: return Opcode::V_CVT_U32_F64;
        case 0x16: return Opcode::V_CVT_F64_U32;
        case 0x17: return Opcode::V_TRUNC_F64;
        case 0x18: return Opcode::V_CEIL_F64;
        case 0x19: return Opcode::V_RNDNE_F64;
        case 0x1A: return Opcode::V_FLOOR_F64;
        case 0x20: return Opcode::V_FRACT_F32;
        case 0x21: return Opcode::V_TRUNC_F32;
        case 0x22: return Opcode::V_CEIL_F32;
        case 0x23: return Opcode::V_RNDNE_F32;
        case 0x24: return Opcode::V_FLOOR_F32;
        case 0x25: return Opcode::V_EXP_F32;
        case 0x27: return Opcode::V_LOG_F32;
        case 0x2A: return Opcode::V_RCP_F32;
        case 0x2B: return Opcode::V_RCP_IFLAG_F32;
        case 0x2E: return Opcode::V_RSQ_F32;
        case 0x2F: return Opcode::V_RCP_F64;
        case 0x31: return Opcode::V_RSQ_F64;
        case 0x33: return Opcode::V_SQRT_F32;
        case 0x34: return Opcode::V_SQRT_F64;
        case 0x35: return Opcode::V_SIN_F32;
        case 0x36: return Opcode::V_COS_F32;
        case 0x37: return Opcode::V_NOT_B32;
        case 0x38: return Opcode::V_BFREV_B32;
        case 0x39: return Opcode::V_FFBH_U32;  // v_clz_i32_u32
        case 0x3A: return Opcode::V_FFBL_B32;  // v_ctz_i32_b32
        case 0x3B: return Opcode::V_FFBH_I32;  // v_cls_i32
        case 0x3C: return Opcode::V_FREXP_EXP_I32_F64;
        case 0x3D: return Opcode::V_FREXP_MANT_F64;
        case 0x3E: return Opcode::V_FRACT_F64;
        case 0x3F: return Opcode::V_FREXP_EXP_I32_F32;
        case 0x40: return Opcode::V_FREXP_MANT_F32;
        case 0x50: return Opcode::V_CVT_F16_U16;
        case 0x51: return Opcode::V_CVT_F16_I16;
        case 0x52: return Opcode::V_CVT_U16_F16;
        case 0x53: return Opcode::V_CVT_I16_F16;
        case 0x54: return Opcode::V_RCP_F16;
        case 0x55: return Opcode::V_SQRT_F16;
        case 0x56: return Opcode::V_RSQ_F16;
        case 0x57: return Opcode::V_LOG_F16;
        case 0x58: return Opcode::V_EXP_F16;
        case 0x59: return Opcode::V_FREXP_MANT_F16;
        case 0x5A: return Opcode::V_FREXP_EXP_I16_F16;
        case 0x5B: return Opcode::V_FLOOR_F16;
        case 0x5C: return Opcode::V_CEIL_F16;
        case 0x5D: return Opcode::V_TRUNC_F16;
        case 0x5E: return Opcode::V_RNDNE_F16;
        case 0x5F: return Opcode::V_FRACT_F16;
        case 0x60: return Opcode::V_SIN_F16;
        case 0x61: return Opcode::V_COS_F16;
        case 0x6C: return Opcode::V_CVT_F32_FP8;
        case 0x6D: return Opcode::V_CVT_F32_BF8;
        default:   return Opcode::UNKNOWN;
    }
}

static Opcode decode_gfx12_vop2_op(uint32_t op) {
    switch (op) {
        case 0x01: return Opcode::V_CNDMASK_B32;
        case 0x02: return Opcode::V_ADD_F64;
        case 0x03: return Opcode::V_ADD_F32;
        case 0x04: return Opcode::V_SUB_F32;
        case 0x05: return Opcode::V_SUBREV_F32;
        case 0x06: return Opcode::V_MUL_F64;
        case 0x07: return Opcode::V_MUL_LEGACY_F32;
        case 0x08: return Opcode::V_MUL_F32;
        case 0x09: return Opcode::V_MUL_I32_I24;
        case 0x0A: return Opcode::V_MUL_HI_I32_I24;
        case 0x0B: return Opcode::V_MUL_U32_U24;
        case 0x0C: return Opcode::V_MUL_HI_U32_U24;
        case 0x0D: return Opcode::V_MIN_F64;
        case 0x0E: return Opcode::V_MAX_F64;
        case 0x11: return Opcode::V_MIN_I32;
        case 0x12: return Opcode::V_MAX_I32;
        case 0x13: return Opcode::V_MIN_U32;
        case 0x14: return Opcode::V_MAX_U32;
        case 0x15: return Opcode::V_MIN_F32;
        case 0x16: return Opcode::V_MAX_F32;
        case 0x18: return Opcode::V_LSHLREV_B32;
        case 0x19: return Opcode::V_LSHRREV_B32;
        case 0x1A: return Opcode::V_ASHRREV_I32;
        case 0x1B: return Opcode::V_AND_B32;
        case 0x1C: return Opcode::V_OR_B32;
        case 0x1D: return Opcode::V_XOR_B32;
        case 0x1E: return Opcode::V_XNOR_B32;
        case 0x1F: return Opcode::V_LSHLREV_B64;
        case 0x20: return Opcode::V_ADDC_CO_U32;    // v_add_co_ci_u32
        case 0x21: return Opcode::V_SUBB_CO_U32;    // v_sub_co_ci_u32
        case 0x22: return Opcode::V_SUBBREV_CO_U32; // v_subrev_co_ci_u32
        case 0x25: return Opcode::V_ADD_U32;        // v_add_nc_u32
        case 0x26: return Opcode::V_SUB_U32;        // v_sub_nc_u32
        case 0x27: return Opcode::V_SUBREV_U32;     // v_subrev_nc_u32
        case 0x2B: return Opcode::V_FMAC_F32;
        case 0x2C: return Opcode::V_FMAMK_F32;
        case 0x2D: return Opcode::V_FMAAK_F32;
        case 0x2F: return Opcode::V_CVT_PKRTZ_F16_F32;
        case 0x30: return Opcode::V_MIN_F16;
        case 0x31: return Opcode::V_MAX_F16;
        case 0x32: return Opcode::V_ADD_F16;
        case 0x33: return Opcode::V_SUB_F16;
        case 0x34: return Opcode::V_SUBREV_F16;
        case 0x35: return Opcode::V_MUL_F16;
        case 0x36: return Opcode::V_FMAC_F16;
        case 0x3B: return Opcode::V_LDEXP_F16;
        default:   return Opcode::UNKNOWN;
    }
}

static Opcode decode_gfx12_vopc_op(uint32_t op, bool is_cmpx) {
    uint32_t base = op & 0x7F;
    if (!is_cmpx) {
        switch (base) {
            case 0x01: return Opcode::V_CMP_LT_F16;
            case 0x02: return Opcode::V_CMP_EQ_F16;
            case 0x03: return Opcode::V_CMP_LE_F16;
            case 0x04: return Opcode::V_CMP_GT_F16;
            case 0x05: return Opcode::V_CMP_LG_F16;
            case 0x06: return Opcode::V_CMP_GE_F16;
            case 0x07: return Opcode::V_CMP_O_F16;
            case 0x08: return Opcode::V_CMP_U_F16;
            case 0x09: return Opcode::V_CMP_NGE_F16;
            case 0x0A: return Opcode::V_CMP_NLG_F16;
            case 0x0B: return Opcode::V_CMP_NGT_F16;
            case 0x0C: return Opcode::V_CMP_NLE_F16;
            case 0x0D: return Opcode::V_CMP_NEQ_F16;
            case 0x0E: return Opcode::V_CMP_NLT_F16;
            case 0x10: return Opcode::V_CMP_F_F32;
            case 0x11: return Opcode::V_CMP_LT_F32;
            case 0x12: return Opcode::V_CMP_EQ_F32;
            case 0x13: return Opcode::V_CMP_LE_F32;
            case 0x14: return Opcode::V_CMP_GT_F32;
            case 0x15: return Opcode::V_CMP_LG_F32;
            case 0x16: return Opcode::V_CMP_GE_F32;
            case 0x17: return Opcode::V_CMP_O_F32;
            case 0x18: return Opcode::V_CMP_U_F32;
            case 0x19: return Opcode::V_CMP_NGE_F32;
            case 0x1A: return Opcode::V_CMP_NLG_F32;
            case 0x1B: return Opcode::V_CMP_NGT_F32;
            case 0x1C: return Opcode::V_CMP_NLE_F32;
            case 0x1D: return Opcode::V_CMP_NEQ_F32;
            case 0x1E: return Opcode::V_CMP_NLT_F32;
            case 0x1F: return Opcode::V_CMP_TRU_F32;
            case 0x20: return Opcode::V_CMP_F_F64;
            case 0x21: return Opcode::V_CMP_LT_F64;
            case 0x22: return Opcode::V_CMP_EQ_F64;
            case 0x23: return Opcode::V_CMP_LE_F64;
            case 0x24: return Opcode::V_CMP_GT_F64;
            case 0x25: return Opcode::V_CMP_LG_F64;
            case 0x26: return Opcode::V_CMP_GE_F64;
            case 0x27: return Opcode::V_CMP_O_F64;
            case 0x28: return Opcode::V_CMP_U_F64;
            case 0x29: return Opcode::V_CMP_NGE_F64;
            case 0x2A: return Opcode::V_CMP_NLG_F64;
            case 0x2B: return Opcode::V_CMP_NGT_F64;
            case 0x2C: return Opcode::V_CMP_NLE_F64;
            case 0x2D: return Opcode::V_CMP_NEQ_F64;
            case 0x2E: return Opcode::V_CMP_NLT_F64;
            case 0x2F: return Opcode::V_CMP_TRU_F64;
            case 0x31: return Opcode::V_CMP_LT_I16;
            case 0x32: return Opcode::V_CMP_EQ_I16;
            case 0x33: return Opcode::V_CMP_LE_I16;
            case 0x34: return Opcode::V_CMP_GT_I16;
            case 0x35: return Opcode::V_CMP_NE_I16;
            case 0x36: return Opcode::V_CMP_GE_I16;
            case 0x39: return Opcode::V_CMP_LT_U16;
            case 0x3A: return Opcode::V_CMP_EQ_U16;
            case 0x3B: return Opcode::V_CMP_LE_U16;
            case 0x3C: return Opcode::V_CMP_GT_U16;
            case 0x3D: return Opcode::V_CMP_NE_U16;
            case 0x3E: return Opcode::V_CMP_GE_U16;
            case 0x41: return Opcode::V_CMP_LT_I32;
            case 0x42: return Opcode::V_CMP_EQ_I32;
            case 0x43: return Opcode::V_CMP_LE_I32;
            case 0x44: return Opcode::V_CMP_GT_I32;
            case 0x45: return Opcode::V_CMP_NE_I32;
            case 0x46: return Opcode::V_CMP_GE_I32;
            case 0x49: return Opcode::V_CMP_LT_U32;
            case 0x4A: return Opcode::V_CMP_EQ_U32;
            case 0x4B: return Opcode::V_CMP_LE_U32;
            case 0x4C: return Opcode::V_CMP_GT_U32;
            case 0x4D: return Opcode::V_CMP_NE_U32;
            case 0x4E: return Opcode::V_CMP_GE_U32;
            case 0x51: return Opcode::V_CMP_LT_I64;
            case 0x52: return Opcode::V_CMP_EQ_I64;
            case 0x53: return Opcode::V_CMP_LE_I64;
            case 0x54: return Opcode::V_CMP_GT_I64;
            case 0x55: return Opcode::V_CMP_NE_I64;
            case 0x56: return Opcode::V_CMP_GE_I64;
            case 0x59: return Opcode::V_CMP_LT_U64;
            case 0x5A: return Opcode::V_CMP_EQ_U64;
            case 0x5B: return Opcode::V_CMP_LE_U64;
            case 0x5C: return Opcode::V_CMP_GT_U64;
            case 0x5D: return Opcode::V_CMP_NE_U64;
            case 0x5E: return Opcode::V_CMP_GE_U64;
            case 0x7D: return Opcode::V_CMP_CLASS_F16;
            case 0x7E: return Opcode::V_CMP_CLASS_F32;
            case 0x7F: return Opcode::V_CMP_CLASS_F64;
            default:   return Opcode::UNKNOWN;
        }
    } else {
        switch (base) {
            case 0x01: return Opcode::V_CMPX_LT_F16;
            case 0x02: return Opcode::V_CMPX_EQ_F16;
            case 0x03: return Opcode::V_CMPX_LE_F16;
            case 0x04: return Opcode::V_CMPX_GT_F16;
            case 0x05: return Opcode::V_CMPX_LG_F16;
            case 0x06: return Opcode::V_CMPX_GE_F16;
            case 0x11: return Opcode::V_CMPX_LT_F32;
            case 0x12: return Opcode::V_CMPX_EQ_F32;
            case 0x13: return Opcode::V_CMPX_LE_F32;
            case 0x14: return Opcode::V_CMPX_GT_F32;
            case 0x15: return Opcode::V_CMPX_LG_F32;
            case 0x16: return Opcode::V_CMPX_GE_F32;
            case 0x17: return Opcode::V_CMPX_O_F32;
            case 0x18: return Opcode::V_CMPX_U_F32;
            case 0x19: return Opcode::V_CMPX_NGE_F32;
            case 0x1A: return Opcode::V_CMPX_NLG_F32;
            case 0x1B: return Opcode::V_CMPX_NGT_F32;
            case 0x1C: return Opcode::V_CMPX_NLE_F32;
            case 0x1D: return Opcode::V_CMPX_NEQ_F32;
            case 0x1E: return Opcode::V_CMPX_NLT_F32;
            case 0x21: return Opcode::V_CMPX_LT_F64;
            case 0x22: return Opcode::V_CMPX_EQ_F64;
            case 0x23: return Opcode::V_CMPX_LE_F64;
            case 0x24: return Opcode::V_CMPX_GT_F64;
            case 0x25: return Opcode::V_CMPX_LG_F64;
            case 0x26: return Opcode::V_CMPX_GE_F64;
            case 0x31: return Opcode::V_CMPX_LT_I16;
            case 0x32: return Opcode::V_CMPX_EQ_I16;
            case 0x33: return Opcode::V_CMPX_LE_I16;
            case 0x34: return Opcode::V_CMPX_GT_I16;
            case 0x35: return Opcode::V_CMPX_NE_I16;
            case 0x36: return Opcode::V_CMPX_GE_I16;
            case 0x39: return Opcode::V_CMPX_LT_U16;
            case 0x3A: return Opcode::V_CMPX_EQ_U16;
            case 0x3B: return Opcode::V_CMPX_LE_U16;
            case 0x3C: return Opcode::V_CMPX_GT_U16;
            case 0x3D: return Opcode::V_CMPX_NE_U16;
            case 0x3E: return Opcode::V_CMPX_GE_U16;
            case 0x41: return Opcode::V_CMPX_LT_I32;
            case 0x42: return Opcode::V_CMPX_EQ_I32;
            case 0x43: return Opcode::V_CMPX_LE_I32;
            case 0x44: return Opcode::V_CMPX_GT_I32;
            case 0x45: return Opcode::V_CMPX_NE_I32;
            case 0x46: return Opcode::V_CMPX_GE_I32;
            case 0x49: return Opcode::V_CMPX_LT_U32;
            case 0x4A: return Opcode::V_CMPX_EQ_U32;
            case 0x4B: return Opcode::V_CMPX_LE_U32;
            case 0x4C: return Opcode::V_CMPX_GT_U32;
            case 0x4D: return Opcode::V_CMPX_NE_U32;
            case 0x4E: return Opcode::V_CMPX_GE_U32;
            case 0x51: return Opcode::V_CMPX_LT_I64;
            case 0x52: return Opcode::V_CMPX_EQ_I64;
            case 0x53: return Opcode::V_CMPX_LE_I64;
            case 0x54: return Opcode::V_CMPX_GT_I64;
            case 0x55: return Opcode::V_CMPX_NE_I64;
            case 0x56: return Opcode::V_CMPX_GE_I64;
            case 0x59: return Opcode::V_CMPX_LT_U64;
            case 0x5A: return Opcode::V_CMPX_EQ_U64;
            case 0x5B: return Opcode::V_CMPX_LE_U64;
            case 0x5C: return Opcode::V_CMPX_GT_U64;
            case 0x5D: return Opcode::V_CMPX_NE_U64;
            case 0x5E: return Opcode::V_CMPX_GE_U64;
            default:   return Opcode::UNKNOWN;
        }
    }
}

static Opcode decode_gfx12_vopd_op(uint32_t op) {
    switch (op) {
        case 0x00: return Opcode::V_FMAC_F32;
        case 0x01: return Opcode::V_FMAAK_F32;
        case 0x02: return Opcode::V_FMAMK_F32;
        case 0x03: return Opcode::V_MUL_F32;
        case 0x04: return Opcode::V_ADD_F32;
        case 0x05: return Opcode::V_SUB_F32;
        case 0x06: return Opcode::V_SUBREV_F32;
        case 0x07: return Opcode::V_MUL_LEGACY_F32;
        case 0x08: return Opcode::V_MOV_B32;
        case 0x09: return Opcode::V_CNDMASK_B32;
        case 0x0A: return Opcode::V_MAX_F32;
        case 0x0B: return Opcode::V_MIN_F32;
        case 0x0C: return Opcode::V_DOT2C_F32_F16;
        case 0x10: return Opcode::V_ADD_U32;
        case 0x11: return Opcode::V_LSHLREV_B32;
        case 0x12: return Opcode::V_AND_B32;
        default:   return Opcode::UNKNOWN;
    }
}

Instruction decode_gfx12(const uint8_t* pc) {
    Instruction inst;
    uint32_t w0 = read_u32_le(pc);
    inst.encoding[0] = w0;

    if (w0 == 0) {
        inst.format = InstFormat::SOPP;
        inst.opcode = Opcode::S_ENDPGM;
        inst.size_bytes = 4;
        return inst;
    }

    uint32_t top8 = w0 >> 24;
    uint32_t top6 = w0 >> 26;
    uint32_t top9 = w0 >> 23;

    // 1. SOPP: [31:23] == 0x17F (0xBF800000..0xBFFFFFFF)
    if (top9 == 0x17F) {
        inst.format = InstFormat::SOPP;
        inst.size_bytes = 4;
        uint32_t op = (w0 >> 16) & 0x7F;
        inst.simm16 = (int16_t)(w0 & 0xFFFF);
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_NOP; break;
            case 0x01: inst.opcode = Opcode::S_SETHALT; break;
            case 0x02: inst.opcode = Opcode::S_SLEEP; break;
            case 0x03: inst.opcode = Opcode::S_SETPRIO; break;
            case 0x05: inst.opcode = Opcode::S_CLAUSE; break;
            case 0x07: inst.opcode = Opcode::S_DELAY_ALU; break;
            case 0x08: inst.opcode = Opcode::S_WAIT_ALU; break;
            case 0x14: inst.opcode = Opcode::S_BARRIER_WAIT; break;
            case 0x1F: inst.opcode = Opcode::S_ENDPGM; break; // s_code_end
            case 0x20: inst.opcode = Opcode::S_BRANCH; break;
            case 0x21: inst.opcode = Opcode::S_CBRANCH_SCC0; break;
            case 0x22: inst.opcode = Opcode::S_CBRANCH_SCC1; break;
            case 0x23: inst.opcode = Opcode::S_CBRANCH_VCCZ; break;
            case 0x24: inst.opcode = Opcode::S_CBRANCH_VCCNZ; break;
            case 0x25: inst.opcode = Opcode::S_CBRANCH_EXECZ; break;
            case 0x26: inst.opcode = Opcode::S_CBRANCH_EXECNZ; break;
            case 0x30: inst.opcode = Opcode::S_ENDPGM; break;
            case 0x34: inst.opcode = Opcode::S_WAKEUP; break;
            case 0x36: inst.opcode = Opcode::S_SENDMSG; break;
            case 0x37: inst.opcode = Opcode::S_SENDMSGHALT; break;
            case 0x40: inst.opcode = Opcode::S_WAIT_LOADCNT; inst.wait_vmcnt = (uint8_t)(w0 & 0x3F); break;
            case 0x41: inst.opcode = Opcode::S_WAIT_STORECNT; inst.wait_vmcnt = (uint8_t)(w0 & 0x3F); break;
            case 0x46: inst.opcode = Opcode::S_WAIT_DSCNT; inst.wait_lgkmcnt = (uint8_t)(w0 & 0x3F); break;
            case 0x47: inst.opcode = Opcode::S_WAIT_KMCNT; inst.wait_lgkmcnt = (uint8_t)(w0 & 0x3F); break;
            case 0x48:
                inst.opcode = Opcode::S_WAIT_LOADCNT_DSCNT;
                inst.wait_vmcnt   = (uint8_t)((w0 >> 8) & 0x3F);
                inst.wait_lgkmcnt = (uint8_t)(w0 & 0x3F);
                break;
            case 0x49:
                inst.opcode = Opcode::S_WAIT_STORECNT_DSCNT;
                inst.wait_vmcnt   = (uint8_t)((w0 >> 8) & 0x3F);
                inst.wait_lgkmcnt = (uint8_t)(w0 & 0x3F);
                break;
            default:   inst.opcode = Opcode::S_NOP; break;
        }
        return inst;
    }

    // 2. SOPC: [31:23] == 0x17E (0xBF000000..0xBF7FFFFF)
    if (top9 == 0x17E) {
        inst.format = InstFormat::SOPC;
        uint32_t op   = (w0 >> 16) & 0x7F;
        uint32_t src0 = w0 & 0xFF;
        uint32_t src1 = (w0 >> 8) & 0xFF;
        bool has_literal = (src0 == 255) || (src1 == 255);
        const uint8_t* lit_ptr = has_literal ? (pc + 4) : nullptr;
        inst.size_bytes = has_literal ? 8 : 4;
        if (has_literal) inst.encoding[1] = read_u32_le(pc + 4);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        inst.src[1] = decode_src(src1, lit_ptr, true);
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_CMP_EQ_I32; break;
            case 0x01: inst.opcode = Opcode::S_CMP_LG_I32; break;
            case 0x02: inst.opcode = Opcode::S_CMP_GT_I32; break;
            case 0x03: inst.opcode = Opcode::S_CMP_GE_I32; break;
            case 0x04: inst.opcode = Opcode::S_CMP_LT_I32; break;
            case 0x05: inst.opcode = Opcode::S_CMP_LE_I32; break;
            case 0x06: inst.opcode = Opcode::S_CMP_EQ_U32; break;
            case 0x07: inst.opcode = Opcode::S_CMP_LG_U32; break;
            case 0x08: inst.opcode = Opcode::S_CMP_GT_U32; break;
            case 0x09: inst.opcode = Opcode::S_CMP_GE_U32; break;
            case 0x0A: inst.opcode = Opcode::S_CMP_LT_U32; break;
            case 0x0B: inst.opcode = Opcode::S_CMP_LE_U32; break;
            case 0x0C: inst.opcode = Opcode::S_BITCMP0_B32; break;
            case 0x0D: inst.opcode = Opcode::S_BITCMP1_B32; break;
            case 0x0E: inst.opcode = Opcode::S_BITCMP0_B64; break;
            case 0x0F: inst.opcode = Opcode::S_BITCMP1_B64; break;
            case 0x10: inst.opcode = Opcode::S_CMP_EQ_U64; break;
            case 0x11: inst.opcode = Opcode::S_CMP_LG_U64; break;
            case 0x42: inst.opcode = Opcode::S_CMP_EQ_F32; break;
            case 0x4D: inst.opcode = Opcode::S_CMP_NEQ_F32; break;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 3. SOP1: [31:23] == 0x17D (0xBE800000..0xBEFFFFFF)
    if (top9 == 0x17D) {
        inst.format = InstFormat::SOP1;
        uint32_t op   = (w0 >> 8) & 0xFF;
        uint32_t sdst = (w0 >> 16) & 0x7F;
        uint32_t src0 = w0 & 0xFF;
        bool has_literal = (src0 == 255);
        const uint8_t* lit_ptr = has_literal ? (pc + 4) : nullptr;
        inst.size_bytes = has_literal ? 8 : 4;
        if (has_literal) inst.encoding[1] = read_u32_le(pc + 4);
        inst.dst    = decode_sdst(sdst, true);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_MOV_B32; break;
            case 0x01: inst.opcode = Opcode::S_MOV_B64; break;
            case 0x02: inst.opcode = Opcode::S_CMOV_B32; break;
            case 0x03: inst.opcode = Opcode::S_CMOV_B64; break;
            case 0x04: inst.opcode = Opcode::S_BREV_B32; break;
            case 0x05: inst.opcode = Opcode::S_BREV_B64; break;
            case 0x08: inst.opcode = Opcode::S_FF1_I32_B32; break;   // s_ctz_i32_b32
            case 0x09: inst.opcode = Opcode::S_FF1_I32_B64; break;   // s_ctz_i32_b64
            case 0x0A: inst.opcode = Opcode::S_FLBIT_I32_B32; break; // s_clz_i32_u32
            case 0x0B: inst.opcode = Opcode::S_FLBIT_I32_B64; break; // s_clz_i32_u64
            case 0x0C: inst.opcode = Opcode::S_FLBIT_I32; break;     // s_cls_i32
            case 0x0D: inst.opcode = Opcode::S_FLBIT_I32_I64; break; // s_cls_i32_i64
            case 0x0E: inst.opcode = Opcode::S_SEXT_I32_I8; break;
            case 0x0F: inst.opcode = Opcode::S_SEXT_I32_I16; break;
            case 0x10: inst.opcode = Opcode::S_BITSET0_B32; break;
            case 0x11: inst.opcode = Opcode::S_BITSET0_B64; break;
            case 0x12: inst.opcode = Opcode::S_BITSET1_B32; break;
            case 0x13: inst.opcode = Opcode::S_BITSET1_B64; break;
            case 0x15: inst.opcode = Opcode::S_ABS_I32; break;
            case 0x16: inst.opcode = Opcode::S_BCNT0_I32_B32; break;
            case 0x17: inst.opcode = Opcode::S_BCNT0_I32_B64; break;
            case 0x18: inst.opcode = Opcode::S_BCNT1_I32_B32; break;
            case 0x19: inst.opcode = Opcode::S_BCNT1_I32_B64; break;
            case 0x1E: inst.opcode = Opcode::S_NOT_B32; break;
            case 0x1F: inst.opcode = Opcode::S_NOT_B64; break;
            case 0x20: inst.opcode = Opcode::S_AND_SAVEEXEC_B32; break;
            case 0x21: inst.opcode = Opcode::S_AND_SAVEEXEC_B64; break;
            case 0x22: inst.opcode = Opcode::S_OR_SAVEEXEC_B32; break;
            case 0x23: inst.opcode = Opcode::S_OR_SAVEEXEC_B64; break;
            case 0x24: inst.opcode = Opcode::S_XOR_SAVEEXEC_B32; break;
            case 0x25: inst.opcode = Opcode::S_XOR_SAVEEXEC_B64; break;
            case 0x30: inst.opcode = Opcode::S_ANDN2_SAVEEXEC_B32; break;
            case 0x31: inst.opcode = Opcode::S_ANDN2_SAVEEXEC_B64; break;
            case 0x32: inst.opcode = Opcode::S_ORN2_SAVEEXEC_B32; break;
            case 0x33: inst.opcode = Opcode::S_ORN2_SAVEEXEC_B64; break;
            case 0x40: inst.opcode = Opcode::S_MOVRELS_B32; break;
            case 0x41: inst.opcode = Opcode::S_MOVRELS_B64; break;
            case 0x42: inst.opcode = Opcode::S_MOVRELD_B32; break;
            case 0x43: inst.opcode = Opcode::S_MOVRELD_B64; break;
            case 0x47: inst.opcode = Opcode::S_GETPC_B64; break;
            case 0x48: inst.opcode = Opcode::S_SETPC_B64; break;
            case 0x49: inst.opcode = Opcode::S_SWAPPC_B64; break;
            case 0x4E: inst.opcode = Opcode::S_BARRIER_SIGNAL; break;
            case 0x62: inst.opcode = Opcode::S_TRUNC_F32; break;
            case 0x64: inst.opcode = Opcode::S_CVT_F32_I32; break;
            case 0x65: inst.opcode = Opcode::S_CVT_F32_U32; break;
            case 0x66: inst.opcode = Opcode::S_CVT_I32_F32; break;
            case 0x67: inst.opcode = Opcode::S_CVT_U32_F32; break;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 4. SOPK: [31:28] == 0xB (0xB0000000..0xBDFFFFFF)
    if ((w0 >> 28) == 0xB) {
        inst.format = InstFormat::SOPK;
        uint32_t op   = (w0 >> 23) & 0x1F;
        uint32_t sdst = (w0 >> 16) & 0x7F;
        inst.simm16   = (int16_t)(w0 & 0xFFFF);
        inst.dst      = decode_sdst(sdst, true);
        inst.size_bytes = 4;
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_MOVK_I32; break;
            case 0x01: inst.opcode = Opcode::S_CMOVK_I32; break;
            case 0x02: inst.opcode = Opcode::S_CMPK_EQ_I32; break;
            case 0x03: inst.opcode = Opcode::S_CMPK_LG_I32; break;
            case 0x04: inst.opcode = Opcode::S_CMPK_GT_I32; break;
            case 0x05: inst.opcode = Opcode::S_CMPK_GE_I32; break;
            case 0x06: inst.opcode = Opcode::S_CMPK_LT_I32; break;
            case 0x07: inst.opcode = Opcode::S_CMPK_LE_I32; break;
            case 0x08: inst.opcode = Opcode::S_CMPK_EQ_U32; break;
            case 0x09: inst.opcode = Opcode::S_CMPK_LG_U32; break;
            case 0x0A: inst.opcode = Opcode::S_CMPK_GT_U32; break;
            case 0x0B: inst.opcode = Opcode::S_CMPK_GE_U32; break;
            case 0x0C: inst.opcode = Opcode::S_CMPK_LT_U32; break;
            case 0x0D: inst.opcode = Opcode::S_CMPK_LE_U32; break;
            case 0x0E:
            case 0x0F: inst.opcode = Opcode::S_ADDK_I32; break;
            case 0x10: inst.opcode = Opcode::S_MULK_I32; break;
            case 0x11: inst.opcode = Opcode::S_GETREG_B32; break;
            case 0x12: inst.opcode = Opcode::S_SETREG_B32; break;
            case 0x13:
                inst.opcode = Opcode::S_SETREG_IMM32_B32;
                inst.size_bytes = 8;
                inst.encoding[1] = read_u32_le(pc + 4);
                inst.src[0].kind = Operand::Kind::LITERAL;
                inst.src[0].imm  = inst.encoding[1];
                break;
            default: inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 5. SOP2: [31:30] == 2 (0x80000000..0xAFFFFFFF)
    if ((w0 >> 30) == 2) {
        inst.format = InstFormat::SOP2;
        uint32_t op   = (w0 >> 23) & 0x7F;
        uint32_t sdst = (w0 >> 16) & 0x7F;
        uint32_t src0 = w0 & 0xFF;
        uint32_t src1 = (w0 >> 8) & 0xFF;
        bool is_fma_lit = (op == 0x46 || op == 0x47); // s_fmamk_f32 / s_fmaak_f32 always have 32-bit literal
        bool has_literal = (src0 == 255) || (src1 == 255) || is_fma_lit;
        const uint8_t* lit_ptr = has_literal ? (pc + 4) : nullptr;
        inst.size_bytes = has_literal ? 8 : 4;
        if (has_literal) inst.encoding[1] = read_u32_le(pc + 4);
        inst.dst    = decode_sdst(sdst, true);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        inst.src[1] = decode_src(src1, lit_ptr, true);
        if (is_fma_lit) {
            inst.src[2].kind = Operand::Kind::LITERAL;
            inst.src[2].imm  = inst.encoding[1];
        }
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_ADD_U32; break;
            case 0x01: inst.opcode = Opcode::S_SUB_U32; break;
            case 0x02: inst.opcode = Opcode::S_ADD_I32; break;
            case 0x03: inst.opcode = Opcode::S_SUB_I32; break;
            case 0x04: inst.opcode = Opcode::S_ADDC_U32; break;
            case 0x05: inst.opcode = Opcode::S_SUBB_U32; break;
            case 0x06: inst.opcode = Opcode::S_ABSDIFF_I32; break;
            case 0x08: inst.opcode = Opcode::S_LSHL_B32; break;
            case 0x09: inst.opcode = Opcode::S_LSHL_B64; break;
            case 0x0A: inst.opcode = Opcode::S_LSHR_B32; break;
            case 0x0B: inst.opcode = Opcode::S_LSHR_B64; break;
            case 0x0C: inst.opcode = Opcode::S_ASHR_I32; break;
            case 0x0D: inst.opcode = Opcode::S_ASHR_I64; break;
            case 0x0E: inst.opcode = Opcode::S_LSHL1_ADD_U32; break;
            case 0x0F: inst.opcode = Opcode::S_LSHL2_ADD_U32; break;
            case 0x10: inst.opcode = Opcode::S_LSHL3_ADD_U32; break;
            case 0x11: inst.opcode = Opcode::S_LSHL4_ADD_U32; break;
            case 0x12: inst.opcode = Opcode::S_MIN_I32; break;
            case 0x13: inst.opcode = Opcode::S_MIN_U32; break;
            case 0x14: inst.opcode = Opcode::S_MAX_I32; break;
            case 0x15: inst.opcode = Opcode::S_MAX_U32; break;
            case 0x16: inst.opcode = Opcode::S_AND_B32; break;
            case 0x17: inst.opcode = Opcode::S_AND_B64; break;
            case 0x18: inst.opcode = Opcode::S_OR_B32; break;
            case 0x19: inst.opcode = Opcode::S_OR_B64; break;
            case 0x1A: inst.opcode = Opcode::S_XOR_B32; break;
            case 0x1B: inst.opcode = Opcode::S_XOR_B64; break;
            case 0x1C: inst.opcode = Opcode::S_NAND_B32; break;
            case 0x1D: inst.opcode = Opcode::S_NAND_B64; break;
            case 0x1E: inst.opcode = Opcode::S_NOR_B32; break;
            case 0x1F: inst.opcode = Opcode::S_NOR_B64; break;
            case 0x20: inst.opcode = Opcode::S_XNOR_B32; break;
            case 0x21: inst.opcode = Opcode::S_XNOR_B64; break;
            case 0x22: inst.opcode = Opcode::S_ANDN2_B32; break; // s_and_not1_b32
            case 0x23: inst.opcode = Opcode::S_ANDN2_B64; break;
            case 0x24: inst.opcode = Opcode::S_ORN2_B32; break;  // s_or_not1_b32
            case 0x25: inst.opcode = Opcode::S_ORN2_B64; break;
            case 0x26: inst.opcode = Opcode::S_BFE_U32; break;
            case 0x27: inst.opcode = Opcode::S_BFE_I32; break;
            case 0x28: inst.opcode = Opcode::S_BFE_U64; break;
            case 0x29: inst.opcode = Opcode::S_BFE_I64; break;
            case 0x2A: inst.opcode = Opcode::S_BFM_B32; break;
            case 0x2B: inst.opcode = Opcode::S_BFM_B64; break;
            case 0x2C: inst.opcode = Opcode::S_MUL_I32; break;
            case 0x2D: inst.opcode = Opcode::S_MUL_HI_U32; break;
            case 0x2E: inst.opcode = Opcode::S_MUL_HI_I32; break;
            case 0x30: inst.opcode = Opcode::S_CSELECT_B32; break;
            case 0x31: inst.opcode = Opcode::S_CSELECT_B64; break;
            case 0x32: inst.opcode = Opcode::S_PACK_LL_B32_B16; break;
            case 0x33: inst.opcode = Opcode::S_PACK_LH_B32_B16; break;
            case 0x34: inst.opcode = Opcode::S_PACK_HH_B32_B16; break;
            case 0x44: inst.opcode = Opcode::S_MUL_F32; break;
            case 0x46: inst.opcode = Opcode::S_FMAMK_F32; break;
            case 0x47: inst.opcode = Opcode::S_FMAAK_F32; break;
            case 0x50: inst.opcode = Opcode::S_ADD_U32; break; // s_add_nc_u32
            case 0x51: inst.opcode = Opcode::S_SUB_U32; break; // s_sub_nc_u32
            case 0x53: inst.opcode = Opcode::S_ADD_NC_U64; break;
            case 0x54: inst.opcode = Opcode::S_SUB_NC_U64; break;
            case 0x55: inst.opcode = Opcode::S_MUL_U64; break;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 6. SMEM: [31:26] == 0x3D (0xF4000000..0xF7FFFFFF)
    if (top6 == 0x3D) {
        inst.format = InstFormat::SMEM;
        inst.size_bytes = 8;
        uint32_t w1 = read_u32_le(pc + 4);
        inst.encoding[1] = w1;
        uint32_t sbase = (w0 & 0x3F) << 1;
        uint32_t sdst  = (w0 >> 6) & 0x7F;
        uint32_t op    = (w0 >> 13) & 0xFF;
        inst.dst       = decode_sdst(sdst, true);
        inst.src[0]    = decode_sdst(sbase, true);
        // Sign-extend 24-bit immediate offset in w1[23:0]
        int32_t ioff = (int32_t)(w1 & 0xFFFFFF);
        if (ioff & 0x800000) ioff |= ~0xFFFFFF;
        inst.smem_offset = ioff;
        uint32_t soff_enc = (w1 >> 25) & 0x7F;
        if (soff_enc < 106 || (soff_enc >= 108 && soff_enc <= 123)) {
            inst.src[1].kind  = Operand::Kind::SGPR;
            inst.src[1].index = soff_enc;
        } else {
            inst.src[1].kind = Operand::Kind::INLINE_CONST;
            inst.src[1].imm  = 0;
        }
        switch (op) {
            case 0x00: inst.opcode = Opcode::S_LOAD_DWORD; break;
            case 0x01: inst.opcode = Opcode::S_LOAD_DWORDX2; break;
            case 0x02: inst.opcode = Opcode::S_LOAD_DWORDX4; break;
            case 0x03: inst.opcode = Opcode::S_LOAD_DWORDX8; break;
            case 0x04: inst.opcode = Opcode::S_LOAD_DWORDX16; break;
            case 0x05: inst.opcode = Opcode::S_LOAD_DWORDX3; break; // s_load_b96
            case 0x08: inst.opcode = Opcode::S_STORE_DWORD; break;
            case 0x09: inst.opcode = Opcode::S_STORE_DWORDX2; break;
            case 0x0A: inst.opcode = Opcode::S_STORE_DWORDX4; break;
            case 0x10: inst.opcode = Opcode::S_BUFFER_LOAD_DWORD; break;
            case 0x11: inst.opcode = Opcode::S_BUFFER_LOAD_DWORDX2; break;
            case 0x12: inst.opcode = Opcode::S_BUFFER_LOAD_DWORDX4; break;
            case 0x13: inst.opcode = Opcode::S_BUFFER_LOAD_DWORDX8; break;
            case 0x14: inst.opcode = Opcode::S_BUFFER_LOAD_DWORDX16; break;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 7. 96-bit VFLAT / VSCRATCH / VGLOBAL: top8 == 0xEC, 0xED, 0xEE
    if (top8 == 0xEC || top8 == 0xED || top8 == 0xEE) {
        inst.format = (top8 == 0xED) ? InstFormat::FLAT_SCRATCH : InstFormat::FLAT_GLOBAL;
        inst.size_bytes = 12;
        uint32_t w1 = read_u32_le(pc + 4);
        uint32_t w2 = read_u32_le(pc + 8);
        inst.encoding[1] = w1;
        inst.encoding[2] = w2;

        uint32_t saddr = w0 & 0x7F;
        uint32_t op    = (w0 >> 14) & 0xFF;
        uint32_t vdst  = w1 & 0xFF;
        uint32_t vdata = (w1 >> 23) & 0xFF;
        uint32_t vaddr = w2 & 0xFF;
        int32_t  ioff  = (int32_t)w2 >> 8; // 24-bit signed offset in w2[31:8]
        inst.flat_offset = ioff;

        bool is_scratch = (top8 == 0xED);
        bool is_global  = (top8 == 0xEE);
        bool is_store   = false;
        switch (op) {
            case 0x10: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_UBYTE : Opcode::FLAT_LOAD_UBYTE; break;
            case 0x11: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_SBYTE : Opcode::FLAT_LOAD_SBYTE; break;
            case 0x12: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_USHORT : Opcode::FLAT_LOAD_USHORT; break;
            case 0x13: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_SSHORT : Opcode::FLAT_LOAD_SSHORT; break;
            case 0x14: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_DWORD : Opcode::FLAT_LOAD_DWORD; break;
            case 0x15: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_DWORDX2 : Opcode::FLAT_LOAD_DWORDX2; break;
            case 0x16: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_DWORDX3 : Opcode::FLAT_LOAD_DWORDX3; break;
            case 0x17: inst.opcode = is_global ? Opcode::GLOBAL_LOAD_DWORDX4 : Opcode::FLAT_LOAD_DWORDX4; break;
            case 0x18: inst.opcode = is_global ? Opcode::GLOBAL_STORE_BYTE : Opcode::FLAT_STORE_BYTE; is_store = true; break;
            case 0x19: inst.opcode = is_global ? Opcode::GLOBAL_STORE_SHORT : Opcode::FLAT_STORE_SHORT; is_store = true; break;
            case 0x1A: inst.opcode = is_global ? Opcode::GLOBAL_STORE_DWORD : Opcode::FLAT_STORE_DWORD; is_store = true; break;
            case 0x1B: inst.opcode = is_global ? Opcode::GLOBAL_STORE_DWORDX2 : Opcode::FLAT_STORE_DWORDX2; is_store = true; break;
            case 0x1C: inst.opcode = is_global ? Opcode::GLOBAL_STORE_DWORDX3 : Opcode::FLAT_STORE_DWORDX3; is_store = true; break;
            case 0x1D: inst.opcode = is_global ? Opcode::GLOBAL_STORE_DWORDX4 : Opcode::FLAT_STORE_DWORDX4; is_store = true; break;
            case 0x20: inst.opcode = is_scratch ? Opcode::SCRATCH_LOAD_SHORT_D16 : Opcode::GLOBAL_LOAD_SHORT_D16; break;
            case 0x23: inst.opcode = is_scratch ? Opcode::SCRATCH_LOAD_SHORT_D16_HI : Opcode::GLOBAL_LOAD_SHORT_D16_HI; break;
            case 0x25: inst.opcode = is_scratch ? Opcode::SCRATCH_STORE_SHORT_D16_HI : Opcode::GLOBAL_STORE_SHORT_D16_HI; is_store = true; break;
            case 0x2B: inst.opcode = Opcode::GLOBAL_INV; return inst;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }

        bool has_saddr = (saddr < 106) || (saddr >= 108 && saddr <= 123);
        if (!is_store) {
            inst.dst.kind     = Operand::Kind::VGPR;
            inst.dst.index    = vdst;
            inst.src[0].kind  = Operand::Kind::VGPR;
            inst.src[0].index = vaddr;
            if (has_saddr) {
                inst.src[1].kind  = Operand::Kind::SGPR;
                inst.src[1].index = saddr;
            } else {
                inst.src[1].kind = Operand::Kind::NONE;
            }
        } else {
            inst.src[0].kind  = Operand::Kind::VGPR;
            inst.src[0].index = vaddr;
            if (has_saddr) {
                inst.src[1].kind  = Operand::Kind::SGPR;
                inst.src[1].index = saddr;
            } else {
                inst.src[1].kind = Operand::Kind::NONE;
            }
            inst.src[2].kind  = Operand::Kind::VGPR;
            inst.src[2].index = vdata;
        }
        return inst;
    }

    // 8. 96-bit VBUFFER: top6 == 0x31 (0xC4000000..0xC7FFFFFF)
    if (top6 == 0x31) {
        inst.format = InstFormat::MUBUF;
        inst.size_bytes = 12;
        uint32_t w1 = read_u32_le(pc + 4);
        uint32_t w2 = read_u32_le(pc + 8);
        inst.encoding[1] = w1;
        inst.encoding[2] = w2;

        uint32_t soffset_enc = w0 & 0xFF;
        uint32_t op          = (w0 >> 14) & 0xFF;
        uint32_t vdata       = w1 & 0xFF;
        uint32_t srsrc       = (w1 >> 9) & 0x7C;
        inst.mubuf_offen     = (w1 >> 30) & 1;
        inst.mubuf_idxen     = (w1 >> 31) & 1;
        uint32_t vaddr       = w2 & 0xFF;
        inst.mubuf_offset    = (w2 >> 8) & 0xFFFFFF;
        inst.mubuf_soffset   = decode_src(soffset_enc, nullptr, true);

        bool is_store = false;
        switch (op) {
            case 0x10: inst.opcode = Opcode::BUFFER_LOAD_UBYTE; break;
            case 0x11: inst.opcode = Opcode::BUFFER_LOAD_SBYTE; break;
            case 0x12: inst.opcode = Opcode::BUFFER_LOAD_USHORT; break;
            case 0x13: inst.opcode = Opcode::BUFFER_LOAD_SSHORT; break;
            case 0x14: inst.opcode = Opcode::BUFFER_LOAD_DWORD; break;
            case 0x15: inst.opcode = Opcode::BUFFER_LOAD_DWORDX2; break;
            case 0x16: inst.opcode = Opcode::BUFFER_LOAD_DWORDX3; break;
            case 0x17: inst.opcode = Opcode::BUFFER_LOAD_DWORDX4; break;
            case 0x18: inst.opcode = Opcode::BUFFER_STORE_BYTE; is_store = true; break;
            case 0x19: inst.opcode = Opcode::BUFFER_STORE_SHORT; is_store = true; break;
            case 0x1A: inst.opcode = Opcode::BUFFER_STORE_DWORD; is_store = true; break;
            case 0x1B: inst.opcode = Opcode::BUFFER_STORE_DWORDX2; is_store = true; break;
            case 0x1C: inst.opcode = Opcode::BUFFER_STORE_DWORDX3; is_store = true; break;
            case 0x1D: inst.opcode = Opcode::BUFFER_STORE_DWORDX4; is_store = true; break;
            case 0x20: inst.opcode = Opcode::BUFFER_LOAD_SHORT_D16; break;
            case 0x23: inst.opcode = Opcode::BUFFER_LOAD_SHORT_D16_HI; break;
            case 0x25: inst.opcode = Opcode::BUFFER_STORE_SHORT_D16_HI; is_store = true; break;
            default:   inst.opcode = Opcode::UNKNOWN; break;
        }

        if (!is_store) {
            inst.dst.kind     = Operand::Kind::VGPR;
            inst.dst.index    = vdata;
            inst.src[0].kind  = Operand::Kind::VGPR;
            inst.src[0].index = vaddr;
            inst.src[1].kind  = Operand::Kind::SGPR;
            inst.src[1].index = srsrc;
        } else {
            inst.src[0].kind  = Operand::Kind::VGPR;
            inst.src[0].index = vaddr;
            inst.src[1].kind  = Operand::Kind::SGPR;
            inst.src[1].index = srsrc;
            inst.src[2].kind  = Operand::Kind::VGPR;
            inst.src[2].index = vdata;
        }
        return inst;
    }

    // 9. VOPD (Dual-Issue): top6 == 0x32 (0xC8000000..0xCBFFFFFF)
    if (top6 == 0x32) {
        inst.format = InstFormat::VOPD;
        uint32_t w1 = read_u32_le(pc + 4);
        inst.encoding[1] = w1;
        uint32_t opx = (w0 >> 22) & 0xF;
        uint32_t opy = (w0 >> 17) & 0x1F;
        uint32_t srcx0 = w0 & 0x1FF;
        uint32_t vsrcx1 = (w0 >> 9) & 0xFF;
        uint32_t vdstx = (w1 >> 24) & 0xFF;
        uint32_t srcy0 = w1 & 0x1FF;
        uint32_t vsrcy1 = (w1 >> 9) & 0xFF;
        uint32_t vdsty_enc = (w1 >> 17) & 0x7F;
        uint32_t vdsty = (vdsty_enc << 1) | ((vdstx & 1u) ^ 1u);

        bool has_lit = (srcx0 == 255) || (srcy0 == 255) || (opx == 1) || (opx == 2) || (opy == 1) || (opy == 2);
        const uint8_t* lit_ptr = has_lit ? (pc + 8) : nullptr;
        inst.size_bytes = has_lit ? 12 : 8;
        if (has_lit) inst.encoding[2] = read_u32_le(pc + 8);

        inst.opcode     = decode_gfx12_vopd_op(opx);
        inst.dst        = decode_vdst(vdstx);
        inst.src[0]     = decode_src(srcx0, lit_ptr, true);
        inst.src[1]     = decode_vdst(vsrcx1);
        if (opx == 1 || opx == 2) {
            inst.src[2].kind = Operand::Kind::LITERAL;
            inst.src[2].imm  = inst.encoding[2];
        } else if (opx == 9) {
            inst.src[2].kind = Operand::Kind::VCC_LO;
        }

        inst.vopd_opy     = decode_gfx12_vopd_op(opy);
        inst.vopd_dsty    = decode_vdst(vdsty);
        inst.vopd_srcy[0] = decode_src(srcy0, lit_ptr, true);
        inst.vopd_srcy[1] = decode_vdst(vsrcy1);
        if (opy == 1 || opy == 2) {
            inst.vopd_srcy[2].kind = Operand::Kind::LITERAL;
            inst.vopd_srcy[2].imm  = inst.encoding[2];
        } else if (opy == 9) {
            inst.vopd_srcy[2].kind = Operand::Kind::VCC_LO;
        }
        return inst;
    }

    // 10. VOP3P / WMMA: top8 == 0xCC
    if (top8 == 0xCC) {
        uint32_t w1 = read_u32_le(pc + 4);
        inst.encoding[1] = w1;
        uint32_t op   = (w0 >> 16) & 0x7F;
        uint32_t vdst = w0 & 0xFF;
        inst.neg      = (w0 >> 8) & 0x7;
        inst.op_sel   = (w0 >> 11) & 0x7;
        inst.clamp    = (w0 >> 15) & 0x1;
        inst.neg_hi   = (w1 >> 29) & 0x7;
        uint32_t op_sel_hi_01 = (w1 >> 27) & 0x3;
        uint32_t op_sel_hi_2  = (w0 >> 14) & 0x1;
        inst.op_sel_hi = (uint8_t)(op_sel_hi_01 | (op_sel_hi_2 << 2));

        uint32_t s0_enc = w1 & 0x1FF;
        uint32_t s1_enc = (w1 >> 9) & 0x1FF;
        uint32_t s2_enc = (w1 >> 18) & 0x1FF;
        bool has_lit = (s0_enc == 255) || (s1_enc == 255) || (s2_enc == 255);
        const uint8_t* lit_ptr = has_lit ? (pc + 8) : nullptr;
        inst.size_bytes = has_lit ? 12 : 8;
        if (has_lit) inst.encoding[2] = read_u32_le(pc + 8);

        inst.dst    = decode_vdst(vdst);
        inst.src[0] = decode_src(s0_enc, lit_ptr, true);
        inst.src[1] = decode_src(s1_enc, lit_ptr, true);
        inst.src[2] = decode_src(s2_enc, lit_ptr, true);

        if (op >= 0x40 && op <= 0x49) {
            inst.format = InstFormat::MFMA; // RDNA4 WMMA
            switch (op) {
                case 0x40: inst.opcode = Opcode::V_WMMA_F32_16X16X16_F16; break;
                case 0x41: inst.opcode = Opcode::V_WMMA_F32_16X16X16_BF16; break;
                case 0x42: inst.opcode = Opcode::V_WMMA_F16_16X16X16_F16; break;
                case 0x43: inst.opcode = Opcode::V_WMMA_BF16_16X16X16_BF16; break;
                case 0x44: inst.opcode = Opcode::V_WMMA_I32_16X16X16_IU8; break;
                case 0x45: inst.opcode = Opcode::V_WMMA_I32_16X16X16_IU4; break;
                case 0x46: inst.opcode = Opcode::V_WMMA_F32_16X16X16_FP8_FP8; break;
                case 0x47: inst.opcode = Opcode::V_WMMA_F32_16X16X16_FP8_BF8; break;
                case 0x48: inst.opcode = Opcode::V_WMMA_F32_16X16X16_BF8_FP8; break;
                case 0x49: inst.opcode = Opcode::V_WMMA_F32_16X16X16_BF8_BF8; break;
                default:   inst.opcode = Opcode::UNKNOWN; break;
            }
        } else {
            inst.format = InstFormat::VOP3P;
            switch (op) {
                case 0x00: inst.opcode = Opcode::V_PK_FMA_F16; break;
                case 0x01: inst.opcode = Opcode::V_PK_MUL_F16; break;
                case 0x02: inst.opcode = Opcode::V_PK_ADD_F16; break;
                case 0x03: inst.opcode = Opcode::V_PK_SUB_F16; break;
                case 0x04: inst.opcode = Opcode::V_PK_MIN_F16; break;
                case 0x05: inst.opcode = Opcode::V_PK_MAX_F16; break;
                case 0x09: inst.opcode = Opcode::V_PK_ADD_U16; break;
                case 0x0A: inst.opcode = Opcode::V_PK_SUB_U16; break;
                case 0x12: inst.opcode = Opcode::V_DOT2_F32_F16; break;
                case 0x13: inst.opcode = Opcode::V_DOT2_F32_BF16; break;
                case 0x16: inst.opcode = Opcode::V_DOT4_I32_I8; break;
                case 0x17: inst.opcode = Opcode::V_DOT4_U32_U8; break;
                case 0x20: inst.opcode = Opcode::V_FMA_MIX_F32; break;
                case 0x21: inst.opcode = Opcode::V_FMA_MIXLO_F16; break;
                case 0x22: inst.opcode = Opcode::V_FMA_MIXHI_F16; break;
                default:   inst.opcode = Opcode::UNKNOWN; break;
            }
        }
        return inst;
    }

    // 11. VOP3: top6 == 0x35 (0xD4000000..0xD7FFFFFF)
    if (top6 == 0x35) {
        uint32_t w1 = read_u32_le(pc + 4);
        inst.encoding[1] = w1;
        uint32_t op   = (w0 >> 16) & 0x3FF;
        uint32_t vdst = w0 & 0xFF;

        uint32_t s0_enc = w1 & 0x1FF;
        uint32_t s1_enc = (w1 >> 9) & 0x1FF;
        uint32_t s2_enc = (w1 >> 18) & 0x1FF;
        bool has_lit = (s0_enc == 255) || (s1_enc == 255) || (s2_enc == 255);
        const uint8_t* lit_ptr = has_lit ? (pc + 8) : nullptr;
        inst.size_bytes = has_lit ? 12 : 8;
        if (has_lit) inst.encoding[2] = read_u32_le(pc + 8);

        inst.src[0] = decode_src(s0_enc, lit_ptr, true);
        inst.src[1] = decode_src(s1_enc, lit_ptr, true);
        inst.src[2] = decode_src(s2_enc, lit_ptr, true);

        // VOP3B opcodes (carry-out in sdst [14:8] of w0)
        bool is_vop3b = (op == 0x120 || op == 0x121 || op == 0x122 ||
                         op == 0x2FC || op == 0x2FD || op == 0x2FE || op == 0x2FF ||
                         op == 0x300 || op == 0x301 || op == 0x302);
        if (is_vop3b) {
            inst.format = InstFormat::VOP3B;
            inst.dst    = decode_vdst(vdst);
            inst.dst2   = decode_sdst((w0 >> 8) & 0x7F, true);
            inst.clamp  = (w0 >> 15) & 0x1;
            inst.omod   = (w1 >> 27) & 0x3;
            inst.neg    = (w1 >> 29) & 0x7;
            switch (op) {
                case 0x120: inst.opcode = Opcode::V_ADDC_CO_U32; break;
                case 0x121: inst.opcode = Opcode::V_SUBB_CO_U32; break;
                case 0x122: inst.opcode = Opcode::V_SUBBREV_CO_U32; break;
                case 0x2FC: inst.opcode = Opcode::V_DIV_SCALE_F32; break;
                case 0x2FD: inst.opcode = Opcode::V_DIV_SCALE_F64; break;
                case 0x2FE: inst.opcode = Opcode::V_MAD_U64_U32; break;
                case 0x2FF: inst.opcode = Opcode::V_MAD_I64_I32; break;
                case 0x300: inst.opcode = Opcode::V_ADD_CO_U32; break;
                case 0x301: inst.opcode = Opcode::V_SUB_CO_U32; break;
                case 0x302: inst.opcode = Opcode::V_SUBREV_CO_U32; break;
                default:    inst.opcode = Opcode::UNKNOWN; break;
            }
            return inst;
        }

        inst.format = InstFormat::VOP3A;
        inst.abs_   = (w0 >> 8) & 0x7;
        inst.clamp  = (w0 >> 15) & 0x1;
        inst.omod   = (w1 >> 27) & 0x3;
        inst.neg    = (w1 >> 29) & 0x7;
        // GFX12 VOP3 OPSEL is in w0[14:11]
        inst.op_sel = (w0 >> 11) & 0xF;

        if (op < 0x100) {
            // VOPC e64
            bool is_cmpx = (op & 0x80) != 0;
            inst.opcode = decode_gfx12_vopc_op(op & 0x7F, is_cmpx);
            inst.dst    = is_cmpx ? decode_sdst(126, true) : decode_sdst(vdst, true);
            return inst;
        }
        if (op >= 0x100 && op < 0x180) {
            inst.opcode = decode_gfx12_vop2_op(op & 0x3F);
            inst.dst    = decode_vdst(vdst);
            return inst;
        }
        if (op >= 0x180 && op < 0x200) {
            inst.opcode = decode_gfx12_vop1_op(op & 0x7F);
            if (inst.opcode == Opcode::V_READFIRSTLANE_B32) {
                inst.dst = decode_sdst(vdst, true);
            } else {
                inst.dst = decode_vdst(vdst);
            }
            return inst;
        }

        inst.dst = decode_vdst(vdst);
        switch (op) {
            case 0x210: inst.opcode = Opcode::V_BFE_U32; break;
            case 0x211: inst.opcode = Opcode::V_BFE_I32; break;
            case 0x212: inst.opcode = Opcode::V_BFI_B32; break;
            case 0x213: inst.opcode = Opcode::V_FMA_F32; break;
            case 0x214: inst.opcode = Opcode::V_FMA_F64; break;
            case 0x216: inst.opcode = Opcode::V_ALIGNBIT_B32; break;
            case 0x217: inst.opcode = Opcode::V_ALIGNBYTE_B32; break;
            case 0x21A: inst.opcode = Opcode::V_MIN3_I32; break;
            case 0x21B: inst.opcode = Opcode::V_MIN3_U32; break;
            case 0x21D: inst.opcode = Opcode::V_MAX3_I32; break;
            case 0x21E: inst.opcode = Opcode::V_MAX3_U32; break;
            case 0x220: inst.opcode = Opcode::V_MED3_I32; break;
            case 0x221: inst.opcode = Opcode::V_MED3_U32; break;
            case 0x225: inst.opcode = Opcode::V_SAD_U32; break;
            case 0x226: inst.opcode = Opcode::V_CVT_PK_U8_F32; break;
            case 0x227: inst.opcode = Opcode::V_DIV_FIXUP_F32; break;
            case 0x228: inst.opcode = Opcode::V_DIV_FIXUP_F64; break;
            case 0x229: inst.opcode = Opcode::V_MIN3_F32; break;
            case 0x22A: inst.opcode = Opcode::V_MAX3_F32; break;
            case 0x231: inst.opcode = Opcode::V_MED3_F32; break;
            case 0x237: inst.opcode = Opcode::V_DIV_FMAS_F32; break;
            case 0x238: inst.opcode = Opcode::V_DIV_FMAS_F64; break;
            case 0x244: inst.opcode = Opcode::V_PERM_B32; break;
            case 0x245: inst.opcode = Opcode::V_XAD_U32; break;
            case 0x246: inst.opcode = Opcode::V_LSHL_ADD_U32; break;
            case 0x247: inst.opcode = Opcode::V_ADD_LSHL_U32; break;
            case 0x255: inst.opcode = Opcode::V_ADD3_U32; break;
            case 0x256: inst.opcode = Opcode::V_LSHL_OR_B32; break;
            case 0x257: inst.opcode = Opcode::V_AND_OR_B32; break;
            case 0x258: inst.opcode = Opcode::V_OR3_B32; break;
            case 0x264: inst.opcode = Opcode::V_MAXMIN_I32; break;
            case 0x265: inst.opcode = Opcode::V_MINMAX_I32; break;
            case 0x266: inst.opcode = Opcode::V_MAXMIN_U32; break;
            case 0x267: inst.opcode = Opcode::V_MINMAX_U32; break;
            case 0x284:
                inst.opcode = Opcode::V_S_RCP_F32;
                inst.dst    = decode_sdst(vdst, true);
                break;
            case 0x311: inst.opcode = Opcode::V_PACK_B32_F16; break;
            case 0x31C: inst.opcode = Opcode::V_LDEXP_F32; break;
            case 0x31E: inst.opcode = Opcode::V_BCNT_U32_B32; break;
            case 0x31F: inst.opcode = Opcode::V_MBCNT_LO_U32_B32; break;
            case 0x320: inst.opcode = Opcode::V_MBCNT_HI_U32_B32; break;
            case 0x326: inst.opcode = Opcode::V_ADD_I32; break; // v_add_nc_i32
            case 0x327: inst.opcode = Opcode::V_SUB_I32; break; // v_sub_nc_i32
            case 0x32B: inst.opcode = Opcode::V_LDEXP_F64; break;
            case 0x32C: inst.opcode = Opcode::V_MUL_LO_U32; break;
            case 0x32D: inst.opcode = Opcode::V_MUL_HI_U32; break;
            case 0x32E: inst.opcode = Opcode::V_MUL_HI_I32; break;
            case 0x338: inst.opcode = Opcode::V_LSHLREV_B16; break;
            case 0x339: inst.opcode = Opcode::V_LSHRREV_B16; break;
            case 0x33A: inst.opcode = Opcode::V_ASHRREV_I16; break;
            case 0x33C: inst.opcode = Opcode::V_LSHLREV_B64; break;
            case 0x33D: inst.opcode = Opcode::V_LSHRREV_B64; break;
            case 0x33E: inst.opcode = Opcode::V_ASHRREV_I64; break;
            case 0x360:
                inst.opcode = Opcode::V_READLANE_B32;
                inst.dst    = decode_sdst(vdst, true);
                break;
            case 0x361: inst.opcode = Opcode::V_WRITELANE_B32; break;
            case 0x369: inst.opcode = Opcode::V_CVT_PK_FP8_F32; break;
            case 0x36A: inst.opcode = Opcode::V_CVT_PK_BF8_F32; break;
            default:    inst.opcode = Opcode::UNKNOWN; break;
        }
        return inst;
    }

    // 12. DS: top6 == 0x36 (0xD8000000..0xDBFFFFFF)
    if (top6 == 0x36) {
        inst.format = InstFormat::DS;
        inst.size_bytes = 8;
        uint32_t w1 = read_u32_le(pc + 4);
        inst.encoding[1] = w1;
        uint32_t op = (w0 >> 18) & 0xFF;
        inst.ds_gds = (w0 >> 17) & 0x1;
        inst.opcode = ds_opcode(op, true);
        bool is_dual = false;
        switch (inst.opcode) {
            case Opcode::DS_WRITE2_B32:
            case Opcode::DS_WRITE2ST64_B32:
            case Opcode::DS_READ2_B32:
            case Opcode::DS_READ2ST64_B32:
            case Opcode::DS_WRITE2_B64:
            case Opcode::DS_WRITE2ST64_B64:
            case Opcode::DS_READ2_B64:
            case Opcode::DS_READ2ST64_B64:
                is_dual = true;
                break;
            default: break;
        }
        if (is_dual) {
            inst.ds_offset0 = w0 & 0xFF;
            inst.ds_offset1 = (w0 >> 8) & 0xFF;
        } else {
            inst.ds_offset0 = w0 & 0xFFFF;
            inst.ds_offset1 = 0;
        }
        inst.src[0] = decode_vdst(w1 & 0xFF);
        inst.src[1] = decode_vdst((w1 >> 8) & 0xFF);
        inst.src[2] = decode_vdst((w1 >> 16) & 0xFF);
        inst.dst    = decode_vdst((w1 >> 24) & 0xFF);
        return inst;
    }

    // 13. 32-bit VOP1: [31:25] == 0x3F (0x7E000000..0x7FFFFFFF)
    if ((w0 >> 25) == 0x3F) {
        inst.format = InstFormat::VOP1;
        uint32_t op   = (w0 >> 9) & 0xFF;
        uint32_t vdst = (w0 >> 17) & 0xFF;
        uint32_t src0 = w0 & 0x1FF;
        inst.opcode = decode_gfx12_vop1_op(op);
        if (inst.opcode == Opcode::V_READFIRSTLANE_B32) {
            inst.dst = decode_sdst(vdst, true);
        } else {
            inst.dst = decode_vdst(vdst);
        }
        bool has_lit = (src0 == 255);
        const uint8_t* lit_ptr = has_lit ? (pc + 4) : nullptr;
        inst.size_bytes = has_lit ? 8 : 4;
        if (has_lit) inst.encoding[1] = read_u32_le(pc + 4);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        return inst;
    }

    // 14. 32-bit VOPC: [31:25] == 0x3E (0x7C000000..0x7DFFFFFF)
    if ((w0 >> 25) == 0x3E) {
        inst.format = InstFormat::VOPC;
        bool is_cmpx = ((w0 >> 24) & 1) != 0;
        uint32_t op   = (w0 >> 17) & 0x7F;
        uint32_t src0 = w0 & 0x1FF;
        uint32_t vsrc1 = (w0 >> 9) & 0xFF;
        inst.opcode = decode_gfx12_vopc_op(op, is_cmpx);
        inst.dst.kind = is_cmpx ? Operand::Kind::EXEC_LO : Operand::Kind::VCC_LO;
        bool has_lit = (src0 == 255);
        const uint8_t* lit_ptr = has_lit ? (pc + 4) : nullptr;
        inst.size_bytes = has_lit ? 8 : 4;
        if (has_lit) inst.encoding[1] = read_u32_le(pc + 4);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        inst.src[1] = decode_vdst(vsrc1);
        return inst;
    }

    // 15. 32-bit VOP2: [31] == 0 (0x00000000..0x7BFFFFFF)
    if ((w0 >> 31) == 0) {
        inst.format = InstFormat::VOP2;
        uint32_t op    = (w0 >> 25) & 0x3F;
        uint32_t vdst  = (w0 >> 17) & 0xFF;
        uint32_t vsrc1 = (w0 >> 9) & 0xFF;
        uint32_t src0  = w0 & 0x1FF;
        inst.opcode = decode_gfx12_vop2_op(op);
        inst.dst    = decode_vdst(vdst);
        bool is_fma_lit = (op == 0x2C || op == 0x2D); // v_fmamk_f32 / v_fmaak_f32
        bool has_lit = (src0 == 255) || is_fma_lit;
        const uint8_t* lit_ptr = has_lit ? (pc + 4) : nullptr;
        inst.size_bytes = has_lit ? 8 : 4;
        if (has_lit) inst.encoding[1] = read_u32_le(pc + 4);
        inst.src[0] = decode_src(src0, lit_ptr, true);
        inst.src[1] = decode_vdst(vsrc1);
        if (is_fma_lit) {
            inst.src[2].kind = Operand::Kind::LITERAL;
            inst.src[2].imm  = inst.encoding[1];
        } else if (inst.opcode == Opcode::V_CNDMASK_B32 ||
                   inst.opcode == Opcode::V_ADDC_CO_U32 ||
                   inst.opcode == Opcode::V_SUBB_CO_U32 ||
                   inst.opcode == Opcode::V_SUBBREV_CO_U32) {
            inst.src[2].kind = Operand::Kind::VCC_LO;
            if (inst.opcode != Opcode::V_CNDMASK_B32) {
                inst.dst2.kind = Operand::Kind::VCC_LO;
            }
        }
        return inst;
    }

    inst.format = InstFormat::UNKNOWN;
    inst.opcode = Opcode::UNKNOWN;
    inst.size_bytes = 4;
    return inst;
}

} // namespace gcnsim::decoder_detail
