#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"
#include <sys/mman.h>

namespace gcnsim::exec_detail {

bool exec_scalar(WavefrontState& wave, const Instruction& inst) {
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

    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
