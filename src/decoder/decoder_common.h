#pragma once
#include "gcnsim/isa_decoder.h"
#include <cstring>

namespace gcnsim::decoder_detail {

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

// GCN operand encoding: 0-105=SGPR, 106=VCC_LO, 107=VCC_HI,
// 124=M0, 126=EXEC_LO, 127=EXEC_HI, 128=inline 0, 129-192=inline consts,
// 240-247=inline floats, 251=vccz, 252=execz, 253=SCC, 255=literal,
// 256-511=VGPR0-VGPR255
inline Operand decode_src(uint32_t enc, const uint8_t* pc_next4, bool is_gfx1201 = false) {
    Operand op;
    if (enc <= 105) {
        op.kind = Operand::Kind::SGPR;
        op.index = enc;
    } else if (enc == 106) {
        op.kind = Operand::Kind::VCC_LO;
    } else if (enc == 107) {
        op.kind = Operand::Kind::VCC_HI;
    } else if (enc >= 108 && enc <= 123) {
        // ttmp0..ttmp15
        op.kind = Operand::Kind::SGPR;
        op.index = enc;
    } else if (enc == 124) {
        if (is_gfx1201) {
            // GFX12: 124 (0x7C) is 'null' (reads as 0)
            op.kind = Operand::Kind::INLINE_CONST;
            op.imm = 0;
        } else {
            op.kind = Operand::Kind::M0;
        }
    } else if (enc == 125) {
        op.kind = Operand::Kind::M0; // GFX12: 125 (0x7D) is M0
    } else if (enc == 126) {
        op.kind = Operand::Kind::EXEC_LO;
    } else if (enc == 127) {
        op.kind = Operand::Kind::EXEC_HI;
    } else if (enc == 128) {
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0;
    } else if (enc >= 129 && enc <= 192) {
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = enc - 128; // 1..64
    } else if (enc >= 193 && enc <= 208) {
        // negative inline consts: -1..-16
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = (uint64_t)(int64_t)(-(int32_t)(enc - 192));
    } else if (enc == 235) {
        op.kind = Operand::Kind::SRC_SHARED_BASE;
    } else if (enc == 236) {
        op.kind = Operand::Kind::SRC_SHARED_LIMIT;
    } else if (enc == 237) {
        op.kind = Operand::Kind::SRC_PRIVATE_BASE;
    } else if (enc == 238) {
        op.kind = Operand::Kind::SRC_PRIVATE_LIMIT;
    } else if (enc == 240) { // 0.5
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0x3F000000;
    } else if (enc == 241) { // -0.5
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0xBF000000;
    } else if (enc == 242) { // 1.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0x3F800000;
    } else if (enc == 243) { // -1.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0xBF800000;
    } else if (enc == 244) { // 2.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0x40000000;
    } else if (enc == 245) { // -2.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0xC0000000;
    } else if (enc == 246) { // 4.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0x40800000;
    } else if (enc == 247) { // -4.0
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0xC0800000;
    } else if (enc == 251) {
        op.kind = Operand::Kind::VCCZ;
    } else if (enc == 252) {
        op.kind = Operand::Kind::EXECZ;
    } else if (enc == 253) {
        op.kind = Operand::Kind::SCC;
    } else if (enc == 255) {
        // literal constant — next 4 bytes (only valid if pc_next4 != nullptr)
        op.kind = Operand::Kind::LITERAL;
        if (pc_next4) {
            op.imm = read_u32_le(pc_next4);
        }
    } else if (enc >= 256 && enc <= 511) {
        op.kind = Operand::Kind::VGPR;
        op.index = enc - 256;
    } else {
        op.kind = Operand::Kind::INLINE_CONST;
        op.imm = 0;
    }
    return op;
}

// Decode SDST (scalar dest, 7-bit or 8-bit)
inline Operand decode_sdst(uint32_t enc, bool is_gfx1201 = false) {
    Operand op;
    if (enc <= 105) {
        op.kind = Operand::Kind::SGPR;
        op.index = enc;
    } else if (enc == 106) {
        op.kind = Operand::Kind::VCC_LO;
    } else if (enc == 107) {
        op.kind = Operand::Kind::VCC_HI;
    } else if (enc >= 108 && enc <= 123) {
        op.kind = Operand::Kind::SGPR;
        op.index = enc;
    } else if (enc == 124) {
        op.kind = is_gfx1201 ? Operand::Kind::NONE : Operand::Kind::M0;
    } else if (enc == 125) {
        op.kind = Operand::Kind::M0;
    } else if (enc == 126) {
        op.kind = Operand::Kind::EXEC_LO;
    } else if (enc == 127) {
        op.kind = Operand::Kind::EXEC_HI;
    } else {
        op.kind = Operand::Kind::SGPR;
        op.index = enc & 0x7F;
    }
    return op;
}

// Decode VDST (8-bit VGPR index)
inline Operand decode_vdst(uint32_t enc) {
    Operand op;
    op.kind = Operand::Kind::VGPR;
    op.index = enc & 0xFF;
    return op;
}


Opcode ds_opcode(uint32_t op, bool is_gfx1201 = false);
Instruction decode_gfx12(const uint8_t* pc);

} // namespace gcnsim::decoder_detail
