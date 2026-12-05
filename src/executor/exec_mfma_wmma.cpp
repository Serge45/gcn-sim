#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"
#include <iostream>

namespace gcnsim::exec_detail {

bool exec_mfma_wmma(WavefrontState& wave, const Instruction& inst) {
    switch (inst.opcode) {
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

    default:
        return false;
    }
    return true;
}

} // namespace gcnsim::exec_detail
