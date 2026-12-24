#include "executor_helpers.h"
#include "gcnsim/isa_executor.h"
#include "gcnsim/cache_model.h"
#include "gcnsim/sim_error.h"
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace gcnsim {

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


static bool dispatch_by_format(WavefrontState& wave, const Instruction& inst) {
    using namespace exec_detail;
    switch (inst.format) {
    case InstFormat::SOP1:
    case InstFormat::SOP2:
    case InstFormat::SOPK:
    case InstFormat::SOPC:
    case InstFormat::SOPP:
        if (exec_scalar(wave, inst)) return true;
        break;
    case InstFormat::SMEM:
        if (exec_smem(wave, inst)) return true;
        break;
    case InstFormat::VOP1:
    case InstFormat::VOP2:
    case InstFormat::VOPC:
    case InstFormat::VOP3A:
    case InstFormat::VOP3B:
        if (exec_valu(wave, inst) || exec_valu_ext(wave, inst)) return true;
        break;
    case InstFormat::VOP3P:
        if (exec_valu_ext(wave, inst) || exec_valu(wave, inst)) return true;
        break;
    case InstFormat::MUBUF:
    case InstFormat::MTBUF:
    case InstFormat::FLAT_GLOBAL:
    case InstFormat::FLAT_SCRATCH:
        if (exec_vmem(wave, inst)) return true;
        break;
    case InstFormat::DS:
        if (exec_ds(wave, inst)) return true;
        break;
    case InstFormat::MFMA:
        if (exec_mfma_wmma(wave, inst)) return true;
        break;
    default:
        break;
    }
    // Fallback for synthetic tests (InstFormat::UNKNOWN) or cross-format opcodes
    return exec_scalar(wave, inst) ||
           exec_smem(wave, inst) ||
           exec_valu(wave, inst) ||
           exec_valu_ext(wave, inst) ||
           exec_vmem(wave, inst) ||
           exec_ds(wave, inst) ||
           exec_mfma_wmma(wave, inst);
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

    if (dispatch_by_format(wave, inst)) {
        return;
    }

    std::ostringstream ss;
    ss << "[UNIMPLEMENTED OPCODE] " << opcode_name(inst.opcode)
       << " (id " << (int)inst.opcode << ") enc=["
       << std::hex << std::uppercase << std::setw(8) << std::setfill('0') << inst.encoding[0]
       << " " << std::setw(8) << std::setfill('0') << inst.encoding[1]
       << "] pc=0x" << std::nouppercase << wave.last_pc
       << std::dec << " wg=(" << wave.workgroup_id[0] << ","
       << wave.workgroup_id[1] << "," << wave.workgroup_id[2]
       << ") wave=" << wave.trace_wave_id;
    if (wave.debug_fault_hook || !allow_unimplemented_opcodes()) {
        if (wave.debug_fault_hook) {
            wave.pc = wave.last_pc;
            wave.debug_fault_hook(wave, ss.str());
        }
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
}

} // namespace gcnsim
