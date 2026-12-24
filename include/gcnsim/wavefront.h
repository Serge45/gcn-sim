#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>
#include <functional>
#include <string>

namespace gcnsim { class CacheModel; }

namespace gcnsim {

static constexpr int WAVE_SIZE     = 64;
static constexpr int NUM_SGPR      = 124;   // 0..105=SGPR, 106..107=VCC, 108..123=ttmp0..15
static constexpr int NUM_VGPR      = 512;
static constexpr int NUM_AGPR      = 256;
static constexpr int VCC_LO_IDX    = 106;   // sgpr[106] = VCC_LO
static constexpr int VCC_HI_IDX    = 107;   // sgpr[107] = VCC_HI
static constexpr int TTMP_BASE_IDX = 108;   // sgpr[108..123] = ttmp0..ttmp15

enum class WaveStatus {
    ENDED,       // s_endpgm or out-of-bounds
    BARRIER_HIT, // s_barrier — wavefront paused until all waves sync
    RUNNING      // one instruction executed (used by step_wavefront for CU interleaving)
};

struct WavefrontState {
    uint32_t sgpr[NUM_SGPR];                // SGPRs; VCC at [106:107]
    uint32_t vgpr[NUM_VGPR][WAVE_SIZE];     // [reg_index][lane]
    uint32_t agpr[NUM_AGPR][WAVE_SIZE];     // Accumulator VGPRs (gfx90a MFMA)

    uint64_t exec;                          // active lane mask
    uint64_t vcc;                           // vector condition code
    uint32_t scc;                           // scalar condition code
    uint32_t m0;

    uint64_t pc;                            // byte offset into kernel_code_ptr
    uint64_t last_pc = 0;                   // PC of the currently executing instruction
    const uint8_t* kernarg_ptr;
    const uint8_t* kernel_code_ptr;
    size_t   kernel_code_size;

    uint32_t workgroup_id[3];
    uint32_t workitem_id[WAVE_SIZE][3];     // [lane][dim]

    // LDS pointer — shared across waves in a workgroup
    // Set by execution engine; nullptr if no LDS allocated
    uint8_t* lds_ptr;
    uint32_t lds_size;                      // bytes, from group_segment_fixed_size

    // Scratch (private) memory — per-wavefront, one segment per lane
    // Set by execution engine; nullptr if no scratch allocated
    uint8_t* scratch_ptr;
    uint32_t scratch_size;                  // total bytes (private_segment_fixed_size * 64)
    uint32_t scratch_per_lane;              // bytes per lane (private_segment_fixed_size)

    // Cycle counting — optional, enabled per LaunchConfig::enable_cycle_counting
    bool     count_cycles = false;
    uint64_t cycle_count  = 0;
    uint32_t global_mem_latency = 300;   // configurable VMEM/FLAT/GLOBAL latency
    uint32_t smem_latency = 20;          // configurable SMEM latency
    // MFMA co-execution: miSIMD pipeline state
    uint64_t mfma_shadow_remaining = 0;  // shadow cycles left from in-flight MFMA
    uint64_t mfma_busy_until = 0;        // cycle when miSIMD becomes free
    // Multi-pipe issue: per-pipe ready timestamps (instruction starts at max(cycle, pipe_ready))
    uint64_t pipe_salu_ready = 0;
    uint64_t pipe_valu_ready = 0;
    uint64_t pipe_vmem_ready = 0;
    uint64_t pipe_lds_ready  = 0;
    uint64_t pipe_smem_ready = 0;
    // Per-register RAW scoreboard timestamps (used when is_gfx942 && count_cycles)
    uint64_t vgpr_ready[NUM_VGPR] = {0};
    uint64_t agpr_ready[NUM_AGPR] = {0};
    uint64_t mfma_total_exec_cycles = 0; // accumulated MFMA execution cycles (for utilization)
    uint64_t valu_total_issue_cycles = 0; // accumulated VALU+MFMA issue cycles (for utilization)
    // Cache model (per-CU L1, shared L2/L3); nullptr = no cache sim
    CacheModel* cache = nullptr;
    uint32_t cu_id = 0;                  // CU index this wavefront is scheduled on
    uint32_t waves_per_wg = 1;           // total waves per workgroup
    // Trace output (Chrome Trace Event Format); nullptr = no tracing
    FILE*    trace_file = nullptr;
    uint32_t trace_wave_id = 0;          // wave index within workgroup
    uint32_t trace_wg_flat_id = 0;       // flat workgroup index
    // Step-mode instruction counter (safety limit for CU interleaving)
    uint64_t insn_count = 0;
    uint32_t accum_offset = 0;              // GFX942: dynamic AGPR base in VGPR pool
    uint32_t wave_size    = 64;             // 64 for CDNA/Wave64, 32 for RDNA4/Wave32
    bool     is_gfx908 = false;             // true if target is CDNA1 / gfx908
    bool     is_gfx942 = false;             // true if target is CDNA3 / gfx942
    bool     is_gfx950 = false;             // true if target is CDNA4 / gfx950
    bool     is_gfx1201 = false;            // true if target is RDNA4 / gfx1201
    uint32_t mfma_scale_a[WAVE_SIZE] = {0}; // CDNA4: scale A factors from v_mfma_ld_scale_b32
    uint32_t mfma_scale_b[WAVE_SIZE] = {0}; // CDNA4: scale B factors from v_mfma_ld_scale_b32
    uint8_t  dispatch_packet[64] = {0};     // Synthetic HSA AQL dispatch packet for DISPATCH_PTR
    // In-flight memory op queues (completion timestamps, drained by s_waitcnt / s_wait_*)
    std::vector<uint64_t> lgkm_pending;   // DS reads/writes and SMEM loads (GFX9)
    std::vector<uint64_t> vm_pending;     // MUBUF/MTBUF/FLAT/GLOBAL loads/stores (GFX9) & loadcnt (GFX12)
    std::vector<uint64_t> store_pending;  // VMEM/FLAT/GLOBAL stores (GFX12 s_wait_storecnt)
    std::vector<uint64_t> ds_pending;     // DS loads/stores (GFX12 s_wait_dscnt)
    std::vector<uint64_t> km_pending;     // SMEM loads (GFX12 s_wait_kmcnt)

    // Debug hook — if non-null, called at the start of every instruction execution (before decode/execution)
    std::function<void(WavefrontState& wave)> debug_hook = nullptr;
    std::function<void(WavefrontState&, const std::string&)> debug_fault_hook;

    void reset_zero() {
        std::memset(sgpr, 0, sizeof(sgpr));
        std::memset(vgpr, 0, sizeof(vgpr));
        std::memset(agpr, 0, sizeof(agpr));
        exec = 0; vcc = 0; scc = 0; m0 = 0;
        pc = 0; last_pc = 0; kernarg_ptr = nullptr; kernel_code_ptr = nullptr; kernel_code_size = 0;
        std::memset(workgroup_id, 0, sizeof(workgroup_id));
        std::memset(workitem_id, 0, sizeof(workitem_id));
        lds_ptr = nullptr; lds_size = 0;
        scratch_ptr = nullptr; scratch_size = 0; scratch_per_lane = 0;
        count_cycles = false; cycle_count = 0; global_mem_latency = 0; smem_latency = 0;
        mfma_shadow_remaining = 0; mfma_busy_until = 0;
        pipe_salu_ready = 0; pipe_valu_ready = 0; pipe_vmem_ready = 0;
        pipe_lds_ready = 0; pipe_smem_ready = 0;
        std::memset(vgpr_ready, 0, sizeof(vgpr_ready));
        std::memset(agpr_ready, 0, sizeof(agpr_ready));
        mfma_total_exec_cycles = 0; valu_total_issue_cycles = 0;
        cache = nullptr; cu_id = 0; waves_per_wg = 0;
        trace_file = nullptr; trace_wave_id = 0; trace_wg_flat_id = 0;
        insn_count = 0; accum_offset = 0; wave_size = 0;
        is_gfx908 = false; is_gfx942 = false; is_gfx950 = false; is_gfx1201 = false;
        std::memset(mfma_scale_a, 0, sizeof(mfma_scale_a));
        std::memset(mfma_scale_b, 0, sizeof(mfma_scale_b));
        std::memset(dispatch_packet, 0, sizeof(dispatch_packet));
        lgkm_pending.clear();
        vm_pending.clear();
        store_pending.clear();
        ds_pending.clear();
        km_pending.clear();
    }
};

} // namespace gcnsim

