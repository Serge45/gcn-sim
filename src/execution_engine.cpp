#include "gcnsim/execution_engine.h"
#include "gcnsim/isa_executor.h"
#include "gcnsim/wavefront.h"
#include "gcnsim/kernel_descriptor.h"
#include "gcnsim/cache_model.h"
#include "gcnsim/memory_model.h"
#include "gcnsim/sim_error.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace gcnsim {

MemoryManager& MemoryManager::Get() {
    static MemoryManager instance;
    return instance;
}

void init_wavefront(WavefrontState& wave,
                    const KernelDescriptor& kd,
                    const uint8_t* kernarg_ptr,
                    const uint8_t* code_ptr,
                    size_t code_size,
                    uint32_t wg_id_x, uint32_t wg_id_y, uint32_t wg_id_z,
                    uint32_t wave_in_wg, uint32_t waves_per_wg,
                    uint32_t block_x, uint32_t block_y, uint32_t block_z);

namespace {

constexpr uint32_t NUM_SIMDS = 4;

void set_dispatch_ptr(WavefrontState& wave, const KernelDescriptor& kd, const uint8_t* dispatch_pkt) {
    if ((kd.kernel_code_properties & KCP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER) && wave.scratch_ptr != nullptr) {
        // Scratch SRD using 48-bit sentinel base 0x0000F00200000000ULL (stride=0, non-canonical gap)
        // so mubuf_addr resolves per-lane private memory cleanly even if s[0:3] is copied.
        wave.sgpr[0] = 0x00000000u;
        wave.sgpr[1] = 0x0000F002u;
        wave.sgpr[2] = wave.scratch_per_lane;
        wave.sgpr[3] = 0x00020000u;
    }
    if (!(kd.kernel_code_properties & KCP_ENABLE_SGPR_DISPATCH_PTR)) return;
    int sgpr_idx = (kd.kernel_code_properties & KCP_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER) ? 4 : 0;
    uint64_t addr = reinterpret_cast<uint64_t>(dispatch_pkt);
    wave.sgpr[sgpr_idx]     = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
    wave.sgpr[sgpr_idx + 1] = static_cast<uint32_t>(addr >> 32);
}

// Compute CDNA3 (gfx942 / MI300X) max concurrent workgroups per CU from public ISA/ABI limits:
//   - Unified VGPR+AGPR file: 512 regs/SIMD, 4 SIMDs/CU, 8-reg allocation granule in rsrc1[5:0]
//   - Max 8 waves/SIMD (32 waves/CU), max 16 WGs/CU, 64 KB LDS/CU
// Sources: AMD Instinct MI300 / CDNA 3 ISA Reference Guide & ROCm HSA Code Object ABI (public).
uint32_t compute_cdna3_max_wgs_per_cu(const KernelInfo& kernel,
                                      uint32_t waves_per_wg,
                                      uint32_t lds_bytes) {
    uint32_t rsrc1 = kernel.descriptor ? kernel.descriptor->compute_pgm_rsrc1 : 0u;
    uint32_t vgprs = (rsrc1 != 0u) ? (((rsrc1 & 0x3Fu) + 1u) * 8u) : 64u;
    uint32_t max_waves_per_simd = std::min(8u, 512u / std::max(8u, vgprs));
    uint32_t max_waves_per_cu = std::max(1u, max_waves_per_simd * NUM_SIMDS);
    uint32_t max_wgs_by_waves = std::max(1u, max_waves_per_cu / std::max(1u, waves_per_wg));
    uint32_t max_wgs_by_lds = (lds_bytes > 0u) ? std::max(1u, 65536u / lds_bytes) : 16u;
    return std::min({16u, max_wgs_by_waves, max_wgs_by_lds});
}

std::vector<uint8_t> build_kernarg_buffer(const KernelInfo& kernel,
                                          const LaunchConfig& cfg,
                                          uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                          uint16_t grid_dims, size_t& out_kernarg_size) {
    size_t kernarg_size = kernel.descriptor ? kernel.descriptor->kernarg_size : cfg.kernarg_size;
    if (kernarg_size == 0) kernarg_size = cfg.kernarg_size;
    out_kernarg_size = kernarg_size;

    // Pad by 64 bytes so wide SMEM loads (s_load_dwordx4/x8/x16) near the tail don't OOB.
    std::vector<uint8_t> kernarg_buf(kernarg_size + 64, 0);
    if (cfg.kernarg && cfg.kernarg_size > 0) {
        std::memcpy(kernarg_buf.data(), cfg.kernarg, std::min(cfg.kernarg_size, kernarg_size));
    }

    for (const auto& arg : kernel.args) {
        if (arg.offset > kernarg_size || arg.size > kernarg_size - arg.offset) continue;
        uint8_t* dst = kernarg_buf.data() + arg.offset;
        uint32_t v = 0;
        bool matched = true;
        if      (arg.value_kind == "hidden_block_count_x") v = grid_x / block_x;
        else if (arg.value_kind == "hidden_block_count_y") v = grid_y / block_y;
        else if (arg.value_kind == "hidden_block_count_z") v = grid_z / block_z;
        else if (arg.value_kind == "hidden_group_size_x")  v = block_x;
        else if (arg.value_kind == "hidden_group_size_y")  v = block_y;
        else if (arg.value_kind == "hidden_group_size_z")  v = block_z;
        else if (arg.value_kind == "hidden_remainder_x")   v = grid_x % block_x;
        else if (arg.value_kind == "hidden_remainder_y")   v = grid_y % block_y;
        else if (arg.value_kind == "hidden_remainder_z")   v = grid_z % block_z;
        else if (arg.value_kind == "hidden_grid_dims")     v = grid_dims;
        else matched = false;
        if (matched) {
            std::memcpy(dst, &v, std::min<size_t>(arg.size, sizeof(v)));
        }
    }
    return kernarg_buf;
}

void build_dispatch_packet(const KernelInfo& kernel,
                           uint32_t block_x, uint32_t block_y, uint32_t block_z,
                           uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                           const uint8_t* kernarg, uint16_t grid_dims,
                           uint8_t dispatch_pkt[64]) {
    uint16_t header = 0x0102;
    uint16_t setup = grid_dims;
    uint16_t wg_x = static_cast<uint16_t>(block_x);
    uint16_t wg_y = static_cast<uint16_t>(block_y);
    uint16_t wg_z = static_cast<uint16_t>(block_z);
    uint32_t priv_sz = kernel.descriptor->private_segment_fixed_size;
    uint32_t grp_sz = kernel.descriptor->group_segment_fixed_size;
    uint64_t ka_addr = reinterpret_cast<uint64_t>(kernarg);
    std::memcpy(dispatch_pkt + 0x00, &header, 2);
    std::memcpy(dispatch_pkt + 0x02, &setup, 2);
    std::memcpy(dispatch_pkt + 0x04, &wg_x, 2);
    std::memcpy(dispatch_pkt + 0x06, &wg_y, 2);
    std::memcpy(dispatch_pkt + 0x08, &wg_z, 2);
    std::memcpy(dispatch_pkt + 0x0C, &grid_x, 4);
    std::memcpy(dispatch_pkt + 0x10, &grid_y, 4);
    std::memcpy(dispatch_pkt + 0x14, &grid_z, 4);
    std::memcpy(dispatch_pkt + 0x18, &priv_sz, 4);
    std::memcpy(dispatch_pkt + 0x1C, &grp_sz, 4);
    std::memcpy(dispatch_pkt + 0x28, &ka_addr, 8);
}

CacheConfig build_cache_config(const KernelInfo& kernel, const LaunchConfig& cfg) {
    CacheConfig ccfg;
    if (kernel.is_gfx942) {
        // CDNA3 (MI300X) public cache & memory hierarchy:
        //   - Official AMD CDNA 3 Whitepaper / MI300X Datasheet:
        //     304 CUs (8 XCDs x 38 CUs), 32 KB vL1D/CU, 4 MB L2/XCD (32 MB total),
        //     256 MB shared Infinity Cache (MALL), 5.3 TB/s HBM3 @ 2.1 GHz.
        //   - Unloaded latencies (L1=36, L2=160, L3=270, HBM=440 cyc) are approximate
        //     defaults from public MI300X microbenchmark reports (override HBM via
        //     GCN_SIM_HBM_LATENCY).
        ccfg.l1_size_bytes = 32768;
        ccfg.l1_ways = 4;
        ccfg.l1_line_bytes = 128;
        ccfg.l1_hit_cycles = 36;
        ccfg.num_xcds = 8;
        ccfg.l2_size_bytes = 4 * 1024 * 1024;
        ccfg.l2_ways = 16;
        ccfg.l2_line_bytes = 128;
        ccfg.l2_hit_cycles = 160;
        ccfg.enable_l3 = true;
        ccfg.l3_size_bytes = 256 * 1024 * 1024;
        ccfg.l3_ways = 16;
        ccfg.l3_line_bytes = 128;
        ccfg.l3_hit_cycles = 270;
        ccfg.enable_bw_model = true;
        uint32_t hbm_lat = (cfg.global_mem_latency == 300) ? 440 : cfg.global_mem_latency;
        if (const char* env_hbm = std::getenv("GCN_SIM_HBM_LATENCY")) {
            int v = std::atoi(env_hbm);
            if (v > 0) hbm_lat = static_cast<uint32_t>(v);
        }
        ccfg.hbm_base_cycles = hbm_lat;
    } else if (kernel.is_gfx950) {
        ccfg.l1_size_bytes = 32768;
        ccfg.l2_size_bytes = 32 * 1024 * 1024;
        ccfg.enable_l3 = true;
        ccfg.l3_size_bytes = 256 * 1024 * 1024;
        ccfg.l3_hit_cycles = 180;
    } else if (kernel.is_gfx1201) {
        ccfg.l1_size_bytes = 32768;
        ccfg.l2_size_bytes = 8 * 1024 * 1024;
        ccfg.enable_l3 = true;
        ccfg.l3_size_bytes = 64 * 1024 * 1024;
        ccfg.l3_hit_cycles = 160;
    } else if (kernel.is_gfx908) {
        ccfg.l1_size_bytes = 16384;
        ccfg.l2_size_bytes = 8 * 1024 * 1024;
        ccfg.enable_l3 = false;
    }
    return ccfg;
}

struct ExecutionContext {
    const KernelInfo&  kernel;
    const LaunchConfig& cfg;
    const uint8_t*     kernarg;
    const uint8_t*     dispatch_pkt;
    CacheModel*        cache;
    FILE*              trace_file;
    uint32_t           block_x, block_y, block_z;
    uint32_t           grid_x, grid_y, grid_z;
    uint32_t           wg_count_x, wg_count_y;
    uint32_t           wave_sz;
    uint32_t           nominal_waves_per_wg;
    uint32_t           lds_bytes;
    uint32_t           scratch_per_lane;
    uint32_t           scratch_per_wave;
    uint32_t           num_cus;
    std::vector<uint64_t> cu_wall_cycles;
    uint64_t           accum_mfma_cycles = 0;
    uint64_t           accum_valu_cycles = 0;
    uint64_t           accum_wave_cycles = 0;
};

struct WorkgroupState {
    uint32_t wg_flat = 0;
    uint32_t wg_x = 0, wg_y = 0, wg_z = 0;
    uint32_t cu_id = 0;
    uint64_t start_cycle = 0;
    std::vector<uint8_t> lds_buf;
    std::vector<std::unique_ptr<WavefrontState>> waves;
    std::vector<std::vector<uint8_t>> scratch_bufs;
    std::vector<bool> ended;
    std::vector<bool> at_barrier;
    bool active = false;
};

void init_workgroup_waves(WorkgroupState& wg, const ExecutionContext& ctx,
                          uint32_t flat_idx, uint32_t cu_id, uint64_t start_cycle) {
    wg.wg_flat = flat_idx;
    wg.wg_x = flat_idx % ctx.wg_count_x;
    wg.wg_y = (flat_idx / ctx.wg_count_x) % ctx.wg_count_y;
    wg.wg_z = flat_idx / (ctx.wg_count_x * ctx.wg_count_y);
    wg.cu_id = cu_id;
    wg.start_cycle = start_cycle;
    wg.lds_buf.assign(ctx.lds_bytes, 0);
    uint8_t* lds_ptr = ctx.lds_bytes > 0 ? wg.lds_buf.data() : nullptr;

    const uint32_t local_x = std::min(ctx.block_x, ctx.grid_x - wg.wg_x * ctx.block_x);
    const uint32_t local_y = std::min(ctx.block_y, ctx.grid_y - wg.wg_y * ctx.block_y);
    const uint32_t local_z = std::min(ctx.block_z, ctx.grid_z - wg.wg_z * ctx.block_z);
    const uint32_t threads = local_x * local_y * local_z;
    const uint32_t wave_count = 1 + (threads - 1) / ctx.wave_sz;
    wg.waves.resize(wave_count);
    wg.scratch_bufs.resize(wave_count);
    wg.ended.assign(wave_count, false);
    wg.at_barrier.assign(wave_count, false);

    KernelDescriptor wave_descriptor = *ctx.kernel.descriptor;
    if (ctx.wave_sz == 32) {
        wave_descriptor.kernel_code_properties |= KCP_ENABLE_WAVEFRONT_SIZE32;
    }

    for (uint32_t w = 0; w < wave_count; w++) {
        wg.waves[w] = std::make_unique<WavefrontState>();
        auto& ws = *wg.waves[w];
        init_wavefront(ws, wave_descriptor,
                       ctx.kernarg,
                       ctx.kernel.code_ptr,
                       ctx.kernel.code_size,
                       wg.wg_x, wg.wg_y, wg.wg_z,
                       w, wave_count, local_x, local_y, local_z);
        ws.lds_ptr = lds_ptr;
        ws.lds_size = ctx.lds_bytes;
        ws.is_gfx908 = ctx.kernel.is_gfx908;
        ws.is_gfx942 = ctx.kernel.is_gfx942;
        ws.is_gfx950 = ctx.kernel.is_gfx950;
        ws.is_gfx1201 = ctx.kernel.is_gfx1201;
        ws.accum_offset = ctx.kernel.accum_offset;

        wg.scratch_bufs[w].resize(ctx.scratch_per_wave, 0);
        ws.scratch_ptr = ctx.scratch_per_wave > 0 ? wg.scratch_bufs[w].data() : nullptr;
        ws.scratch_size = ctx.scratch_per_wave;
        ws.scratch_per_lane = ctx.scratch_per_lane;
        // Set scratch_ptr before calling set_dispatch_ptr once so both SRD and DISPATCH_PTR populate cleanly
        set_dispatch_ptr(ws, *ctx.kernel.descriptor, ctx.dispatch_pkt);

        ws.count_cycles = ctx.cfg.enable_cycle_counting;
        ws.cycle_count = start_cycle;
        ws.global_mem_latency = ctx.cfg.global_mem_latency;
        ws.smem_latency = ctx.cfg.smem_latency;
        ws.cache = ctx.cache;
        ws.cu_id = cu_id;
        ws.waves_per_wg = wave_count;
        ws.trace_file = ctx.trace_file;
        ws.trace_wave_id = w;
        ws.trace_wg_flat_id = flat_idx;
        ws.debug_hook = ctx.cfg.debug_hook;
        ws.debug_fault_hook = ctx.cfg.debug_fault_hook;
    }
    wg.active = true;
}

uint64_t sync_barrier_cycles(WorkgroupState& wg, const ExecutionContext& ctx) {
    uint64_t max_barrier_cc = 0;
    for (uint32_t w = 0; w < wg.waves.size(); w++) {
        if (!wg.ended[w]) {
            max_barrier_cc = std::max(max_barrier_cc, wg.waves[w]->cycle_count);
        }
    }
    if (ctx.cfg.enable_cycle_counting) {
        for (uint32_t w = 0; w < wg.waves.size(); w++) {
            if (wg.ended[w]) continue;
            if (max_barrier_cc > wg.waves[w]->cycle_count) {
                uint64_t stall_dur = max_barrier_cc - wg.waves[w]->cycle_count;
                if (ctx.trace_file) {
                    fprintf(ctx.trace_file,
                        ",\n{\"ph\":\"X\",\"pid\":%u,\"tid\":%u,"
                        "\"cat\":\"STALL\",\"name\":\"stall:barrier\","
                        "\"ts\":%llu,\"dur\":%llu,"
                        "\"args\":{\"pc\":\"0x%llx\"}}",
                        wg.waves[w]->trace_wg_flat_id, wg.waves[w]->trace_wave_id,
                        (unsigned long long)wg.waves[w]->cycle_count,
                        (unsigned long long)stall_dur,
                        (unsigned long long)wg.waves[w]->pc);
                }
                wg.waves[w]->cycle_count = max_barrier_cc;
            }
        }
    }
    return max_barrier_cc;
}

void emit_wave_trace_meta(FILE* trace_file, uint32_t wg_flat, uint32_t wave_id,
                          uint32_t simd_id, const WavefrontState& w, uint64_t wave_dur) {
    if (!trace_file || wave_dur == 0) return;
    double cc = static_cast<double>(wave_dur);
    double mfma_util = static_cast<double>(w.mfma_total_exec_cycles) / cc * 100.0;
    double valu_util = static_cast<double>(w.valu_total_issue_cycles) / cc * 100.0;
    fprintf(trace_file,
        ",\n{\"ph\":\"M\",\"pid\":%u,\"tid\":%u,"
        "\"name\":\"thread_name\","
        "\"args\":{\"name\":\"wave%u/SIMD%u (VALU %.1f%% MFMA %.1f%%)\"}}",
        wg_flat, wave_id, wave_id, simd_id, valu_util, mfma_util);
}

void accumulate_wg_stats(const WorkgroupState& wg, ExecutionContext& ctx, bool uses_multi_wg_simd) {
    for (uint32_t w = 0; w < wg.waves.size(); w++) {
        uint64_t wave_dur = (wg.waves[w]->cycle_count >= wg.start_cycle)
            ? (wg.waves[w]->cycle_count - wg.start_cycle)
            : wg.waves[w]->cycle_count;
        ctx.accum_mfma_cycles += wg.waves[w]->mfma_total_exec_cycles;
        ctx.accum_valu_cycles += wg.waves[w]->valu_total_issue_cycles;
        ctx.accum_wave_cycles += wave_dur;
        uint32_t simd_id = uses_multi_wg_simd ? (w % NUM_SIMDS) : (w % NUM_SIMDS);
        emit_wave_trace_meta(ctx.trace_file, wg.wg_flat, w, simd_id, *wg.waves[w], wave_dur);
    }
}

void run_cdna3_windowed_scheduler(ExecutionContext& ctx, uint32_t total_wgs, uint32_t max_wgs_per_cu) {
    struct CuState {
        std::vector<uint32_t> queue;
        size_t q_head = 0;
        std::vector<WorkgroupState> resident;
        uint64_t simd_cycle[NUM_SIMDS] = {};
        uint32_t simd_next[NUM_SIMDS] = {};
    };

    std::vector<CuState> cus(ctx.num_cus);
    const char* xcd_sched = std::getenv("GCN_SIM_XCD_SCHED");
    bool chunk_sched = (xcd_sched && std::string(xcd_sched) == "chunk");
    constexpr uint32_t NUM_XCDS = 8;
    uint32_t cus_per_xcd = std::max(1u, ctx.num_cus / NUM_XCDS);

    for (uint32_t wg = 0; wg < total_wgs; wg++) {
        uint32_t xcd = chunk_sched
            ? ((wg * NUM_XCDS) / std::max(1u, total_wgs)) % NUM_XCDS
            : (wg % NUM_XCDS);
        uint32_t cu = chunk_sched
            ? (xcd * cus_per_xcd + (wg % cus_per_xcd)) % ctx.num_cus
            : (xcd * cus_per_xcd + ((wg / NUM_XCDS) % cus_per_xcd)) % ctx.num_cus;
        cus[cu].queue.push_back(wg);
    }

    std::vector<uint32_t> active_cus;
    for (uint32_t c = 0; c < ctx.num_cus; c++) {
        while (cus[c].resident.size() < max_wgs_per_cu && cus[c].q_head < cus[c].queue.size()) {
            WorkgroupState rwg;
            init_workgroup_waves(rwg, ctx, cus[c].queue[cus[c].q_head++], c, 0ULL);
            cus[c].resident.push_back(std::move(rwg));
        }
        if (!cus[c].resident.empty()) active_cus.push_back(c);
    }

    uint32_t completed_wgs = 0;
    uint64_t sim_clock = 0;
    constexpr uint64_t WINDOW_CYCLES = 64ULL;

    while (completed_wgs < total_wgs) {
        uint64_t window_end = sim_clock + WINDOW_CYCLES;
        uint64_t next_global_ready = UINT64_MAX;
        bool any_progress = false;

        for (size_t ci = 0; ci < active_cus.size(); ) {
            uint32_t c = active_cus[ci];
            CuState& cu = cus[c];
            for (uint32_t s = 0; s < NUM_SIMDS; s++) {
                if (cu.simd_cycle[s] < sim_clock) cu.simd_cycle[s] = sim_clock;
            }

            struct WaveSlot { size_t slot; uint32_t w; };
            std::vector<WaveSlot> simd_waves[NUM_SIMDS];
            for (size_t slot = 0; slot < cu.resident.size(); slot++) {
                const auto& wg = cu.resident[slot];
                for (uint32_t w = 0; w < wg.waves.size(); w++) {
                    if (wg.ended[w] || wg.at_barrier[w]) continue;
                    uint32_t s = static_cast<uint32_t>((slot * ctx.nominal_waves_per_wg + w) % NUM_SIMDS);
                    simd_waves[s].push_back({slot, w});
                }
            }

            for (uint32_t s = 0; s < NUM_SIMDS; s++) {
                auto& sw = simd_waves[s];
                if (sw.empty()) continue;
                uint32_t n = static_cast<uint32_t>(sw.size());
                while (cu.simd_cycle[s] < window_end) {
                    bool issued = false;
                    for (uint32_t i = 0; i < n; i++) {
                        uint32_t idx = (cu.simd_next[s] + i) % n;
                        auto& rwg = cu.resident[sw[idx].slot];
                        uint32_t w = sw[idx].w;
                        if (rwg.ended[w] || rwg.at_barrier[w]) continue;
                        auto& wave = *rwg.waves[w];
                        if (wave.cycle_count > cu.simd_cycle[s]) continue;

                        wave.cycle_count = std::max(wave.cycle_count, cu.simd_cycle[s]);
                        WaveStatus status = step_wavefront(wave);
                        cu.simd_cycle[s] += 4;
                        cu.simd_next[s] = (idx + 1) % n;
                        any_progress = true;
                        issued = true;
                        if (status == WaveStatus::ENDED) rwg.ended[w] = true;
                        else if (status == WaveStatus::BARRIER_HIT) rwg.at_barrier[w] = true;
                        break;
                    }
                    if (!issued) {
                        uint64_t min_ready = UINT64_MAX;
                        for (uint32_t idx = 0; idx < n; idx++) {
                            auto& rwg = cu.resident[sw[idx].slot];
                            uint32_t w = sw[idx].w;
                            if (rwg.ended[w] || rwg.at_barrier[w]) continue;
                            min_ready = std::min(min_ready, rwg.waves[w]->cycle_count);
                        }
                        if (min_ready != UINT64_MAX) {
                            if (min_ready < window_end && min_ready > cu.simd_cycle[s]) {
                                cu.simd_cycle[s] = min_ready;
                                any_progress = true;
                            } else {
                                next_global_ready = std::min(next_global_ready, min_ready);
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }

            for (size_t slot = 0; slot < cu.resident.size(); ) {
                auto& rwg = cu.resident[slot];
                uint32_t active_w = 0, barrier_w = 0;
                for (uint32_t w = 0; w < rwg.waves.size(); w++) {
                    if (rwg.ended[w]) continue;
                    active_w++;
                    if (rwg.at_barrier[w]) barrier_w++;
                }
                if (barrier_w > 0 && barrier_w == active_w) {
                    uint64_t b_cc = sync_barrier_cycles(rwg, ctx);
                    std::fill(rwg.at_barrier.begin(), rwg.at_barrier.end(), false);
                    next_global_ready = std::min(next_global_ready, b_cc);
                    any_progress = true;
                }
                if (active_w == 0) {
                    uint64_t wg_end = 0;
                    for (uint32_t w = 0; w < rwg.waves.size(); w++) {
                        wg_end = std::max(wg_end, rwg.waves[w]->cycle_count);
                        uint64_t wave_dur = (rwg.waves[w]->cycle_count >= rwg.start_cycle)
                            ? (rwg.waves[w]->cycle_count - rwg.start_cycle)
                            : rwg.waves[w]->cycle_count;
                        ctx.accum_mfma_cycles += rwg.waves[w]->mfma_total_exec_cycles;
                        ctx.accum_valu_cycles += rwg.waves[w]->valu_total_issue_cycles;
                        ctx.accum_wave_cycles += wave_dur;
                        emit_wave_trace_meta(ctx.trace_file, rwg.wg_flat, w,
                            static_cast<uint32_t>((slot * ctx.nominal_waves_per_wg + w) % NUM_SIMDS),
                            *rwg.waves[w], wave_dur);
                    }
                    ctx.cu_wall_cycles[c] = std::max(ctx.cu_wall_cycles[c], wg_end);
                    completed_wgs++;
                    any_progress = true;
                    cu.resident.erase(cu.resident.begin() + static_cast<ptrdiff_t>(slot));
                    if (cu.q_head < cu.queue.size()) {
                        uint64_t spawn_cc = std::max(sim_clock, *std::min_element(cu.simd_cycle, cu.simd_cycle + NUM_SIMDS));
                        WorkgroupState next_wg;
                        init_workgroup_waves(next_wg, ctx, cu.queue[cu.q_head++], c, spawn_cc);
                        cu.resident.push_back(std::move(next_wg));
                    }
                    continue;
                }
                slot++;
            }

            if (cu.resident.empty() && cu.q_head >= cu.queue.size()) {
                active_cus.erase(active_cus.begin() + static_cast<ptrdiff_t>(ci));
            } else {
                ci++;
            }
        }

        if (any_progress) {
            sim_clock = window_end;
        } else if (next_global_ready != UINT64_MAX && next_global_ready > sim_clock) {
            sim_clock = next_global_ready;
        } else {
            throw SchedulerDeadlockException(
                "CDNA3 scheduler deadlock: no runnable waves and no barrier release");
        }
    }
}

void run_multi_wg_scheduler(ExecutionContext& ctx, uint32_t total_wgs) {
    uint32_t max_active = std::min(total_wgs, ctx.num_cus);
    std::vector<WorkgroupState> active_wgs(max_active);
    uint32_t next_launch_idx = 0;
    for (uint32_t i = 0; i < max_active; i++) {
        init_workgroup_waves(active_wgs[i], ctx, next_launch_idx, next_launch_idx % ctx.num_cus, 0ULL);
        next_launch_idx++;
    }

    uint32_t completed_wgs = 0;
    while (completed_wgs < total_wgs) {
        for (uint32_t i = 0; i < max_active; i++) {
            auto& awg = active_wgs[i];
            if (!awg.active) continue;

            uint32_t active_waves = 0, barrier_count = 0;
            for (uint32_t w = 0; w < awg.waves.size(); w++) {
                if (awg.ended[w]) continue;
                active_waves++;
                if (awg.at_barrier[w]) {
                    barrier_count++;
                    continue;
                }
                WaveStatus status = run_wavefront(*awg.waves[w], 10000ULL);
                if (status == WaveStatus::ENDED) awg.ended[w] = true;
                else if (status == WaveStatus::BARRIER_HIT) {
                    awg.at_barrier[w] = true;
                    barrier_count++;
                }
            }

            if (barrier_count > 0 && barrier_count == active_waves) {
                sync_barrier_cycles(awg, ctx);
                std::fill(awg.at_barrier.begin(), awg.at_barrier.end(), false);
            }

            if (std::all_of(awg.ended.begin(), awg.ended.end(), [](bool e) { return e; })) {
                if (ctx.cfg.enable_cycle_counting) {
                    uint64_t max_cc = 0;
                    if (awg.waves.size() <= NUM_SIMDS) {
                        for (uint32_t w = 0; w < awg.waves.size(); w++) {
                            max_cc = std::max(max_cc, awg.waves[w]->cycle_count);
                        }
                    } else {
                        uint64_t simd_max_cc[NUM_SIMDS] = {};
                        uint64_t simd_issue_sum[NUM_SIMDS] = {};
                        for (uint32_t w = 0; w < awg.waves.size(); w++) {
                            uint32_t s = w % NUM_SIMDS;
                            simd_max_cc[s] = std::max(simd_max_cc[s], awg.waves[w]->cycle_count);
                            simd_issue_sum[s] += awg.waves[w]->insn_count * 4;
                        }
                        for (uint32_t s = 0; s < NUM_SIMDS; s++) {
                            max_cc = std::max(max_cc, std::max(simd_max_cc[s], simd_issue_sum[s]));
                        }
                    }
                    ctx.cu_wall_cycles[awg.cu_id] += max_cc;
                }
                accumulate_wg_stats(awg, ctx, false);
                completed_wgs++;
                if (next_launch_idx < total_wgs) {
                    init_workgroup_waves(awg, ctx, next_launch_idx, next_launch_idx % ctx.num_cus, 0ULL);
                    next_launch_idx++;
                } else {
                    awg.active = false;
                }
            }
        }
    }
}

void run_single_wg_scheduler(ExecutionContext& ctx) {
    WorkgroupState wg;
    init_workgroup_waves(wg, ctx, 0u, 0u, 0ULL);
    bool need_interleave = ctx.cfg.enable_cycle_counting && wg.waves.size() > NUM_SIMDS;

    if (need_interleave) {
        std::vector<std::vector<uint32_t>> simd_waves(NUM_SIMDS);
        for (uint32_t w = 0; w < wg.waves.size(); w++) simd_waves[w % NUM_SIMDS].push_back(w);
        uint64_t simd_cycle[NUM_SIMDS] = {};
        uint32_t next_on_simd[NUM_SIMDS] = {};

        for (;;) {
            uint32_t active = 0;
            bool all_at_barrier = true;
            for (uint32_t w = 0; w < wg.waves.size(); w++) {
                if (wg.ended[w]) continue;
                active++;
                if (!wg.at_barrier[w]) all_at_barrier = false;
            }
            if (active == 0) break;

            if (all_at_barrier) {
                uint64_t max_b_cc = sync_barrier_cycles(wg, ctx);
                for (uint32_t s = 0; s < NUM_SIMDS; s++) simd_cycle[s] = std::max(simd_cycle[s], max_b_cc);
                std::fill(wg.at_barrier.begin(), wg.at_barrier.end(), false);
                continue;
            }

            bool any_issued = false;
            for (uint32_t s = 0; s < NUM_SIMDS; s++) {
                auto& sw = simd_waves[s];
                if (sw.empty()) continue;
                uint32_t n = static_cast<uint32_t>(sw.size());
                bool issued = false;
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t idx = (next_on_simd[s] + i) % n;
                    uint32_t w = sw[idx];
                    if (wg.ended[w] || wg.at_barrier[w]) continue;
                    if (wg.waves[w]->cycle_count > simd_cycle[s]) continue;
                    wg.waves[w]->cycle_count = std::max(wg.waves[w]->cycle_count, simd_cycle[s]);
                    WaveStatus status = step_wavefront(*wg.waves[w]);
                    simd_cycle[s] += 4;
                    next_on_simd[s] = (idx + 1) % n;
                    if (status == WaveStatus::ENDED) wg.ended[w] = true;
                    else if (status == WaveStatus::BARRIER_HIT) wg.at_barrier[w] = true;
                    issued = true;
                    any_issued = true;
                    break;
                }
                if (!issued) {
                    uint64_t min_ready = UINT64_MAX;
                    for (uint32_t idx = 0; idx < n; idx++) {
                        uint32_t w = sw[idx];
                        if (!wg.ended[w] && !wg.at_barrier[w]) {
                            min_ready = std::min(min_ready, wg.waves[w]->cycle_count);
                        }
                    }
                    if (min_ready != UINT64_MAX && min_ready > simd_cycle[s]) simd_cycle[s] = min_ready;
                }
            }
            if (!any_issued && !all_at_barrier) {
                bool all_done = std::all_of(wg.ended.begin(), wg.ended.end(), [](bool e) { return e; });
                if (all_done) break;
            }
        }
        ctx.cu_wall_cycles[0] += *std::max_element(simd_cycle, simd_cycle + NUM_SIMDS);
    } else {
        for (;;) {
            uint32_t active_count = 0, barrier_count = 0;
            for (uint32_t w = 0; w < wg.waves.size(); w++) {
                if (wg.ended[w]) continue;
                active_count++;
                if (wg.at_barrier[w]) {
                    barrier_count++;
                    continue;
                }
                WaveStatus status = run_wavefront(*wg.waves[w]);
                if (status == WaveStatus::ENDED) wg.ended[w] = true;
                else if (status == WaveStatus::BARRIER_HIT) {
                    wg.at_barrier[w] = true;
                    barrier_count++;
                }
            }
            if (active_count == 0) break;
            if (barrier_count > 0 && barrier_count == active_count) {
                sync_barrier_cycles(wg, ctx);
                std::fill(wg.at_barrier.begin(), wg.at_barrier.end(), false);
            }
        }
        if (ctx.cfg.enable_cycle_counting) {
            uint64_t max_cc = 0;
            for (uint32_t w = 0; w < wg.waves.size(); w++) {
                max_cc = std::max(max_cc, wg.waves[w]->cycle_count);
            }
            ctx.cu_wall_cycles[0] += max_cc;
        }
    }
    accumulate_wg_stats(wg, ctx, false);
}

} // namespace

bool launch_kernel(const KernelInfo& kernel, const LaunchConfig& cfg, std::string& error_msg,
                   uint64_t* total_cycles, KernelStats* stats) {
    if (!kernel.descriptor) {
        error_msg = "Kernel descriptor is null";
        return false;
    }
    if (!kernel.code_ptr) {
        error_msg = "Kernel code pointer is null";
        return false;
    }

    if (total_cycles) *total_cycles = 0;
    if (stats) *stats = KernelStats();

    uint32_t block_x = std::max(1u, cfg.block_x);
    uint32_t block_y = std::max(1u, cfg.block_y);
    uint32_t block_z = std::max(1u, cfg.block_z);
    uint32_t grid_x  = std::max(1u, cfg.grid_x);
    uint32_t grid_y  = std::max(1u, cfg.grid_y);
    uint32_t grid_z  = std::max(1u, cfg.grid_z);

    const bool has_z_dimension = grid_z > 1 || block_z > 1;
    const bool has_y_dimension = grid_y > 1 || block_y > 1;
    const uint16_t grid_dims = has_z_dimension ? 3 : (has_y_dimension ? 2 : 1);
    if (kernel.uniform_work_group_size &&
        (grid_x % block_x != 0 || grid_y % block_y != 0 || grid_z % block_z != 0)) {
        error_msg = "Kernel requires a uniform workgroup size";
        return false;
    }

    constexpr uint32_t max_block_dim = UINT16_MAX;
    const uint64_t block_threads = static_cast<uint64_t>(block_x) * block_y;
    if (block_x > max_block_dim || block_y > max_block_dim || block_z > max_block_dim ||
        block_threads > UINT32_MAX / block_z) {
        error_msg = "Workgroup dimensions exceed simulator limits";
        return false;
    }

    const uint32_t wg_count_x = 1 + (grid_x - 1) / block_x;
    const uint32_t wg_count_y = 1 + (grid_y - 1) / block_y;
    const uint32_t wg_count_z = 1 + (grid_z - 1) / block_z;
    const uint64_t wg_count_xy = static_cast<uint64_t>(wg_count_x) * wg_count_y;
    if (wg_count_xy > UINT32_MAX / wg_count_z) {
        error_msg = "Grid contains too many workgroups";
        return false;
    }
    const uint32_t total_wgs = static_cast<uint32_t>(wg_count_xy * wg_count_z);
    const bool wave32 = kernel.is_gfx1201 || kernel.wavefront_size == 32 ||
                        (kernel.descriptor->kernel_code_properties & KCP_ENABLE_WAVEFRONT_SIZE32);
    const uint32_t wave_sz = wave32 ? 32 : 64;
    const auto waves_per_wg = static_cast<uint32_t>(1 + (block_threads * block_z - 1) / wave_sz);

    FILE* trace_file = nullptr;
    const char* trace_path = cfg.trace_path ? cfg.trace_path : std::getenv("GCNSIM_TRACE");
    if (trace_path && cfg.enable_cycle_counting) {
        trace_file = fopen(trace_path, "w");
        if (trace_file) {
            fprintf(trace_file, "{\"traceEvents\":[\n");
            fprintf(trace_file,
                "{\"ph\":\"M\",\"pid\":0,\"tid\":0,\"name\":\"process_name\","
                "\"args\":{\"name\":\"gcn-sim\"}}");
        }
    }

    size_t kernarg_size = 0;
    std::vector<uint8_t> kernarg_buf = build_kernarg_buffer(
        kernel, cfg, block_x, block_y, block_z, grid_x, grid_y, grid_z, grid_dims, kernarg_size);
    const uint8_t* kernarg = kernarg_buf.data();

    struct ScopedMemRegistrations {
        std::vector<uint64_t> bases;
        void add(const void* ptr, size_t sz, const char* tag) {
            if (ptr && sz > 0 && MemoryManager::Get().IsStrictMode()) {
                uint64_t b = reinterpret_cast<uint64_t>(ptr);
                MemoryManager::Get().RegisterRegion(b, sz, tag);
                bases.push_back(b);
            }
        }
        ~ScopedMemRegistrations() {
            for (uint64_t b : bases) MemoryManager::Get().UnregisterRegion(b);
        }
    } mem_guard;
    mem_guard.add(kernarg, kernarg_size, "kernarg");

    uint8_t dispatch_pkt[64] = {};
    build_dispatch_packet(kernel, block_x, block_y, block_z,
                          grid_x, grid_y, grid_z, kernarg, grid_dims, dispatch_pkt);
    mem_guard.add(dispatch_pkt, sizeof(dispatch_pkt), "dispatch_pkt");

    uint32_t num_cus = cfg.num_cus;
    if (num_cus == 0) {
        if (kernel.is_gfx950) num_cus = 256;
        else if (kernel.is_gfx942) num_cus = 304;
        else if (kernel.is_gfx908) num_cus = 120;
        else if (kernel.is_gfx1201) num_cus = 32;
        else num_cus = 104;
    }

    std::unique_ptr<CacheModel> global_cache;
    if (cfg.enable_cycle_counting) {
        global_cache = std::make_unique<CacheModel>(build_cache_config(kernel, cfg), num_cus);
    }

    uint32_t lds_bytes = kernel.descriptor->group_segment_fixed_size + cfg.shared_mem_bytes;
    uint32_t scratch_per_lane = kernel.descriptor->private_segment_fixed_size;
    uint32_t max_wgs_per_cu = kernel.is_gfx942
        ? compute_cdna3_max_wgs_per_cu(kernel, waves_per_wg, lds_bytes)
        : 1u;

    ExecutionContext ctx{
        kernel, cfg, kernarg, dispatch_pkt, global_cache.get(), trace_file,
        block_x, block_y, block_z, grid_x, grid_y, grid_z, wg_count_x, wg_count_y,
        wave_sz, waves_per_wg, lds_bytes, scratch_per_lane, scratch_per_lane * wave_sz,
        num_cus, std::vector<uint64_t>(num_cus, 0), 0, 0, 0
    };

    try {
        if (kernel.is_gfx942 && cfg.enable_cycle_counting) {
            run_cdna3_windowed_scheduler(ctx, total_wgs, max_wgs_per_cu);
        } else if (total_wgs > 1) {
            run_multi_wg_scheduler(ctx, total_wgs);
        } else {
            run_single_wg_scheduler(ctx);
        }

        uint64_t max_cu_wall = *std::max_element(ctx.cu_wall_cycles.begin(), ctx.cu_wall_cycles.end());
        if (total_cycles && cfg.enable_cycle_counting) {
            *total_cycles = max_cu_wall;
        }
        if (stats) {
            stats->total_cycles = cfg.enable_cycle_counting ? max_cu_wall : 0;
            stats->total_mfma_cycles = ctx.accum_mfma_cycles;
            stats->total_valu_cycles = ctx.accum_valu_cycles;
            stats->total_wave_cycles = ctx.accum_wave_cycles;
            stats->mfma_utilization = (ctx.accum_wave_cycles > 0)
                ? static_cast<double>(ctx.accum_mfma_cycles) / static_cast<double>(ctx.accum_wave_cycles)
                : 0.0;
            stats->valu_utilization = (ctx.accum_wave_cycles > 0)
                ? static_cast<double>(ctx.accum_valu_cycles) / static_cast<double>(ctx.accum_wave_cycles)
                : 0.0;
            stats->compute_intensity = std::min(1.0, stats->mfma_utilization + 0.5 * stats->valu_utilization);
            stats->max_wgs_per_cu = max_wgs_per_cu;
            if (max_cu_wall > 0 && num_cus > 0) {
                double total_wave_slots = static_cast<double>(max_cu_wall) * static_cast<double>(num_cus) * 32.0;
                stats->achieved_occupancy = std::min(1.0, static_cast<double>(ctx.accum_wave_cycles) / total_wave_slots);
            }
            if (global_cache) {
                stats->l1_hits   = global_cache->l1_hits();
                stats->l1_misses = global_cache->l1_misses();
                stats->l2_hits   = global_cache->l2_hits();
                stats->l2_misses = global_cache->l2_misses();
                stats->l3_hits   = global_cache->l3_hits();
                stats->l3_misses = global_cache->l3_misses();
                stats->l1_bytes  = global_cache->l1_bytes();
                stats->l2_bytes  = global_cache->l2_bytes();
                stats->l3_bytes  = global_cache->l3_bytes();
                stats->hbm_bytes = global_cache->hbm_bytes();
            }
        }
    } catch (const MemoryFaultException& ex) {
        error_msg = ex.what();
        if (trace_file) fclose(trace_file);
        return false;
    } catch (const std::exception& ex) {
        error_msg = ex.what();
        if (trace_file) fclose(trace_file);
        return false;
    }

    if (trace_file) {
        fprintf(trace_file, "\n]}\n");
        fclose(trace_file);
    }
    return true;
}

} // namespace gcnsim
