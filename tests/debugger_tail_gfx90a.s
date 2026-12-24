    .text
    .amdgcn_target "amdgcn-amd-amdhsa--gfx90a:xnack-"
    .globl debugger_tail
    .type debugger_tail,@function
    .p2align 8
debugger_tail:
    // s[0:1]: kernarg, s2: workgroup x, v0: local lane index.
    s_load_dwordx2 s[4:5], s[0:1], 0
    s_load_dword s6, s[0:1], 8
    s_waitcnt lgkmcnt(0)
    s_cmp_eq_u32 s6, 255
    s_cbranch_scc1 .Lunsupported
    s_cmp_eq_u32 s2, 1
    s_cselect_b32 s7, s6, 1
    v_mov_b32 v1, s2
    v_lshlrev_b32 v1, 6, v1
    v_add_u32 v1, v0, v1
    v_cmp_ne_u32_e32 vcc, s7, v0
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lend
    v_lshlrev_b32 v2, 2, v1
    global_store_dword v2, v1, s[4:5]
    s_waitcnt vmcnt(0)
.Lend:
    s_endpgm
.Lunsupported:
    .long 0xffffffff
    s_endpgm
    .size debugger_tail, .-debugger_tail

    .rodata
    .p2align 6
    .protected debugger_tail.kd
    .amdhsa_kernel debugger_tail
        .amdhsa_kernarg_size 16
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_next_free_vgpr 4
        .amdhsa_next_free_sgpr 8
        .amdhsa_accum_offset 4
    .end_amdhsa_kernel

    .amdgpu_metadata
---
amdhsa.version: [1, 1]
amdhsa.target: amdgcn-amd-amdhsa--gfx90a:xnack-
amdhsa.kernels:
  - .name: debugger_tail
    .symbol: debugger_tail.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 8
    .vgpr_count: 4
    .max_flat_workgroup_size: 64
    .uniform_work_group_size: 0
    .args:
      - .name: output
        .offset: 0
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .name: tail_skip_lane
        .offset: 8
        .size: 4
        .value_kind: by_value
...
    .end_amdgpu_metadata
