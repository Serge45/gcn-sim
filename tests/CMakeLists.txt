find_package(GTest REQUIRED)

# test_elf_loader
add_executable(test_elf_loader test_elf_loader.cpp)
target_link_libraries(test_elf_loader gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_elf_loader COMMAND test_elf_loader
         --hsaco ${CMAKE_BINARY_DIR}/tools/vector_add/vector_add.hsaco)

# test_isa_decoder
add_executable(test_isa_decoder test_isa_decoder.cpp)
target_link_libraries(test_isa_decoder gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_isa_decoder COMMAND test_isa_decoder)

# test_isa_executor
add_executable(test_isa_executor test_isa_executor.cpp)
target_link_libraries(test_isa_executor gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_isa_executor COMMAND test_isa_executor)

# test_wavefront
add_executable(test_wavefront test_wavefront.cpp)
target_link_libraries(test_wavefront gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_wavefront COMMAND test_wavefront)

# test_vector_add (integration test)
add_executable(test_vector_add test_vector_add.cpp)
target_link_libraries(test_vector_add gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_vector_add COMMAND test_vector_add
         --hsaco ${CMAKE_BINARY_DIR}/tools/vector_add/vector_add.hsaco)

# test_gemm_mfma (MFMA 4x4x1 integration test)
add_executable(test_gemm_mfma test_gemm_mfma.cpp)
target_link_libraries(test_gemm_mfma gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_gemm_mfma COMMAND test_gemm_mfma
         --hsaco ${CMAKE_BINARY_DIR}/tools/gemm_mfma/gemm_mfma.hsaco)

# test_mfma_kernels (16x16x1, 16x16x4, 32x32x1, 32x32x2 integration tests)
add_executable(test_mfma_kernels test_mfma_kernels.cpp)
target_link_libraries(test_mfma_kernels gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_mfma_kernels COMMAND test_mfma_kernels
         --hsaco ${CMAKE_BINARY_DIR}/tools/mfma_kernels/mfma_kernels.hsaco)

# test_asm_gemm (hand-written GFX90A assembly MFMA GEMM integration test)
add_executable(test_asm_gemm test_asm_gemm.cpp)
target_link_libraries(test_asm_gemm gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_asm_gemm COMMAND test_asm_gemm
         --hsaco ${CMAKE_BINARY_DIR}/tools/asm_gemm_mfma/asm_gemm_mfma.co)
add_dependencies(test_asm_gemm asm_gemm_mfma_co)

# test_cycle_model
add_executable(test_cycle_model test_cycle_model.cpp)
target_link_libraries(test_cycle_model gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_cycle_model COMMAND test_cycle_model)

# test_cache_model
add_executable(test_cache_model test_cache_model.cpp)
target_link_libraries(test_cache_model gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_cache_model COMMAND test_cache_model)

# test_tensile_gemm (Tensile-style MFMA 16x16x1 GEMM with LDS + barrier)
add_executable(test_tensile_gemm test_tensile_gemm.cpp)
target_link_libraries(test_tensile_gemm gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_tensile_gemm COMMAND test_tensile_gemm
         --hsaco ${CMAKE_BINARY_DIR}/tools/tensile_style_gemm/tensile_style_gemm.co)
add_dependencies(test_tensile_gemm tensile_style_gemm_co)

# test_hijack_vector_add
add_executable(test_hijack_vector_add test_hijack_vector_add.cpp)
target_link_libraries(test_hijack_vector_add gcnsim_hip gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_hijack_vector_add COMMAND test_hijack_vector_add
         --hsaco ${CMAKE_BINARY_DIR}/tools/vector_add/vector_add.hsaco)
add_dependencies(test_hijack_vector_add gcnsim_hip)

# test_hijack_asm_gemm
add_executable(test_hijack_asm_gemm test_hijack_asm_gemm.cpp)
target_link_libraries(test_hijack_asm_gemm gcnsim_hip gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_hijack_asm_gemm COMMAND test_hijack_asm_gemm
         --asm-co ${CMAKE_BINARY_DIR}/tools/asm_gemm_mfma/asm_gemm_mfma.co)
add_dependencies(test_hijack_asm_gemm gcnsim_hip asm_gemm_mfma_co)

# test_debugger
add_executable(test_debugger test_debugger.cpp)
target_link_libraries(test_debugger gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_debugger COMMAND test_debugger)

# test_cov5 (Code Object Version 5 & Memory Fault Handling)
add_executable(test_cov5 test_cov5.cpp)
target_link_libraries(test_cov5 gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_cov5 COMMAND test_cov5
         --hsaco ${CMAKE_BINARY_DIR}/tools/cov5_kernel/cov5_kernel.hsaco)
add_dependencies(test_cov5 cov5_kernel_hsaco)

# test_hip_runtime (HIP Runtime Expansion & Dual-GCD MI200)
add_executable(test_hip_runtime test_hip_runtime.cpp)
target_link_libraries(test_hip_runtime gcnsim_hip gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_hip_runtime COMMAND test_hip_runtime)
add_dependencies(test_hip_runtime gcnsim_hip)

# test_hip_symbols (Phase 3: __hipRegisterVar, Symbols & hipModuleLoadData)
add_executable(test_hip_symbols test_hip_symbols.cpp)
target_link_libraries(test_hip_symbols gcnsim_hip gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_hip_symbols COMMAND test_hip_symbols)
add_dependencies(test_hip_symbols gcnsim_hip vector_add_hsaco)

# test_cdna4_gemm (AMD Instinct MI-350 / CDNA4 / GFX950 Hardware Kernel Test)
add_executable(test_cdna4_gemm test_cdna4_gemm.cpp)
target_link_libraries(test_cdna4_gemm gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_cdna4_gemm COMMAND test_cdna4_gemm
         --hsaco ${CMAKE_BINARY_DIR}/tools/cdna4_gemm/cdna4_gemm.co)
add_dependencies(test_cdna4_gemm cdna4_gemm_co)

# test_rdna4_gfx1201 (AMD Radeon RX 9070 XT / RDNA4 / GFX1201 Wave32 & WMMA Test)
add_executable(test_rdna4_gfx1201 test_rdna4_gfx1201.cpp)
target_link_libraries(test_rdna4_gfx1201 gcnsim_hip gcnsim GTest::gtest GTest::gtest_main)
add_test(NAME test_rdna4_gfx1201 COMMAND test_rdna4_gfx1201)
add_dependencies(test_rdna4_gfx1201 gcnsim_hip)

# test_cdna3_perf_model (CDNA3 / MI300X Perf Projection Calibration Suite)
add_executable(test_cdna3_perf_model test_cdna3_perf_model.cpp)
target_link_libraries(test_cdna3_perf_model PRIVATE gcnsim GTest::gtest_main)
add_test(NAME test_cdna3_perf_model COMMAND test_cdna3_perf_model)

add_executable(test_regression_fixes test_regression_fixes.cpp)
target_link_libraries(test_regression_fixes PRIVATE gcnsim GTest::gtest_main)
add_test(NAME test_regression_fixes COMMAND test_regression_fixes)

# real_rocm_app (Real ROCm host application for gcndb GDB/MI integration tests)
find_program(HIPCC hipcc PATHS /opt/rocm/bin /opt/rocm-7.0.0/bin)
if(HIPCC)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/real_rocm_app
        COMMAND ${HIPCC} -g --offload-arch=gfx90a ${CMAKE_CURRENT_SOURCE_DIR}/real_rocm_app.cpp -o ${CMAKE_CURRENT_BINARY_DIR}/real_rocm_app
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/real_rocm_app.cpp
        COMMENT "Compiling real_rocm_app with hipcc"
    )
    add_custom_target(real_rocm_app_target ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/real_rocm_app)

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_hijack_debugger_mi
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_mi_flow.py
                         $<TARGET_FILE:gcndb> ${CMAKE_CURRENT_BINARY_DIR}/real_rocm_app)
    endif()

    if(AMDGPU_CLANG)
        set(REPLAY_APP ${CMAKE_CURRENT_BINARY_DIR}/debugger_replay_app)
        set(REPLAY_HSACO ${CMAKE_CURRENT_BINARY_DIR}/debugger_tail_gfx90a.hsaco)
        add_custom_command(
            OUTPUT ${REPLAY_APP}
            COMMAND ${HIPCC} -std=c++17 --offload-arch=gfx90a
                    ${CMAKE_CURRENT_SOURCE_DIR}/debugger_replay_app.cpp -o ${REPLAY_APP}
            DEPENDS debugger_replay_app.cpp
            VERBATIM)
        add_custom_command(
            OUTPUT ${REPLAY_HSACO}
            COMMAND ${AMDGPU_CLANG} -x assembler -target amdgcn-amd-amdhsa
                    -mcpu=gfx90a:xnack- -mcode-object-version=4 -g -c
                    ${CMAKE_CURRENT_SOURCE_DIR}/debugger_tail_gfx90a.s
                    -o debugger_tail_gfx90a.o
            COMMAND ${AMDGPU_CLANG} -target amdgcn-amd-amdhsa -mcpu=gfx90a:xnack-
                    debugger_tail_gfx90a.o -o ${REPLAY_HSACO}
            BYPRODUCTS debugger_tail_gfx90a.o
            DEPENDS debugger_tail_gfx90a.s
            VERBATIM)
        add_custom_target(debugger_replay_fixture ALL DEPENDS ${REPLAY_APP} ${REPLAY_HSACO})
        if(Python3_Interpreter_FOUND)
            add_test(NAME test_hijack_debugger_replay
                     COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_mi_flow.py
                             $<TARGET_FILE:gcndb> ${REPLAY_APP} ${REPLAY_HSACO})
            set_tests_properties(test_hijack_debugger_replay PROPERTIES TIMEOUT 125)
        endif()
    endif()

    # hipblaslt_gemm_bench (Production hipBLASLt GEMM benchmark on gcn-sim)
    if(EXISTS "/opt/rocm/lib/libhipblaslt.so" OR EXISTS "/opt/rocm-7.0.0/lib/libhipblaslt.so")
        add_custom_command(
            OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_gemm_bench
            COMMAND ${HIPCC} -O2 --offload-arch=gfx90a ${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_gemm_bench.cpp -lhipblaslt -o ${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_gemm_bench
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_gemm_bench.cpp
            COMMENT "Compiling hipblaslt_gemm_bench with hipcc"
        )
        add_custom_target(hipblaslt_gemm_bench_target ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_gemm_bench)
    endif()
endif()
