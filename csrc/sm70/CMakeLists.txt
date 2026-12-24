# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.0.1 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# One library per architecture: ONECAT_SM_ARCH=70 builds lib1cat_sm70.so (Volta, the default),
# ONECAT_SM_ARCH=75 builds lib1cat_sm75.so (Turing) from the same sources. Both export the same
# C ABI. The AOT target is locked here, before project() initializes the CUDA language flags.
set(ONECAT_SM_ARCH "70" CACHE STRING "Target architecture of this build: 70 (Volta) or 75 (Turing)")
set_property(CACHE ONECAT_SM_ARCH PROPERTY STRINGS 70 75)
if(NOT ONECAT_SM_ARCH MATCHES "^(70|75)$")
  message(FATAL_ERROR "ONECAT_SM_ARCH must be 70 or 75, got '${ONECAT_SM_ARCH}'")
endif()
set(ONECAT_LIB "1cat_sm${ONECAT_SM_ARCH}")
# A build directory serves one architecture: a CMAKE_CUDA_ARCHITECTURES that names another one (on the
# command line, or cached from an earlier configure) would compile kernels for the wrong target.
if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL ONECAT_SM_ARCH)
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES='${CMAKE_CUDA_ARCHITECTURES}' contradicts "
    "ONECAT_SM_ARCH=${ONECAT_SM_ARCH}; set only ONECAT_SM_ARCH and use one build directory per architecture")
endif()
set(CMAKE_CUDA_ARCHITECTURES ${ONECAT_SM_ARCH} CACHE STRING "Target CUDA architectures (one per library)" FORCE)

project(onecat_sm70 VERSION 2.0.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

set(ONECAT_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")

# L0 Shared Runtime + Volta SM70 Backend Identity
set(ONECAT_RUNTIME_SRCS
  "${ONECAT_CORE_DIR}/runtime/error.cpp"
  "${ONECAT_CORE_DIR}/runtime/abi_layout.cpp"
  "${ONECAT_CORE_DIR}/runtime/device_session.cpp"
  "${ONECAT_CORE_DIR}/runtime/sm_partition.cpp"
  "${ONECAT_CORE_DIR}/runtime/vram_pool.cpp"
  "${ONECAT_CORE_DIR}/runtime/pinned_ring.cpp"
  "${ONECAT_CORE_DIR}/runtime/graph_cache.cpp"
  "${ONECAT_CORE_DIR}/runtime/abort_coordinator.cpp"
  "${ONECAT_CORE_DIR}/runtime/cuda_trace.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/backend_info.cpp"
)

# L1 Shared Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/comm/*.cu"
  "${ONECAT_CORE_DIR}/comm/*.cpp"
)

# L2 Portable Core + Volta/Turing AOT kernel sources. Kernels with an architecture suffix
# (`<op>_sm75.cu`) are the native implementations of that architecture: they are built only
# into the library of that architecture, as their own object library. Every other kernel is
# the generic Volta implementation; the sm_75 library compiles it for sm_75 (ptxas translates
# mma.m8n8k4 to HMMA.884).
file(GLOB_RECURSE ONECAT_CORE_KERNEL_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_SM70_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_KERNEL_SM75_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*_sm75.cu"
)
if(ONECAT_KERNEL_SM75_SRCS)
  list(REMOVE_ITEM ONECAT_SM70_KERNEL_SRCS ${ONECAT_KERNEL_SM75_SRCS})
endif()

set(ONECAT_LIB_EXTRA_OBJECTS "")
if(ONECAT_SM_ARCH STREQUAL "75" AND ONECAT_KERNEL_SM75_SRCS)
  add_library(1cat_kernels_sm75 OBJECT ${ONECAT_KERNEL_SM75_SRCS})
  set_target_properties(1cat_kernels_sm75 PROPERTIES
    CUDA_ARCHITECTURES "75"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(1cat_kernels_sm75 PRIVATE
    "${ONECAT_CORE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${ONECAT_CORE_DIR}"
  )
  target_compile_definitions(1cat_kernels_sm75 PRIVATE ONECAT_TARGET_SM75=1)
  target_compile_options(1cat_kernels_sm75 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
  )
  set(ONECAT_LIB_EXTRA_OBJECTS $<TARGET_OBJECTS:1cat_kernels_sm75>)
endif()

add_library(${ONECAT_LIB} SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_CORE_KERNEL_SRCS}
  ${ONECAT_SM70_KERNEL_SRCS}
  ${ONECAT_LIB_EXTRA_OBJECTS}
)

set_target_properties(${ONECAT_LIB} PROPERTIES
  OUTPUT_NAME "${ONECAT_LIB}"
  CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

# Host code picks kernels by what the target architecture holds (kernels/common/target_arch.hpp).
if(ONECAT_SM_ARCH STREQUAL "75")
  target_compile_definitions(${ONECAT_LIB} PUBLIC ONECAT_TARGET_SM75=1)
endif()

target_include_directories(${ONECAT_LIB}
  PUBLIC
    "${ONECAT_CORE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${ONECAT_CORE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(${ONECAT_LIB} PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(${ONECAT_LIB} PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cu")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${ONECAT_CORE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${ONECAT_CORE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      ${ONECAT_LIB}
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_comm_abort_rendezvous "tests/test_comm_abort_rendezvous")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_device_total_vram "tests/test_device_total_vram")
onecat_add_test_if_exists(test_launch_validation "tests/test_launch_validation")
onecat_add_test_if_exists(test_pinned_prefault "tests/test_pinned_prefault")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_fp8_dense_decode "tests/test_fp8_dense_decode")
onecat_add_test_if_exists(test_dense_tile_select "tests/test_dense_tile_select")
onecat_add_test_if_exists(test_dense_fp16_tiled "tests/test_dense_fp16_tiled")
onecat_add_test_if_exists(test_skinny_moe_plan "tests/test_skinny_moe_plan")
onecat_add_test_if_exists(test_moe_fp8_prefill "tests/test_moe_fp8_prefill")
onecat_add_test_if_exists(test_moe_nvfp4_s6_scales "tests/test_moe_nvfp4_s6_scales")
onecat_add_test_if_exists(test_moe_nvfp4_prefill "tests/test_moe_nvfp4_prefill")
if(TARGET test_moe_nvfp4_prefill)
  # guarded allocations (virtual memory management) in the test
  target_link_libraries(test_moe_nvfp4_prefill PRIVATE CUDA::cuda_driver)
endif()
onecat_add_test_if_exists(test_moe_nvfp4_s6_prepack "tests/test_moe_nvfp4_s6_prepack")
onecat_add_test_if_exists(test_moe_nvfp4_s6_frag75 "tests/test_moe_nvfp4_s6_frag75")
onecat_add_test_if_exists(test_moe_router_streams "tests/test_moe_router_streams")
onecat_add_test_if_exists(test_moe_w2_streams "tests/test_moe_w2_streams")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_prefill_d128 "tests/test_prefill_d128")
onecat_add_test_if_exists(test_tiered_kv "tests/test_tiered_kv")
onecat_add_test_if_exists(test_gemm_head_batched_skinny "tests/test_gemm_head_batched_skinny")
onecat_add_test_if_exists(test_nvfp4_rows "tests/test_nvfp4_rows")
onecat_add_test_if_exists(test_local_topk_ties "tests/test_local_topk_ties")
onecat_add_test_if_exists(test_pooled_key_head_batched "tests/test_pooled_key_head_batched")
onecat_add_test_if_exists(test_mla_latent_int8 "tests/test_mla_latent_int8")
onecat_add_test_if_exists(test_mla_attn_scalar_fp16 "tests/test_mla_attn_scalar_fp16")
onecat_add_test_if_exists(test_glm_kv_int8 "tests/test_glm_kv_int8")
onecat_add_test_if_exists(test_kda_recurrent "tests/test_kda_recurrent")
onecat_add_test_if_exists(test_kda_chunk "tests/test_kda_chunk")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_dense_vision "tests/test_dense_vision")
onecat_add_test_if_exists(test_dflash2_silu_rows "tests/test_dflash2_silu_rows")
onecat_add_test_if_exists(test_dflash2_silu_variants "tests/test_dflash2_silu_variants")
onecat_add_test_if_exists(test_dflash2_attn_split_counters "tests/test_dflash2_attn_split_counters")
onecat_add_test_if_exists(test_spec_selector_edges "tests/test_spec_selector_edges")
onecat_add_test_if_exists(bench_dflash2_silu_mul "tests/bench_dflash2_silu_mul")
onecat_add_test_if_exists(test_vision_attn_tc "tests/test_vision_attn_tc")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(bench_fp16_dense_tc "tests/bench_fp16_dense_tc")
onecat_add_test_if_exists(test_fp16_gemm_row_invariance "tests/test_fp16_gemm_row_invariance")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_fp8_mx32 "tests/test_fp8_mx32")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_mhc_mixes_collapse "tests/test_mhc_mixes_collapse")
onecat_add_test_if_exists(test_mla_topk_local "tests/test_mla_topk_local")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_mla_index_score "tests/test_mla_index_score")
onecat_add_test_if_exists(test_mla_index_h4 "tests/test_mla_index_h4")
onecat_add_test_if_exists(test_wave10_megafused "tests/test_wave10_megafused")
onecat_add_test_if_exists(test_wave10c_tp8_sharded "tests/test_wave10c_tp8_sharded")
onecat_add_test_if_exists(test_tp8_bridge8_pruned "tests/test_tp8_bridge8_pruned")
onecat_add_test_if_exists(test_qsa_fused_prep_index "tests/test_qsa_fused_prep_index")
onecat_add_test_if_exists(test_qsa_index_shard "tests/test_qsa_index_shard")
# Host-mapped group on any machine with two GPUs: the copy path only exists there.
onecat_add_test_if_exists(test_copy_allreduce "tests/test_copy_allreduce")
if(TEST test_copy_allreduce)
  set_tests_properties(test_copy_allreduce PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_comm_allgather_stress "tests/test_comm_allgather_stress")
if(TEST test_comm_allgather_stress)
  set_tests_properties(test_comm_allgather_stress PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_allreduce_uneven_slices "tests/test_allreduce_uneven_slices")
if(TEST test_allreduce_uneven_slices)
  set_tests_properties(test_allreduce_uneven_slices PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_prefill_sandwich_norm "tests/test_prefill_sandwich_norm")
if(TEST test_prefill_sandwich_norm)
  set_tests_properties(test_prefill_sandwich_norm PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_fp16_gemm_accuracy "tests/test_fp16_gemm_accuracy")
onecat_add_test_if_exists(test_fp8_block_prefill_accuracy "tests/test_fp8_block_prefill_accuracy")
onecat_add_test_if_exists(test_lm_head_fp8_topk "tests/test_lm_head_fp8_topk")

# Benchmark (not a CTest): latent MLA attention over the INT8 cache, scalar against tensor-core
# kernel.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_mla_latent_tc.cu")
  add_executable(bench_mla_latent_tc tests/bench_mla_latent_tc.cu)
  target_include_directories(bench_mla_latent_tc PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_mla_latent_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_mla_latent_tc PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_mla_latent_tc PRIVATE ${ONECAT_LIB} CUDA::cudart pthread)
endif()
# The two-halves decode route is a Volta route: the Turing kernels have no stages.
if(ONECAT_SM_ARCH STREQUAL "70")
  onecat_add_test_if_exists(test_moe_nvfp4_group_split "tests/test_moe_nvfp4_group_split")
endif()

# Benchmark (not a CTest): all-reduce of a host-mapped pair on the kernels and on the copy path.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_copy_allreduce.cpp")
  add_executable(bench_copy_allreduce tests/bench_copy_allreduce.cpp)
  target_include_directories(bench_copy_allreduce PRIVATE "${ONECAT_CORE_DIR}/include")
  target_compile_options(bench_copy_allreduce PRIVATE -O3)
  set_target_properties(bench_copy_allreduce PROPERTIES BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_copy_allreduce PRIVATE ${ONECAT_LIB} pthread)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_local_topk.cu")
  add_executable(bench_local_topk tests/bench_local_topk.cu)
  target_include_directories(bench_local_topk PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_local_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_local_topk PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_local_topk PRIVATE ${ONECAT_LIB} CUDA::cudart pthread)
endif()
onecat_add_test_if_exists(test_aux_capture "tests/test_aux_capture")
onecat_add_test_if_exists(test_kda_spec "tests/test_kda_spec")

# Benchmark (not a CTest): Top-K of an MXFP8 LM head, direct against FP16 logits + local Top-K.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_lm_head_topk.cu")
  add_executable(bench_lm_head_topk tests/bench_lm_head_topk.cu)
  target_include_directories(bench_lm_head_topk PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_lm_head_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_lm_head_topk PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_lm_head_topk PRIVATE ${ONECAT_LIB} CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): MoE prefill NVFP4 vs FP8 vs cuBLAS, with --dump for byte-wise A/B.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_sm75_gap.cu")
  add_executable(bench_moe_sm75_gap tests/bench_moe_sm75_gap.cu)
  target_include_directories(bench_moe_sm75_gap PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_moe_sm75_gap PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_sm75_gap PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_sm75_gap PRIVATE ${ONECAT_LIB} CUDA::cudart CUDA::cublas pthread)
endif()

# Benchmark (not a CTest): skinny NVFP4 MoE decode (1 .. 512 rows) per call with distinct experts and DRAM-roof bytes.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_skinny_decode.cu")
  add_executable(bench_moe_skinny_decode tests/bench_moe_skinny_decode.cu)
  target_include_directories(bench_moe_skinny_decode PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_moe_skinny_decode PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_skinny_decode PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_SM_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_skinny_decode PRIVATE ${ONECAT_LIB} CUDA::cudart pthread)
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.0.1 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.0.1 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:${ONECAT_LIB}>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:${ONECAT_LIB}>" --strict
  DEPENDS ${ONECAT_LIB}
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
