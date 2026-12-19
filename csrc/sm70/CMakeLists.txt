# SPDX-License-Identifier: Apache-2.0
# 1Cat-vLLM 2.3.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Volta SM70 AOT target before project() initializes CUDA language flags.
# Fork: zusätzlich sm_75 (Turing). mma.m8n8k4 übersetzt ptxas auch für sm_75 (HMMA.884), Turing-eigene Kerne folgen je Bedarf.
set(CMAKE_CUDA_ARCHITECTURES "70;75" CACHE STRING "Target CUDA architectures (SM70 Volta + SM75 Turing)" FORCE)

project(onecat_sm70 VERSION 2.3.0 LANGUAGES CXX CUDA)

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

# L0 Runtime sources
set(ONECAT_RUNTIME_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/error.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abi_layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/device_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sm_partition.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vram_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pinned_ring.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/graph_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abort_coordinator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_trace.cpp"
)

# L1 Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cpp"
)

# L2 Capability-family AOT kernel sources. Kernels with an architecture
# suffix (`<op>_sm75.cu`) are built as their own object library for exactly that
# architecture; every other kernel is the generic Volta implementation and is
# built for all supported architectures (Turing runs it as HMMA.884).
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_KERNEL_SM75_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*_sm75.cu"
)
list(REMOVE_ITEM ONECAT_KERNEL_SRCS ${ONECAT_KERNEL_SM75_SRCS})

add_library(1cat_kernels_sm75 OBJECT ${ONECAT_KERNEL_SM75_SRCS})
set_target_properties(1cat_kernels_sm75 PROPERTIES
  CUDA_ARCHITECTURES "75"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(1cat_kernels_sm75 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(1cat_kernels_sm75 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_KERNEL_SRCS}
  $<TARGET_OBJECTS:1cat_kernels_sm75>
)

set_target_properties(1cat_sm70 PROPERTIES
  OUTPUT_NAME "1cat_sm70"
  CUDA_ARCHITECTURES "70;75"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(1cat_sm70
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(1cat_sm70 PRIVATE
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
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "70;75"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm70
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_mla_latent_int8 "tests/test_mla_latent_int8")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_moe_fp8_prefill "tests/test_moe_fp8_prefill")
onecat_add_test_if_exists(test_moe_nvfp4_prefill "tests/test_moe_nvfp4_prefill")
onecat_add_test_if_exists(test_moe_nvfp4_s6_scales "tests/test_moe_nvfp4_s6_scales")
onecat_add_test_if_exists(test_moe_nvfp4_s6_prepack "tests/test_moe_nvfp4_s6_prepack")
onecat_add_test_if_exists(test_moe_nvfp4_s6_frag75 "tests/test_moe_nvfp4_s6_frag75")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_vision_attn_tc "tests/test_vision_attn_tc")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_glm_kv_int8 "tests/test_glm_kv_int8")
onecat_add_test_if_exists(test_kda_chunk "tests/test_kda_chunk")
onecat_add_test_if_exists(test_gemm_head_batched_skinny "tests/test_gemm_head_batched_skinny")
onecat_add_test_if_exists(test_fp8_dense_decode "tests/test_fp8_dense_decode")
onecat_add_test_if_exists(test_aux_capture "tests/test_aux_capture")
onecat_add_test_if_exists(test_lm_head_fp8_topk "tests/test_lm_head_fp8_topk")
onecat_add_test_if_exists(test_kda_spec "tests/test_kda_spec")
onecat_add_test_if_exists(test_dflash2_concurrency "tests/test_dflash2_concurrency")

# Benchmark (not a CTest): sm75 MoE prefill NVFP4 vs FP8 vs cuBLAS, with --dump for byte-wise A/B.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_sm75_gap.cu")
  add_executable(bench_moe_sm75_gap tests/bench_moe_sm75_gap.cu)
  target_include_directories(bench_moe_sm75_gap PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_moe_sm75_gap PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_sm75_gap PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_sm75_gap PRIVATE 1cat_sm70 CUDA::cudart CUDA::cublas pthread)
endif()

# Benchmark (not a CTest): draft-head Top-K over a real FP8 LM head, time and coverage per path.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_lm_head_topk.cu")
  add_executable(bench_lm_head_topk tests/bench_lm_head_topk.cu)
  target_include_directories(bench_lm_head_topk PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_lm_head_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_lm_head_topk PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_lm_head_topk PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_mla_latent_tc.cu")
  add_executable(bench_mla_latent_tc tests/bench_mla_latent_tc.cu)
  target_include_directories(bench_mla_latent_tc PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_mla_latent_tc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_mla_latent_tc PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_mla_latent_tc PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): block-scaled FP8 decode GEMM on tensor cores against the former CUDA-core GEMV, the FP8-QPN8 path and the memory floor.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_fp8_dense_decode.cu")
  add_executable(bench_fp8_dense_decode tests/bench_fp8_dense_decode.cu)
  target_include_directories(bench_fp8_dense_decode PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_fp8_dense_decode PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_fp8_dense_decode PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_fp8_dense_decode PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): Turing m16n8k8 against the Volta m8n8k4 kernel of the INT8-QPN8 drafter GEMMs, error table + timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_int8_qpn8_gen_k_sm75.cu")
  add_executable(bench_int8_qpn8_gen_k_sm75 tests/bench_int8_qpn8_gen_k_sm75.cu)
  target_include_directories(bench_int8_qpn8_gen_k_sm75 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_int8_qpn8_gen_k_sm75 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_int8_qpn8_gen_k_sm75 PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_int8_qpn8_gen_k_sm75 PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): Turing m16n8k8 against the Volta m8n8k4 grouped-GQA decode attention, error table + timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_paged_gqa_decode_sm75.cu")
  add_executable(bench_paged_gqa_decode_sm75 tests/bench_paged_gqa_decode_sm75.cu)
  target_include_directories(bench_paged_gqa_decode_sm75 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_paged_gqa_decode_sm75 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_paged_gqa_decode_sm75 PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_paged_gqa_decode_sm75 PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): Turing m16n8k8 against the Volta m8n8k4 DFlash2 paged GQA M=8 attention (h1 and g4 kernels), error table + timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_dflash2_paged_gqa_sm75.cu")
  add_executable(bench_dflash2_paged_gqa_sm75 tests/bench_dflash2_paged_gqa_sm75.cu)
  target_include_directories(bench_dflash2_paged_gqa_sm75 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_dflash2_paged_gqa_sm75 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_dflash2_paged_gqa_sm75 PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_dflash2_paged_gqa_sm75 PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): Turing m16n8k8 against the Volta m8n8k4 tiled dense INT8-QPN8 GEMM (M = 17..512), error table + timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_int8_qpn8_tiled_sm75.cu")
  add_executable(bench_int8_qpn8_tiled_sm75 tests/bench_int8_qpn8_tiled_sm75.cu)
  target_include_directories(bench_int8_qpn8_tiled_sm75 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_int8_qpn8_tiled_sm75 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_int8_qpn8_tiled_sm75 PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_int8_qpn8_tiled_sm75 PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): DFlash2 SwiGLU of this tree against the previous one-CTA-per-row kernel, bit comparison + timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_dflash2_silu_mul.cu")
  add_executable(bench_dflash2_silu_mul tests/bench_dflash2_silu_mul.cu)
  target_include_directories(bench_dflash2_silu_mul PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_dflash2_silu_mul PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_dflash2_silu_mul PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_dflash2_silu_mul PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark and CTests: the fused small kernels of the GLM verify round against the kernel sequences they replace; bit comparison, negative control, timing.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_glm_fuse.cu")
  add_executable(bench_glm_fuse tests/bench_glm_fuse.cu)
  target_include_directories(bench_glm_fuse PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_glm_fuse PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_glm_fuse PROPERTIES
    CUDA_ARCHITECTURES "70;75" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_glm_fuse PRIVATE 1cat_sm70 CUDA::cudart pthread dl)
  add_test(NAME bench_glm_fuse_check COMMAND bench_glm_fuse 0 check)
  add_test(NAME bench_glm_fuse_negctl COMMAND bench_glm_fuse 0 negctl)
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1Cat 2.3.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1Cat 2.3.0 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
