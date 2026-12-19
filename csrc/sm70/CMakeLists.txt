# SPDX-License-Identifier: Apache-2.0
# 1CatRT 2.0.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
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

project(onecat_sm70 VERSION 2.0.0 LANGUAGES CXX CUDA)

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

# L2 Capability-family AOT kernel sources. Kernels with an architecture suffix
# (`<op>_sm75.cu`) are the native implementations of that architecture: they are built only
# into the library of that architecture, as their own object library. Every other kernel is
# the generic Volta implementation; the sm_75 library compiles it for sm_75 (ptxas translates
# mma.m8n8k4 to HMMA.884).
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_KERNEL_SM75_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*_sm75.cu"
)
if(ONECAT_KERNEL_SM75_SRCS)
  list(REMOVE_ITEM ONECAT_KERNEL_SRCS ${ONECAT_KERNEL_SM75_SRCS})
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
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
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
  ${ONECAT_KERNEL_SRCS}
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
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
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
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_moe_fp8_prefill "tests/test_moe_fp8_prefill")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary" FORCE)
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
