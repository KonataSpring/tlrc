cmake_minimum_required(VERSION 3.24)
project(bftc VERSION 0.2.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(STATUS "Building bftc standalone.")
else()
  message(STATUS "Building bftc as a subproject.")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(
  BFTC_CUDA_ARCHITECTURES
  ""
  CACHE STRING
  "CUDA architectures for bftc targets. Leave empty to use the toolchain default."
)

find_package(CUDAToolkit REQUIRED)
find_package(nvcomp 5.3.0.16 EXACT CONFIG REQUIRED)

set(BFTC_PUBLIC_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(BFTC_PRIVATE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(
  BFTC_INSTALL_CMAKEDIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/bftc"
  CACHE PATH
  "Install path for bftc CMake package files."
)
option(
  BFTC_SKIP_INSTALL_RULES
  "Skip bftc install/export rules (useful when embedding the project as a Python extension subproject)."
  OFF
)

function(bftc_apply_cuda_target_defaults target_name)
  set_target_properties(
    ${target_name}
    PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  if(BFTC_CUDA_ARCHITECTURES)
    set_property(
      TARGET ${target_name}
      PROPERTY CUDA_ARCHITECTURES "${BFTC_CUDA_ARCHITECTURES}"
    )
  endif()
endfunction()

# ------------------------------------------------------------------------------
# CUDA split/merge primitive library
# ------------------------------------------------------------------------------

set(BFTC_SPLIT_MERGE_SOURCES
  src/split_merge/split_merge_codec.cu
  src/split_merge/split_merge_batched.cu
  src/split_merge/vectorized_io.cuh
  src/split_merge/cluster_packing.cuh
)

add_library(bftc_split_merge STATIC ${BFTC_SPLIT_MERGE_SOURCES})
add_library(bftc::split_merge ALIAS bftc_split_merge)

set_target_properties(
  bftc_split_merge
  PROPERTIES
    EXPORT_NAME split_merge
)

target_include_directories(
  bftc_split_merge
  PUBLIC
    $<BUILD_INTERFACE:${BFTC_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${BFTC_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  bftc_split_merge
  PUBLIC
    CUDA::cudart
)

bftc_apply_cuda_target_defaults(bftc_split_merge)

# ------------------------------------------------------------------------------
# Core library
# ------------------------------------------------------------------------------

set(BFTC_CORE_SOURCES
  src/common/memory.cpp
  src/common/host_memory.cpp
  src/common/runtime_info.cpp
  src/common/workspace_pool.cpp
  src/nvcomp_codec/common/alloc_internal.cpp
  src/nvcomp_codec/common/codec_validation.cpp
  src/nvcomp_codec/common/diagnostics.cpp
  src/nvcomp_codec/common/backend.cpp
  src/nvcomp_codec/common/batched_api.cpp
  src/nvcomp_codec/common/batched_cleanup.cpp
  src/nvcomp_codec/common/batched_error.cpp
  src/nvcomp_codec/common/batched_options.cpp
  src/nvcomp_codec/common/batched_validation.cpp
  src/nvcomp_codec/batched/compress.cpp
  src/nvcomp_codec/batched/decompress.cpp
  src/nvcomp_codec/batched/pending.cpp
  src/nvcomp_codec/batched/single_buffer.cpp
  src/nvcomp_codec/batched/output_compaction.cu
  src/nvcomp_codec/low_level/bounds.cpp
  src/nvcomp_codec/low_level/capabilities.cpp
  src/nvcomp_codec/low_level/compress.cpp
  src/nvcomp_codec/low_level/decompress.cpp
  src/nvcomp_codec/low_level/pack.cpp
  src/nvcomp_codec/low_level/packed_payload_assembly.cu
  src/nvcomp_codec/low_level/session.cpp
  src/nvcomp_codec/low_level/control_buffers.cpp
  src/top/tensor_view.cpp
  src/top/selection.cpp
  src/top/request_validation.cpp
  src/top/execution/memory_budget.cpp
  src/top/execution/input_prefetch.cpp
  src/top/execution/pinned_windows.cpp
  src/top/execution/executor.cpp
  src/top/execution/output_staging.cpp
  src/top/execution/copy_only.cpp
  src/top/planner/execution_plan.cpp
  src/top/planner/input_staging_layout.cpp
  src/top/planner/split_compress_plan.cpp
  src/top/planner/decompress_plan.cpp
  src/top/planner/batch_memory_planner.cpp
  src/top/planner/summary_metrics.cpp
  src/top/package/package.cpp
  src/top/package/buffers.cpp
  src/top/package/meta_binary.cpp
  src/top/package/package_container.cpp
  src/top/package/package_loader.cpp
  src/top/package/validation.cpp
  src/top/package/segments.cpp
)

add_library(bftc_core STATIC ${BFTC_CORE_SOURCES})
add_library(bftc::core ALIAS bftc_core)

set_target_properties(
  bftc_core
  PROPERTIES
    EXPORT_NAME core
)

target_include_directories(
  bftc_core
  PUBLIC
    $<BUILD_INTERFACE:${BFTC_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${BFTC_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  bftc_core
  PUBLIC
    bftc_split_merge
    CUDA::cudart
    nvcomp::nvcomp
)

bftc_apply_cuda_target_defaults(bftc_core)

if(NOT BFTC_SKIP_INSTALL_RULES)
  # ----------------------------------------------------------------------------
  # Installation and package export
  # ----------------------------------------------------------------------------

  install(
    TARGETS
      bftc_split_merge
      bftc_core
    EXPORT bftcTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(
    DIRECTORY "${BFTC_PUBLIC_INCLUDE_DIR}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/bftcConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bftcConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/bftcConfig.cmake"
    INSTALL_DESTINATION "${BFTC_INSTALL_CMAKEDIR}"
  )

  install(
    FILES
      "${CMAKE_CURRENT_BINARY_DIR}/bftcConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/bftcConfigVersion.cmake"
    DESTINATION "${BFTC_INSTALL_CMAKEDIR}"
  )

  install(
    EXPORT bftcTargets
    FILE bftcTargets.cmake
    NAMESPACE bftc::
    DESTINATION "${BFTC_INSTALL_CMAKEDIR}"
  )
endif()

option(BFTC_BUILD_CORE_TESTS "Build focused internal execution-plan acceptance checks" OFF)
if(BFTC_BUILD_CORE_TESTS)
  add_executable(bftc_codec_control_buffers_test tests/test_codec_control_buffers.cpp)
  target_include_directories(bftc_codec_control_buffers_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_codec_control_buffers_test PRIVATE bftc::core)
  add_executable(bftc_codec_preflight_test tests/test_codec_preflight.cpp)
  target_include_directories(bftc_codec_preflight_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_codec_preflight_test PRIVATE bftc::core)
  foreach(codec_name ANS Bitcomp Cascaded Deflate Gdeflate LZ4 Snappy Zstd)
    target_link_options(bftc_codec_preflight_test PRIVATE
      "-Wl,--wrap=nvcompBatched${codec_name}DecompressGetTempSizeSync"
      "-Wl,--wrap=nvcompBatched${codec_name}DecompressAsync")
  endforeach()
  add_executable(bftc_segmented_output_test tests/test_segmented_output.cpp)
  target_include_directories(bftc_segmented_output_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_segmented_output_test PRIVATE bftc::core)
  target_link_options(bftc_segmented_output_test PRIVATE "-Wl,--wrap=cudaMemcpyAsync")
  add_executable(bftc_option_domains_test tests/test_option_domains.cpp)
  target_include_directories(bftc_option_domains_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_option_domains_test PRIVATE bftc::core)
  add_executable(bftc_input_prefetch_test tests/test_input_prefetch.cpp)
  target_include_directories(bftc_input_prefetch_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_input_prefetch_test PRIVATE bftc::core)
  target_link_options(bftc_input_prefetch_test PRIVATE "-Wl,--wrap=cudaMallocHost")
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Controlled CUDA allocation failure test requires Linux linker wrapping")
  endif()
  add_executable(bftc_memory_planning_test tests/test_memory_planning.cpp)
  target_include_directories(bftc_memory_planning_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_memory_planning_test PRIVATE bftc::core)
  target_link_options(bftc_memory_planning_test PRIVATE "-Wl,--wrap=cudaMemGetInfo"
    "-Wl,--wrap=cudaMalloc" "-Wl,--wrap=cudaMallocAsync"
    "-Wl,--wrap=cudaStreamSynchronize" "-Wl,--wrap=cudaEventCreateWithFlags")
  add_executable(bftc_scalar_split_test tests/test_scalar_split_merge.cpp)
  target_link_libraries(bftc_scalar_split_test PRIVATE bftc::split_merge)
  add_executable(bftc_execution_plan_test tests/test_execution_plan.cpp)
  target_include_directories(bftc_execution_plan_test PRIVATE "${BFTC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(bftc_execution_plan_test PRIVATE bftc::core)
  target_link_options(bftc_execution_plan_test PRIVATE "-Wl,--wrap=cudaMallocAsync" "-Wl,--wrap=cudaEventSynchronize"
    "-Wl,--wrap=cudaStreamSynchronize")
endif()
