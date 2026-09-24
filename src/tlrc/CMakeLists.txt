cmake_minimum_required(VERSION 3.24)
project(tlrc VERSION 0.3.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(STATUS "Building tlrc standalone.")
else()
  message(STATUS "Building tlrc as a subproject.")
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
  TLRC_CUDA_ARCHITECTURES
  ""
  CACHE STRING
  "CUDA architectures for tlrc targets. Leave empty to use the toolchain default."
)

find_package(CUDAToolkit REQUIRED)
find_package(nvcomp 5.3.0.16 EXACT CONFIG REQUIRED)

set(TLRC_PUBLIC_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(TLRC_PRIVATE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(
  TLRC_INSTALL_CMAKEDIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/tlrc"
  CACHE PATH
  "Install path for tlrc CMake package files."
)
option(
  TLRC_SKIP_INSTALL_RULES
  "Skip tlrc install/export rules (useful when embedding the project as a Python extension subproject)."
  OFF
)

function(tlrc_apply_cuda_target_defaults target_name)
  set_target_properties(
    ${target_name}
    PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  if(TLRC_CUDA_ARCHITECTURES)
    set_property(
      TARGET ${target_name}
      PROPERTY CUDA_ARCHITECTURES "${TLRC_CUDA_ARCHITECTURES}"
    )
  endif()
endfunction()

# ------------------------------------------------------------------------------
# CUDA split/merge primitive library
# ------------------------------------------------------------------------------

set(TLRC_SPLIT_MERGE_SOURCES
  src/split_merge/split_merge_codec.cu
  src/split_merge/split_merge_batched.cu
  src/split_merge/vectorized_io.cuh
  src/split_merge/cluster_packing.cuh
)

add_library(tlrc_split_merge STATIC ${TLRC_SPLIT_MERGE_SOURCES})
add_library(tlrc::split_merge ALIAS tlrc_split_merge)

set_target_properties(
  tlrc_split_merge
  PROPERTIES
    EXPORT_NAME split_merge
)

target_include_directories(
  tlrc_split_merge
  PUBLIC
    $<BUILD_INTERFACE:${TLRC_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${TLRC_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  tlrc_split_merge
  PUBLIC
    CUDA::cudart
)

tlrc_apply_cuda_target_defaults(tlrc_split_merge)

# ------------------------------------------------------------------------------
# Core library
# ------------------------------------------------------------------------------

set(TLRC_CORE_SOURCES
  src/common/memory.cpp
  src/common/host_memory.cpp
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

add_library(tlrc_core STATIC ${TLRC_CORE_SOURCES})
add_library(tlrc::core ALIAS tlrc_core)

set_target_properties(
  tlrc_core
  PROPERTIES
    EXPORT_NAME core
)

target_include_directories(
  tlrc_core
  PUBLIC
    $<BUILD_INTERFACE:${TLRC_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${TLRC_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  tlrc_core
  PUBLIC
    tlrc_split_merge
    CUDA::cudart
    nvcomp::nvcomp
)

tlrc_apply_cuda_target_defaults(tlrc_core)

option(TLRC_BUILD_ATEN_ADAPTER "Build the optional compiled LibTorch adapter" OFF)
if(TLRC_BUILD_ATEN_ADAPTER)
  find_package(Torch REQUIRED)
  set(TLRC_ATEN_SOURCES src/aten/aten.cpp)
  add_library(tlrc_aten STATIC ${TLRC_ATEN_SOURCES})
  add_library(tlrc::aten ALIAS tlrc_aten)
  set_target_properties(tlrc_aten PROPERTIES EXPORT_NAME aten)
  target_include_directories(tlrc_aten
    PUBLIC
      $<BUILD_INTERFACE:${TLRC_PUBLIC_INCLUDE_DIR}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}"
  )
  target_link_libraries(tlrc_aten PUBLIC tlrc::core ${TORCH_LIBRARIES})
  separate_arguments(TLRC_ATEN_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  # All public C++ value types crossing these libraries must share Torch's ABI.
  foreach(target tlrc_aten tlrc_core tlrc_split_merge)
    target_compile_options(${target} PUBLIC ${TLRC_ATEN_TORCH_FLAGS})
  endforeach()
endif()

if(NOT TLRC_SKIP_INSTALL_RULES)
  # ----------------------------------------------------------------------------
  # Installation and package export
  # ----------------------------------------------------------------------------

  install(
    TARGETS
      tlrc_split_merge
      tlrc_core
    EXPORT tlrcTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(
    DIRECTORY "${TLRC_PUBLIC_INCLUDE_DIR}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )
  if(TLRC_BUILD_ATEN_ADAPTER)
    install(TARGETS tlrc_aten EXPORT tlrcAtenTargets
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(EXPORT tlrcAtenTargets FILE tlrcAtenTargets.cmake
      NAMESPACE tlrc:: DESTINATION "${TLRC_INSTALL_CMAKEDIR}")
  endif()

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tlrcConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tlrcConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tlrcConfig.cmake"
    INSTALL_DESTINATION "${TLRC_INSTALL_CMAKEDIR}"
  )

  install(
    FILES
      "${CMAKE_CURRENT_BINARY_DIR}/tlrcConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/tlrcConfigVersion.cmake"
    DESTINATION "${TLRC_INSTALL_CMAKEDIR}"
  )

  install(
    EXPORT tlrcTargets
    FILE tlrcTargets.cmake
    NAMESPACE tlrc::
    DESTINATION "${TLRC_INSTALL_CMAKEDIR}"
  )
endif()

option(TLRC_BUILD_CORE_TESTS "Build focused internal execution-plan acceptance checks" OFF)
if(TLRC_BUILD_CORE_TESTS)
  add_executable(tlrc_codec_control_buffers_test tests/test_codec_control_buffers.cpp)
  target_include_directories(tlrc_codec_control_buffers_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_codec_control_buffers_test PRIVATE tlrc::core)
  add_executable(tlrc_codec_preflight_test tests/test_codec_preflight.cpp)
  target_include_directories(tlrc_codec_preflight_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_codec_preflight_test PRIVATE tlrc::core)
  foreach(codec_name ANS Bitcomp Cascaded Deflate Gdeflate LZ4 Snappy Zstd)
    target_link_options(tlrc_codec_preflight_test PRIVATE
      "-Wl,--wrap=nvcompBatched${codec_name}DecompressGetTempSizeSync"
      "-Wl,--wrap=nvcompBatched${codec_name}DecompressAsync")
  endforeach()
  add_executable(tlrc_segmented_output_test tests/test_segmented_output.cpp)
  target_include_directories(tlrc_segmented_output_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_segmented_output_test PRIVATE tlrc::core)
  target_link_options(tlrc_segmented_output_test PRIVATE "-Wl,--wrap=cudaMemcpyAsync")
  add_executable(tlrc_option_domains_test tests/test_option_domains.cpp)
  target_include_directories(tlrc_option_domains_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_option_domains_test PRIVATE tlrc::core)
  add_executable(tlrc_input_prefetch_test tests/test_input_prefetch.cpp)
  target_include_directories(tlrc_input_prefetch_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_input_prefetch_test PRIVATE tlrc::core)
  target_link_options(tlrc_input_prefetch_test PRIVATE "-Wl,--wrap=cudaMallocHost")
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Controlled CUDA allocation failure test requires Linux linker wrapping")
  endif()
  add_executable(tlrc_memory_planning_test tests/test_memory_planning.cpp)
  target_include_directories(tlrc_memory_planning_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_memory_planning_test PRIVATE tlrc::core)
  target_link_options(tlrc_memory_planning_test PRIVATE "-Wl,--wrap=cudaMemGetInfo"
    "-Wl,--wrap=cudaMalloc" "-Wl,--wrap=cudaMallocAsync"
    "-Wl,--wrap=cudaStreamSynchronize" "-Wl,--wrap=cudaEventCreateWithFlags")
  add_executable(tlrc_scalar_split_test tests/test_scalar_split_merge.cpp)
  target_link_libraries(tlrc_scalar_split_test PRIVATE tlrc::split_merge)
  add_executable(tlrc_execution_plan_test tests/test_execution_plan.cpp)
  target_include_directories(tlrc_execution_plan_test PRIVATE "${TLRC_PRIVATE_INCLUDE_DIR}")
  target_link_libraries(tlrc_execution_plan_test PRIVATE tlrc::core)
  target_link_options(tlrc_execution_plan_test PRIVATE "-Wl,--wrap=cudaMallocAsync" "-Wl,--wrap=cudaEventSynchronize"
    "-Wl,--wrap=cudaStreamSynchronize")
endif()
