cmake_minimum_required(VERSION 3.24)
project(tensor_cucomp VERSION 0.1.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(STATUS "Building tensor_cucomp standalone.")
else()
  message(STATUS "Building tensor_cucomp as a subproject.")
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
  TENSOR_CUCOMP_CUDA_ARCHITECTURES
  ""
  CACHE STRING
  "CUDA architectures for tensor_cucomp targets. Leave empty to use the toolchain default."
)

find_package(CUDAToolkit REQUIRED)
find_package(nvcomp REQUIRED)

set(TENSOR_CUCOMP_PUBLIC_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(TENSOR_CUCOMP_PRIVATE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(
  TENSOR_CUCOMP_INSTALL_CMAKEDIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/tensor_cucomp"
  CACHE PATH
  "Install path for tensor_cucomp CMake package files."
)
option(
  TENSOR_CUCOMP_SKIP_INSTALL_RULES
  "Skip tensor_cucomp install/export rules (useful when embedding the project as a Python extension subproject)."
  OFF
)

function(tensor_cucomp_apply_cuda_target_defaults target_name)
  set_target_properties(
    ${target_name}
    PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  if(TENSOR_CUCOMP_CUDA_ARCHITECTURES)
    set_property(
      TARGET ${target_name}
      PROPERTY CUDA_ARCHITECTURES "${TENSOR_CUCOMP_CUDA_ARCHITECTURES}"
    )
  endif()
endfunction()

# ------------------------------------------------------------------------------
# CUDA split/merge primitive library
# ------------------------------------------------------------------------------

set(TENSOR_SPLIT_MERGE_CODEC_SOURCES
  src/split_merge/split_merge_codec.cu
  src/split_merge/split_merge_batched.cu
  src/split_merge/vectorized_io.cuh
)

add_library(tensor_split_merge_codec STATIC ${TENSOR_SPLIT_MERGE_CODEC_SOURCES})
add_library(tensor_cucomp::tensor_split_merge_codec ALIAS tensor_split_merge_codec)

set_target_properties(
  tensor_split_merge_codec
  PROPERTIES
    EXPORT_NAME tensor_split_merge_codec
)

target_include_directories(
  tensor_split_merge_codec
  PUBLIC
    $<BUILD_INTERFACE:${TENSOR_CUCOMP_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${TENSOR_CUCOMP_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  tensor_split_merge_codec
  PUBLIC
    CUDA::cudart
)

tensor_cucomp_apply_cuda_target_defaults(tensor_split_merge_codec)

# ------------------------------------------------------------------------------
# Core library
# ------------------------------------------------------------------------------

set(TENSOR_CUCOMP_CORE_SOURCES
  src/common/device_scalar.cu
  src/common/memory.cpp
  src/common/runtime_info.cpp
  src/common/workspace_pool.cpp
  src/nvcomp_codec/common/alloc_internal.cpp
  src/nvcomp_codec/common/backend.cpp
  src/nvcomp_codec/common/batched_api.cpp
  src/nvcomp_codec/common/batched_cleanup.cpp
  src/nvcomp_codec/common/batched_error.cpp
  src/nvcomp_codec/common/batched_options.cpp
  src/nvcomp_codec/common/batched_validation.cpp
  src/nvcomp_codec/batched/compress.cpp
  src/nvcomp_codec/batched/decompress.cpp
  src/nvcomp_codec/batched/pending.cpp
  src/nvcomp_codec/high_level/batch_output_compaction.cu
  src/nvcomp_codec/high_level/compress.cpp
  src/nvcomp_codec/high_level/decompress.cpp
  src/nvcomp_codec/high_level/scratch_tracker.cpp
  src/nvcomp_codec/high_level/session.cpp
  src/nvcomp_codec/low_level/bounds.cpp
  src/nvcomp_codec/low_level/compress.cpp
  src/nvcomp_codec/low_level/decompress.cpp
  src/nvcomp_codec/low_level/pack.cpp
  src/nvcomp_codec/low_level/packed_payload_assembly.cu
  src/nvcomp_codec/low_level/session.cpp
  src/top/tensor_view.cpp
  src/top/compress.cpp
  src/top/decompress.cpp
  src/top/execution/serial_compress.cpp
  src/top/execution/serial_decompress.cpp
  src/top/execution/single_stream_compress.cpp
  src/top/execution/single_stream_decompress.cpp
  src/top/execution/multi_stream.cpp
  src/top/execution/multi_stream_compress.cpp
  src/top/execution/multi_stream_decompress.cpp
  src/top/planner/split_compress_plan.cpp
  src/top/planner/batch_memory_planner.cpp
  src/top/planner/summary_metrics.cpp
  src/top/package/package.cpp
  src/top/package/meta_binary.cpp
  src/top/package/package_container.cpp
  src/top/package/package_loader.cpp
  src/top/package/staging_internal.cpp
  src/top/package/validation.cpp
)

add_library(tensor_cucomp_core STATIC ${TENSOR_CUCOMP_CORE_SOURCES})
add_library(tensor_cucomp::core ALIAS tensor_cucomp_core)
add_library(tensor_cucomp::tensor_cucomp ALIAS tensor_cucomp_core)

set_target_properties(
  tensor_cucomp_core
  PROPERTIES
    EXPORT_NAME tensor_cucomp
)

target_include_directories(
  tensor_cucomp_core
  PUBLIC
    $<BUILD_INTERFACE:${TENSOR_CUCOMP_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${TENSOR_CUCOMP_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  tensor_cucomp_core
  PUBLIC
    tensor_split_merge_codec
    CUDA::cudart
    nvcomp::nvcomp
)

tensor_cucomp_apply_cuda_target_defaults(tensor_cucomp_core)

if(NOT TENSOR_CUCOMP_SKIP_INSTALL_RULES)
  # ----------------------------------------------------------------------------
  # Installation and package export
  # ----------------------------------------------------------------------------

  install(
    TARGETS
      tensor_split_merge_codec
      tensor_cucomp_core
    EXPORT tensor_cucompTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(
    DIRECTORY "${TENSOR_CUCOMP_PUBLIC_INCLUDE_DIR}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tensor_cucompConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tensor_cucompConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tensor_cucompConfig.cmake"
    INSTALL_DESTINATION "${TENSOR_CUCOMP_INSTALL_CMAKEDIR}"
  )

  install(
    FILES
      "${CMAKE_CURRENT_BINARY_DIR}/tensor_cucompConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/tensor_cucompConfigVersion.cmake"
    DESTINATION "${TENSOR_CUCOMP_INSTALL_CMAKEDIR}"
  )

  install(
    EXPORT tensor_cucompTargets
    FILE tensor_cucompTargets.cmake
    NAMESPACE tensor_cucomp::
    DESTINATION "${TENSOR_CUCOMP_INSTALL_CMAKEDIR}"
  )
endif()
