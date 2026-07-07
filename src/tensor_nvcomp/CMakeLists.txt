cmake_minimum_required(VERSION 3.24)
project(tensor_nvcomp VERSION 0.1.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(STATUS "Building tensor_nvcomp standalone.")
else()
  message(STATUS "Building tensor_nvcomp as a subproject.")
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
  TENSOR_NVCOMP_CUDA_ARCHITECTURES
  ""
  CACHE STRING
  "CUDA architectures for tensor_nvcomp targets. Leave empty to use the toolchain default."
)

find_package(CUDAToolkit REQUIRED)
find_package(nvcomp REQUIRED)

set(TENSOR_NVCOMP_PUBLIC_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(TENSOR_NVCOMP_PRIVATE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(
  TENSOR_NVCOMP_INSTALL_CMAKEDIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/tensor_nvcomp"
  CACHE PATH
  "Install path for tensor_nvcomp CMake package files."
)
option(
  TENSOR_NVCOMP_SKIP_INSTALL_RULES
  "Skip tensor_nvcomp install/export rules (useful when embedding the project as a Python extension subproject)."
  OFF
)

function(tensor_nvcomp_apply_cuda_target_defaults target_name)
  set_target_properties(
    ${target_name}
    PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )

  if(TENSOR_NVCOMP_CUDA_ARCHITECTURES)
    set_property(
      TARGET ${target_name}
      PROPERTY CUDA_ARCHITECTURES "${TENSOR_NVCOMP_CUDA_ARCHITECTURES}"
    )
  endif()
endfunction()

# ------------------------------------------------------------------------------
# CUDA split/merge primitive library
# ------------------------------------------------------------------------------

set(TENSOR_SPLIT_MERGE_CODEC_SOURCES
  src/split_merge/split_merge_codec.cu
  src/split_merge/split_merge_batched.cu
)

add_library(tensor_split_merge_codec STATIC ${TENSOR_SPLIT_MERGE_CODEC_SOURCES})
add_library(tensor_nvcomp::tensor_split_merge_codec ALIAS tensor_split_merge_codec)

set_target_properties(
  tensor_split_merge_codec
  PROPERTIES
    EXPORT_NAME tensor_split_merge_codec
)

target_include_directories(
  tensor_split_merge_codec
  PUBLIC
    $<BUILD_INTERFACE:${TENSOR_NVCOMP_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(
  tensor_split_merge_codec
  PUBLIC
    CUDA::cudart
)

tensor_nvcomp_apply_cuda_target_defaults(tensor_split_merge_codec)

# ------------------------------------------------------------------------------
# Core library
# ------------------------------------------------------------------------------

set(TENSOR_NVCOMP_CORE_SOURCES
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
  src/top/package/package_loader.cpp
  src/top/package/staging_internal.cpp
  src/top/package/validation.cpp
)

add_library(tensor_nvcomp_core STATIC ${TENSOR_NVCOMP_CORE_SOURCES})
add_library(tensor_nvcomp::core ALIAS tensor_nvcomp_core)
add_library(tensor_nvcomp::tensor_nvcomp ALIAS tensor_nvcomp_core)

set_target_properties(
  tensor_nvcomp_core
  PROPERTIES
    EXPORT_NAME tensor_nvcomp
)

target_include_directories(
  tensor_nvcomp_core
  PUBLIC
    $<BUILD_INTERFACE:${TENSOR_NVCOMP_PUBLIC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${TENSOR_NVCOMP_PRIVATE_INCLUDE_DIR}>
)

target_link_libraries(
  tensor_nvcomp_core
  PUBLIC
    tensor_split_merge_codec
    CUDA::cudart
    nvcomp::nvcomp
)

tensor_nvcomp_apply_cuda_target_defaults(tensor_nvcomp_core)

if(NOT TENSOR_NVCOMP_SKIP_INSTALL_RULES)
  # ----------------------------------------------------------------------------
  # Installation and package export
  # ----------------------------------------------------------------------------

  install(
    TARGETS
      tensor_split_merge_codec
      tensor_nvcomp_core
    EXPORT tensor_nvcompTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(
    DIRECTORY "${TENSOR_NVCOMP_PUBLIC_INCLUDE_DIR}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tensor_nvcompConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tensor_nvcompConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tensor_nvcompConfig.cmake"
    INSTALL_DESTINATION "${TENSOR_NVCOMP_INSTALL_CMAKEDIR}"
  )

  install(
    FILES
      "${CMAKE_CURRENT_BINARY_DIR}/tensor_nvcompConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/tensor_nvcompConfigVersion.cmake"
    DESTINATION "${TENSOR_NVCOMP_INSTALL_CMAKEDIR}"
  )

  install(
    EXPORT tensor_nvcompTargets
    FILE tensor_nvcompTargets.cmake
    NAMESPACE tensor_nvcomp::
    DESTINATION "${TENSOR_NVCOMP_INSTALL_CMAKEDIR}"
  )
endif()
