find_package(GTest 1.18.0 EXACT CONFIG QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  set(BUILD_GMOCK OFF)
  set(INSTALL_GTEST OFF)
  if(MSVC)
    set(gtest_force_shared_crt ON)
  endif()
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
  if(TLRC_BUILD_ATEN_ADAPTER)
    # Test framework strings must use the same libstdc++ ABI as this Torch build.
    foreach(target gtest gtest_main)
      if(TARGET ${target})
        target_compile_options(${target} PRIVATE ${TLRC_ATEN_TORCH_FLAGS})
      endif()
    endforeach()
  endif()
endif()

include(GoogleTest)
option(TLRC_TESTS_REQUIRE_CUDA "Fail CUDA test execution if no GPU is available" OFF)

function(tlrc_register_tests target)
  set(cuda_args)
  if(TLRC_TESTS_REQUIRE_CUDA)
    list(APPEND cuda_args --require-cuda)
  endif()
  gtest_discover_tests(${target} TEST_FILTER "*Cpu.*"
    TEST_PREFIX "${target}." TEST_LIST ${target}_CPU_TESTS
    DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "cpu" TIMEOUT 120)
  gtest_discover_tests(${target} TEST_FILTER "*Cuda.*-*MultiGpuCuda.*"
    TEST_PREFIX "${target}." TEST_LIST ${target}_CUDA_TESTS
    EXTRA_ARGS ${cuda_args} DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "cuda" RESOURCE_LOCK tlrc_gpu TIMEOUT 120)
  gtest_discover_tests(${target} TEST_FILTER "*MultiGpuCuda.*"
    TEST_PREFIX "${target}." TEST_LIST ${target}_MULTI_GPU_TESTS
    EXTRA_ARGS ${cuda_args} DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "cuda;multi_gpu" RESOURCE_LOCK tlrc_gpu TIMEOUT 120)
endfunction()

add_executable(tlrc_split_merge_tests
  test_main.cpp test_scalar_split_merge.cpp test_cluster_split_merge.cpp)
target_link_libraries(tlrc_split_merge_tests PRIVATE tlrc::split_merge GTest::gtest)
tlrc_register_tests(tlrc_split_merge_tests)

add_executable(tlrc_core_tests test_main.cpp test_public_contract.cpp
  test_tensor_operations.cpp test_planner.cpp test_payload_allocation.cpp)
target_include_directories(tlrc_core_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_link_libraries(tlrc_core_tests PRIVATE tlrc::core GTest::gtest)
tlrc_register_tests(tlrc_core_tests)

if(TLRC_BUILD_ATEN_ADAPTER)
  add_executable(tlrc_aten_tests test_main.cpp test_scalar_aten.cpp test_aten_selection.cpp)
  target_link_libraries(tlrc_aten_tests PRIVATE tlrc::aten GTest::gtest)
  set(aten_args)
  if(TLRC_TESTS_REQUIRE_CUDA)
    list(APPEND aten_args --require-cuda)
  endif()
  gtest_discover_tests(tlrc_aten_tests TEST_PREFIX "tlrc_aten_tests."
    EXTRA_ARGS ${aten_args} DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "cuda;aten" RESOURCE_LOCK tlrc_gpu TIMEOUT 120)
endif()
