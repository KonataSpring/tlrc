cmake_minimum_required(VERSION 3.24)
project(tensor_nvcomp_python LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PYBIND11_FINDPYTHON ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  RESULT_VARIABLE PYBIND11_IMPORT_RESULT
  ERROR_VARIABLE PYBIND11_IMPORT_ERROR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT PYBIND11_IMPORT_RESULT EQUAL 0)
  message(
    FATAL_ERROR
    "pybind11 must be preinstalled in the active Python environment before building tensor_nvcomp. "
    "Install dependencies first, then run: pip install --no-build-isolation --no-deps . "
    "Original error: ${PYBIND11_IMPORT_ERROR}"
  )
endif()
if(PYBIND11_CMAKE_DIR)
  list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
  RESULT_VARIABLE TORCH_IMPORT_RESULT
  ERROR_VARIABLE TORCH_IMPORT_ERROR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT TORCH_IMPORT_RESULT EQUAL 0)
  message(
    FATAL_ERROR
    "PyTorch must be preinstalled in the active Python environment before building tensor_nvcomp. "
    "Install the exact torch build you want first, then run: pip install --no-build-isolation --no-deps . "
    "Original error: ${TORCH_IMPORT_ERROR}"
  )
endif()
if(TORCH_CMAKE_PREFIX_PATH)
  list(PREPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")
endif()

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, torch; print((pathlib.Path(torch.__file__).resolve().parent / 'lib').as_posix())"
  OUTPUT_VARIABLE TORCH_PYTHON_LIB_DIR
  RESULT_VARIABLE TORCH_LIBDIR_RESULT
  ERROR_VARIABLE TORCH_LIBDIR_ERROR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT TORCH_LIBDIR_RESULT EQUAL 0)
  message(
    FATAL_ERROR
    "Failed to resolve PyTorch runtime library directory from the active Python environment. "
    "Original error: ${TORCH_LIBDIR_ERROR}"
  )
endif()

find_package(pybind11 CONFIG REQUIRED)
find_package(Torch REQUIRED)

set(TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY "")
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, torch; libdir = pathlib.Path(torch.__file__).resolve().parent / 'lib'; cands = sorted(libdir.glob('libtorch_python.so*')); print(cands[0].as_posix() if cands else '')"
  OUTPUT_VARIABLE TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY
  RESULT_VARIABLE TORCH_PYTHON_LIB_RESULT
  ERROR_VARIABLE TORCH_PYTHON_LIB_ERROR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT TORCH_PYTHON_LIB_RESULT EQUAL 0)
  message(
    WARNING
    "Failed to probe libtorch_python path from the active PyTorch installation. "
    "Falling back to runtime loading through torch._C with RTLD_GLOBAL. "
    "Original error: ${TORCH_PYTHON_LIB_ERROR}"
  )
  set(TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY "")
endif()

if(NOT TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY)
  message(
    WARNING
    "libtorch_python was not found as a standalone shared library in the active PyTorch installation. "
    "The extension will fall back to runtime loading through torch._C with RTLD_GLOBAL."
  )
endif()

set(TENSOR_NVCOMP_SKIP_INSTALL_RULES ON CACHE BOOL "" FORCE)
add_subdirectory(
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_BINARY_DIR}/tensor_nvcomp_core_build"
  EXCLUDE_FROM_ALL
)

pybind11_add_module(
  _C
  MODULE
    csrc/binding/common.cpp
    csrc/binding/enums.cpp
    csrc/binding/io.cpp
    csrc/binding/ops.cpp
    csrc/binding/options.cpp
    csrc/binding/package.cpp
    csrc/binding/reports.cpp
    csrc/binding/tensor_bridge.cpp
    csrc/module.cpp
)

separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(_C PRIVATE ${TORCH_CXX_FLAGS_LIST})

target_link_libraries(
  _C
  PRIVATE
    tensor_nvcomp::tensor_nvcomp
    ${TORCH_LIBRARIES}
)
if(TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY)
  target_link_libraries(
    _C
    PRIVATE
      "${TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY}"
  )
endif()

target_include_directories(
  _C
  PRIVATE
    ${TORCH_INCLUDE_DIRS}
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)

set(_TENSOR_NVCOMP_PYTHON_RPATHS "")
if(TORCH_PYTHON_LIB_DIR)
  list(APPEND _TENSOR_NVCOMP_PYTHON_RPATHS "${TORCH_PYTHON_LIB_DIR}")
endif()
foreach(_torch_lib IN LISTS TORCH_LIBRARIES)
  if(IS_ABSOLUTE "${_torch_lib}")
    get_filename_component(_torch_lib_dir "${_torch_lib}" DIRECTORY)
    list(APPEND _TENSOR_NVCOMP_PYTHON_RPATHS "${_torch_lib_dir}")
  endif()
endforeach()
if(TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY)
  get_filename_component(_torch_python_lib_dir "${TENSOR_NVCOMP_LIBTORCH_PYTHON_LIBRARY}" DIRECTORY)
  list(APPEND _TENSOR_NVCOMP_PYTHON_RPATHS "${_torch_python_lib_dir}")
endif()
list(REMOVE_DUPLICATES _TENSOR_NVCOMP_PYTHON_RPATHS)

set_target_properties(
  _C
  PROPERTIES
    OUTPUT_NAME "_C"
    BUILD_RPATH "${_TENSOR_NVCOMP_PYTHON_RPATHS}"
    INSTALL_RPATH "${_TENSOR_NVCOMP_PYTHON_RPATHS}"
    INSTALL_RPATH_USE_LINK_PATH ON
)

install(
  TARGETS _C
  LIBRARY DESTINATION tensor_nvcomp
  RUNTIME DESTINATION tensor_nvcomp
)

