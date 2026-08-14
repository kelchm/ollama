cmake_minimum_required(VERSION 3.24)

project(OllamaET CXX)

include(GNUInstallDirs)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    set(CMAKE_BUILD_RPATH "@loader_path")
    set(CMAKE_INSTALL_RPATH "@loader_path")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
elseif(NOT WIN32)
    set(CMAKE_BUILD_RPATH "$ORIGIN")
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
endif()

if(NOT DEFINED OLLAMA_SOURCE_DIR OR "${OLLAMA_SOURCE_DIR}" STREQUAL "")
    get_filename_component(OLLAMA_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
endif()
get_filename_component(OLLAMA_SOURCE_DIR "${OLLAMA_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")

set(OLLAMA_LIB_DIR "lib/ollama" CACHE STRING "Install destination for Ollama runtime payloads")
set(OLLAMA_INSTALL_DIR ${OLLAMA_LIB_DIR})

if(NOT DEFINED EXECUTORCH_SOURCE_DIR OR "${EXECUTORCH_SOURCE_DIR}" STREQUAL "")
    message(FATAL_ERROR "EXECUTORCH_SOURCE_DIR is required")
endif()
get_filename_component(EXECUTORCH_SOURCE_DIR "${EXECUTORCH_SOURCE_DIR}" ABSOLUTE)

if(NOT EXISTS "${EXECUTORCH_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "ExecuTorch source not found at ${EXECUTORCH_SOURCE_DIR}")
endif()

find_program(PYTHON_EXECUTABLE NAMES python3 python)
if(NOT PYTHON_EXECUTABLE)
    message(FATAL_ERROR "python3 is required to configure ExecuTorch")
endif()
set(PYTHON_EXECUTABLE "${PYTHON_EXECUTABLE}" CACHE FILEPATH "Python used by ExecuTorch")

set(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_MODULE ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_TENSOR ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_LLM ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_XNNPACK ON CACHE BOOL "" FORCE)
# Official Llama .pte files use custom SDPA / RoPE kernels from this set.
set(EXECUTORCH_BUILD_KERNELS_OPTIMIZED ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_KERNELS_LLM ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_KERNELS_QUANTIZED ON CACHE BOOL "" FORCE)
set(EXECUTORCH_ENABLE_LOGGING ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_PORTABLE_OPS ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_PTHREADPOOL ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_CPUINFO ON CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_PYBIND OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(EXECUTORCH_BUILD_DEVTOOLS OFF CACHE BOOL "" FORCE)

add_subdirectory(${EXECUTORCH_SOURCE_DIR} ${CMAKE_BINARY_DIR}/executorch)

add_library(etrunner SHARED ${CMAKE_CURRENT_SOURCE_DIR}/et.cpp)
set_target_properties(etrunner PROPERTIES
    OUTPUT_NAME etrunner
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF)
target_include_directories(etrunner PRIVATE ${OLLAMA_SOURCE_DIR}/x/etrunner/et)

set(_et_libs extension_llm_runner)
# executorch (not executorch_core) registers prim ops: et_view, sym_size, etc.
# Link only one gen_operators_lib. optimized_native_cpu_ops_lib already
# includes portable fallbacks; linking portable_ops_lib too aborts at dlopen.
foreach(_lib IN ITEMS
        executorch
        optimized_native_cpu_ops_lib
        quantized_ops_lib
        custom_ops
        xnnpack_backend)
    if(TARGET ${_lib})
        list(APPEND _et_libs ${_lib})
        if(COMMAND executorch_target_link_options_shared_lib)
            executorch_target_link_options_shared_lib(${_lib})
        endif()
    endif()
endforeach()

target_link_libraries(etrunner PRIVATE ${_et_libs})

install(TARGETS etrunner
    LIBRARY DESTINATION ${OLLAMA_INSTALL_DIR} COMPONENT ET
    RUNTIME DESTINATION ${OLLAMA_INSTALL_DIR} COMPONENT ET
    ARCHIVE DESTINATION ${OLLAMA_INSTALL_DIR} COMPONENT ET)
