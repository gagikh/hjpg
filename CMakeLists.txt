# HJPG Project CMake Configuration
# =================================
# A batched JPEG codec on NVIDIA Hopper tensor cores (TMA + mbarrier pipeline + wgmma, thread
# block clusters). The build
# uses CUDA_ARCH / PRODUCTION_CODE options and Release / Debug flags. The library itself needs
# only the CUDA runtime. The tests (HJPG_BUILD_TESTS) add Qt5 (Core, Test) for the command line and
# QtTest, cuFFT as the GPU baseline and, in double precision (Z2Z), as the reference, and NVML; the
# example (HJPG_BUILD_EXAMPLES) adds cuFFT. Doxygen for the docs.
#
# Key Features:
# - CUDA architecture targeting (90a-real for the H100: wgmma and setmaxnreg)
# - The wgmma kernels in their own library without relocatable device code (setmaxnreg)
# - Build configuration options (PRODUCTION_CODE, USE_NVTX, HJPG_SETMAXNREG)
# - Doxygen documentation generation
# - Test framework integration (tst/)
#
# Author: HJPG Project
# Date: 2026

cmake_minimum_required(VERSION 3.17)

# CUDA Architecture Configuration
# Available options:
# 89: RTX 4090
# 90: Hopper H100, H200
# A list is allowed: "89;90a" builds one binary for the 4090 and the H100. "-real" (e.g.
# "90a-real") ships machine code only, no PTX: use it for binaries that leave this machine
# (the H100 cluster). 90a (not 90) is Hopper with its architecture-specific features (wgmma,
# setmaxnreg); a 90a binary runs on H100 / H200 only. Without 90a the kernels compile to stubs
# and hjpg4096_t::available() says why.
set(CUDA_ARCH "89" CACHE STRING "CUDA architectures, e.g. 89 (RTX 4090), 90a-real (H100), \"89;90a-real\"")

message(STATUS "Build mode ${CMAKE_BUILD_TYPE}")
message(STATUS "Build arch ${CUDA_ARCH}")

set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_RULE_MESSAGES ON)
set(CMAKE_OBJECT_PATH_MAX 1024)
set(CMAKE_EXPORT_COMPILE_COMMANDS true)

set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
# for print_build_config(): "89;90a-real" -> "89+90a-real" (a ';' would split the definition)
string(REPLACE ";" "+" HJPG_CUDA_ARCH_TEXT "${CUDA_ARCH}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG   ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/lib/${CMAKE_BUILD_TYPE})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/lib/${CMAKE_BUILD_TYPE})

set(CMAKE_CXX_STANDARD 17 CACHE STRING "Host compiler C++ version")
set(CMAKE_CUDA_STANDARD 17 CACHE STRING "CUDA compiler C++ version")

message(STATUS "CUDA standard " ${CMAKE_CUDA_STANDARD})

set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Option for production builds (skip lineinfo for maximum performance)
option(PRODUCTION_CODE "Build for production (no debug symbols)" OFF)
option(USE_NVTX "Enable NVIDIA Tools Extension (NVTX) for profiling" OFF)
# OFF: the kernels without their register handover (setmaxnreg), for tests
option(HJPG_SETMAXNREG "wgmma kernels: producer / consumer register handover (setmaxnreg)" ON)
# Where the 8x8 transform runs, for the encoder and the decoder separately: 0 the tensor cores (wgmma, the default),
# 2 the CUDA cores as a separable C X C^T in fp32 (frees the tensor cores for other work, e.g. a model running beside
# the codec), 1 the dense product on the CUDA cores (the paper's ablation only). The tensor cores' measured speedup over 2: 1.4x
# for the encoder, 1.25x for the decoder's D3 and 1.02-1.08x for the decoder end to end.
set(HJPG_ENC_TRANSFORM_CUDA_CORES 0 CACHE STRING "encoder's 8x8 transform: 0 tensor cores, 2 CUDA cores (separable), 1 CUDA cores (dense)")
set_property(CACHE HJPG_ENC_TRANSFORM_CUDA_CORES PROPERTY STRINGS 0 1 2)
set(HJPG_DEC_TRANSFORM_CUDA_CORES 0 CACHE STRING "decoder's 8x8 transform: 0 tensor cores, 2 CUDA cores (separable), 1 CUDA cores (dense)")
set_property(CACHE HJPG_DEC_TRANSFORM_CUDA_CORES PROPERTY STRINGS 0 1 2)
option(HJPG_BUILD_TESTS "Build the tests and benchmarks (needs Qt5 Core and Test)" ON)
option(HJPG_BUILD_EXAMPLES "Build examples/ (needs cuFFT, part of the CUDA toolkit)" ON)
# VkFFT as a second baseline in the tests (vkfftCompare): fetched from GitHub at a fixed commit, or
# taken from VKFFT_DIR (a checkout that contains vkFFT/vkFFT.h). Needs the CUDA driver and NVRTC.
option(HJPG_VKFFT "Build the VkFFT comparison into test_unit_tests" OFF)
set(VKFFT_DIR "" CACHE PATH "A VkFFT checkout (empty: fetch it)")
# VkFFT compiles its kernels at run time with NVRTC and #includes <ROOT/include/cuda_fp16.h>: the CUDA
# toolkit root on the machine that RUNS the test (copy the include folder there if it has no toolkit)
set(VKFFT_CUDA_ROOT "" CACHE PATH "CUDA toolkit root for VkFFT's run-time includes (empty: this toolkit)")

# Production builds: force the options that must not differ from the benchmarked configuration
macro(hjpg_production_force var value reason)
    if(${value})
        if(NOT ${var})
            message(STATUS "PRODUCTION_CODE: forcing ${var}=${value} (${reason})")
        endif()
    elseif(${var})
        message(STATUS "PRODUCTION_CODE: forcing ${var}=${value} (${reason})")
    endif()
    set(${var} ${value})
endmacro()

if(PRODUCTION_CODE)
    if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR "PRODUCTION_CODE=ON requires CMAKE_BUILD_TYPE=Release (got '${CMAKE_BUILD_TYPE}')")
    endif()
    hjpg_production_force(USE_NVTX OFF "profiling markers on every launch")
    hjpg_production_force(HJPG_SETMAXNREG ON "benchmarked configuration")
endif()

# Display build configuration information
message(STATUS "")
message(STATUS "=== HJPG Build Configuration ===")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Production Code: ${PRODUCTION_CODE}")
message(STATUS "  USE_NVTX: ${USE_NVTX}")
message(STATUS "  HJPG_SETMAXNREG: ${HJPG_SETMAXNREG}")
message(STATUS "  HJPG_ENC_TRANSFORM_CUDA_CORES: ${HJPG_ENC_TRANSFORM_CUDA_CORES}")
message(STATUS "  HJPG_DEC_TRANSFORM_CUDA_CORES: ${HJPG_DEC_TRANSFORM_CUDA_CORES}")
if(WIN32)
    message(STATUS "  Platform: Windows (MSVC)")
else()
    message(STATUS "  Platform: Linux (GCC/Clang)")
endif()
message(STATUS "=================================")
message(STATUS "")

project(hjpg LANGUAGES CXX CUDA)

if(WIN32)
    add_compile_definitions(NOMINMAX)
endif()

include(CheckLanguage)
check_language(CUDA)
check_language(CXX)

# Same stream semantics in every build type
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --default-stream=per-thread")
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -O3 \
        --ftz=true \
        -Xptxas=-O3 \
        -Xptxas=-v \
        -Xptxas=-warn-lmem-usage \
        -Xptxas=-warn-spills")
    if(WIN32)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/O2")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-O3")
    endif()
    if(NOT PRODUCTION_CODE)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
    endif()
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -G \
        -g \
        -lineinfo \
        -Xptxas=-v")
    if(WIN32)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Od")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-g -Xcompiler=-O0")
    endif()
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

include_directories(${CUDAToolkit_INCLUDE_DIRS})
# CUDA 13 moved Thrust / CUB / libcu++ into include/cccl: nvcc adds it by itself, the host compiler
# does not. A C++ compile option, not an include directory, so that Qt's moc ignores it.
foreach(cuda_include_dir ${CUDAToolkit_INCLUDE_DIRS} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    if(EXISTS "${cuda_include_dir}/cccl")
        if(MSVC)
            add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/I${cuda_include_dir}/cccl>")
        else()
            add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-isystem${cuda_include_dir}/cccl>")
        endif()
    endif()
endforeach()
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)

# The library needs only the CUDA runtime (the tensor maps reach the driver through
# cudaGetDriverEntryPoint, so no -lcuda)
# Threads: the decoder's host parser (src/dec_plan.cpp) parses the files of a batch in parallel
set(TARGET_LIBRARIES CUDA::cudart_static Threads::Threads)

set(SRC_INCLUDE_DIR src)
file(GLOB CPP_SOURCES CONFIGURE_DEPENDS # new files in src/ re-run CMake
       "${SRC_INCLUDE_DIR}/*.cpp"
       "${SRC_INCLUDE_DIR}/*.cu"
)
file(GLOB CPP_HEADERS CONFIGURE_DEPENDS
       "${SRC_INCLUDE_DIR}/*.h"
       "${SRC_INCLUDE_DIR}/*.hpp"
       "${SRC_INCLUDE_DIR}/*.cuh"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh"
)
# The wgmma kernels: every src/*_wgmma.cu goes into hjpg_wgmma (below), without relocatable code
file(GLOB WGMMA_SOURCES CONFIGURE_DEPENDS "${SRC_INCLUDE_DIR}/*_wgmma.cu")
if(WGMMA_SOURCES)
    list(REMOVE_ITEM CPP_SOURCES ${WGMMA_SOURCES})
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Settings shared by the library and every test/tool executable (see tst/CMakeLists.txt)
function(hjpg_apply_common_settings target)
    target_compile_options(${target} PRIVATE
            $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo -Xptxas -v>
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas -v>
    )
    set_property(TARGET ${target} PROPERTY
      MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,Release>:ProgramDatabase>")
endfunction()

set(TARGET_NAME hjpg)
# INTERFACE until src/ has sources: the skeleton configures (and the tests link) before the first
# kernel exists; with sources it is a STATIC library
if(CPP_SOURCES)
    add_library(${TARGET_NAME} STATIC ${CPP_SOURCES} ${CPP_HEADERS})
    hjpg_apply_common_settings(${TARGET_NAME})
    target_link_libraries(${TARGET_NAME} ${TARGET_LIBRARIES})
    set(HJPG_SCOPE PUBLIC)
else()
    message(STATUS "src/ has no sources yet: hjpg is an interface library")
    add_library(${TARGET_NAME} INTERFACE)
    set(HJPG_SCOPE INTERFACE)
endif()

# Configuration macros, PUBLIC (every target that links hjpg sees the same values)
target_compile_definitions(${TARGET_NAME} ${HJPG_SCOPE}
    $<$<BOOL:${USE_NVTX}>:USE_NVTX=1>
    $<$<NOT:$<BOOL:${USE_NVTX}>>:USE_NVTX=0>
    $<$<BOOL:${PRODUCTION_CODE}>:PRODUCTION_CODE=1>
    $<$<NOT:$<BOOL:${PRODUCTION_CODE}>>:PRODUCTION_CODE=0>
    HJPG_ENC_TRANSFORM_CUDA_CORES=${HJPG_ENC_TRANSFORM_CUDA_CORES}
    HJPG_DEC_TRANSFORM_CUDA_CORES=${HJPG_DEC_TRANSFORM_CUDA_CORES}
    # print_build_config() (include/common.hpp): stringified there, so no quotes here
    HJPG_BUILD_CONFIG=$<CONFIG>
    HJPG_CUDA_ARCH=${HJPG_CUDA_ARCH_TEXT}
)

# The wgmma kernels (src/*_wgmma.cu) as their own library WITHOUT relocatable device code: with
# -rdc=true ptxas ignores setmaxnreg ("C7504 Potential Performance Loss: 'setmaxnreg' ignored to
# maintain compatibility across compilation units"), so the producer warpgroup would keep its
# registers and the consumers stay capped.
if(WGMMA_SOURCES)
    add_library(hjpg_wgmma STATIC ${WGMMA_SOURCES})
    set_target_properties(hjpg_wgmma PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    target_compile_definitions(hjpg_wgmma PRIVATE
        $<IF:$<BOOL:${HJPG_SETMAXNREG}>,HJPG_SETMAXNREG=1,HJPG_SETMAXNREG=0>)
    hjpg_apply_common_settings(hjpg_wgmma)
    target_compile_definitions(hjpg_wgmma PRIVATE $<TARGET_PROPERTY:${TARGET_NAME},INTERFACE_COMPILE_DEFINITIONS>)
    target_link_libraries(hjpg_wgmma ${TARGET_LIBRARIES})
    # the same signature as the first target_link_libraries of hjpg: plain for the STATIC library
    # keyword INTERFACE while hjpg is an interface library
    if(CPP_SOURCES)
        target_link_libraries(${TARGET_NAME} hjpg_wgmma)
    else()
        target_link_libraries(${TARGET_NAME} INTERFACE hjpg_wgmma)
    endif()
endif()

# Documentation generation
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_IN}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM
    )
    message(STATUS "Doxygen found: ${DOXYGEN_EXECUTABLE}")
else()
    message(STATUS "Doxygen not found - documentation target not available")
endif()

# Everything built on the library: the library itself, nvJPEG (the baseline) and cuFFT (kept for the
# later DCT work), both part of the CUDA toolkit
set(HJPG_CLIENT_LIBRARIES hjpg CUDA::cufft CUDA::nvjpeg)

if(HJPG_BUILD_EXAMPLES AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt)
    add_subdirectory(examples)
endif()

if(HJPG_BUILD_TESTS)
    set(CMAKE_AUTOMOC ON)
    # Qt: Core (QCoreApplication, QCommandLineParser, QDebug), Test (QtTest). No Widgets / Gui:
    # everything runs headless (compute nodes without a display)
    find_package(Qt5 COMPONENTS Core Test REQUIRED)
    # NVML (power / clock readings during benchmarks)
    set(TARGET_LIBRARIES ${HJPG_CLIENT_LIBRARIES} CUDA::nvml Qt5::Core)
    if(HJPG_VKFFT)
        if(NOT VKFFT_DIR)
            include(FetchContent)
            FetchContent_Declare(vkfft GIT_REPOSITORY https://github.com/DTolm/VkFFT.git
                                       GIT_TAG 066a17c17068c0f11c9298d848c2976c71fad1c1)
            FetchContent_Populate(vkfft)
            set(VKFFT_DIR ${vkfft_SOURCE_DIR})
        endif()
        message(STATUS "VkFFT: ${VKFFT_DIR}")
    endif()
    enable_testing()
    add_subdirectory(tst)
endif()
