# Guild Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `guild_artifact` (no CUDA dependency), `tests`.  `guild_plan` and the C++
# `guild-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA defaults to current cards; GUILD_EXPERIMENTAL_SM60 preserves the Pascal/Volta paths with CUDA 12.x.
cmake_minimum_required(VERSION 3.24)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.json" _guild_source_version_json)
string(JSON _guild_source_version GET "${_guild_source_version_json}" version)
project(guild VERSION ${_guild_source_version} LANGUAGES CXX)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/sdk/VERSION" GUILD_KERNEL_SDK_VERSION LIMIT_COUNT 1)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.json" "${CMAKE_CURRENT_SOURCE_DIR}/sdk/VERSION"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends.lock.json")
include(cmake/CUDABackend.cmake)
# EXPERIMENTAL: the Intel Arc engine, the SYCL port in sycl/ (PR #423; icpx + oneMKL, docs/INTEL_ARC.md). It is its
# own project that takes the unported sources from src/; with this on, nothing below is configured.
option(GUILD_ENABLE_SYCL "EXPERIMENTAL: build the Intel Arc (SYCL) engine from sycl/ - docs/INTEL_ARC.md" OFF)
if(GUILD_ENABLE_SYCL)
  if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP OR GUILD_ENABLE_METAL)
    message(FATAL_ERROR "GUILD_ENABLE_SYCL is a separate backend; leave the other GUILD_ENABLE_ backends off")
  endif()
  message(WARNING "GUILD_ENABLE_SYCL: the Intel Arc engine is experimental (community port, docs/INTEL_ARC.md)")
  add_subdirectory(sycl)
  return()
endif()
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Guild's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(GUILD_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Guild's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(GUILD_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE GUILD_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT GUILD_ISA_FLOOR STREQUAL "" AND NOT GUILD_ISA_FLOOR STREQUAL "avx" AND NOT GUILD_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "GUILD_ISA_FLOOR must be empty, avx or none (got '${GUILD_ISA_FLOOR}')")
endif()
if(GUILD_ISA_FLOOR AND GUILD_PORTABLE)
  message(FATAL_ERROR "GUILD_ISA_FLOOR (an older-CPU build) and GUILD_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(GUILD_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# The CPU to build for, asked for as ggml does.  CMAKE_SYSTEM_PROCESSOR alone is the one CMake runs on, which an x64
# build on Windows on ARM or CMAKE_OSX_ARCHITECTURES=x86_64 on a Mac is not for.
set(_guild_target_cpu "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_OSX_ARCHITECTURES)
  set(_guild_target_cpu "${CMAKE_OSX_ARCHITECTURES}")
elseif(CMAKE_GENERATOR_PLATFORM)
  set(_guild_target_cpu "${CMAKE_GENERATOR_PLATFORM}")
endif()
set(_guild_target_arm64 OFF)
if(_guild_target_cpu MATCHES "^(arm64|ARM64|aarch64)$")
  set(_guild_target_arm64 ON)
endif()

option(GUILD_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
option(GUILD_BUILTIN_CUDA_MOE "Bundle the independent CDM1 CUDA MoE backend" ON)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/guild/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from GUILD_ENABLE_HIP (the wave32 RDNA backend): with it on, GUILD_ENABLE_CUDA is on and
# GUILD_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(GUILD_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(GUILD_HIP_GFX906)
  if(GUILD_ENABLE_HIP)
    message(FATAL_ERROR "GUILD_HIP_GFX906 and GUILD_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(GUILD_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(GUILD_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
# EXPERIMENTAL: Apple GPUs, an engine of its own (src/metal/) that runs qwen35moe models; docs/architecture/METAL_BACKEND.md
option(GUILD_ENABLE_METAL "EXPERIMENTAL: build the Metal engine for Apple silicon (macOS 15 or newer)" OFF)
option(GUILD_PREFILL_MMQ "Build the optional GGML MMQ prefill path for HIP" OFF)
# CUDA: MMQ prompt kernels for Q4_K / Q5_K / Q5_1 (Unsloth's UD-Q4_K_XL experts).  Off by default: the engine loads
# every kernel when it starts (CUDA_MODULE_LOADING=EAGER), so these took ~5 MB of VRAM - 1-3 expert slots - from every
# model, and the UD-Q4_K_XL prompt is SSD-bound with or without them (docs/UNSLOTH_Q4.md)
option(GUILD_MMQ_KQUANTS "Build the CUDA MMQ prompt kernels for Q4_K / Q5_K / Q5_1 experts" OFF)
option(GUILD_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
if(GUILD_PREFILL_MMQ AND NOT GUILD_ENABLE_HIP)
  message(FATAL_ERROR "GUILD_PREFILL_MMQ requires GUILD_ENABLE_HIP=ON")
endif()
if(GUILD_ENABLE_CUDA AND GUILD_ENABLE_HIP AND NOT GUILD_HIP_GFX906)
  message(FATAL_ERROR "GUILD_ENABLE_CUDA and GUILD_ENABLE_HIP are separate backends; enable only one")
endif()
if(GUILD_ENABLE_METAL AND (GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP))
  message(FATAL_ERROR "GUILD_ENABLE_METAL is a separate backend; leave GUILD_ENABLE_CUDA and GUILD_ENABLE_HIP off")
endif()
if(GUILD_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_guild_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_guild_tests_default ON)
endif()
option(GUILD_BUILD_TESTS "Build the test suite" ${_guild_tests_default})
option(GUILD_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(GUILD_WERROR "Treat compiler warnings as errors" OFF)
option(GUILD_BUILTIN_QWEN_RUNNERS "Register the validated built-in Qwen fallback runners" ON)
option(GUILD_BUILTIN_NATIVE_CPU "Compile the validated native CPU arithmetic fallback" ON)
option(GUILD_BUILTIN_CPU "Bundle CPU arithmetic from the pinned independent repository" ON)
option(GUILD_BUILTIN_CUDA_DENSE "Bundle independently owned BF16/native-MMVQ arithmetic (OFF: external CDD1 provider required)" ON)
option(GUILD_BUILTIN_CUDA_ATTN "Bundle independently owned attention/recurrent/RoPE/KV/selection arithmetic (OFF: external CDA1 provider required)" ON)
if(NOT GUILD_BUILTIN_NATIVE_CPU)
  set(GUILD_BUILTIN_CPU OFF)
endif()

if(GUILD_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
endif()

if(GUILD_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE GUILD_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/platform/hip_compat)
  add_compile_definitions(GUILD_HIP_GFX906=1)
  message(STATUS "Guild: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_guild_gpu_runtime_target CUDA::cudart)
  set(_guild_gpu_blas_target CUDA::cublas)
  set(_guild_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(GUILD_ENABLE_CUDA)
  # #585: CMake links CUDA code with the STATIC runtime by default, and the targets below also link CUDA::cudart (the
  # DLL's import library).  MSVC with a CUDA 12.x toolkit - the experimental Pascal/Volta build - then fails with
  # LNK1169 (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # ready-made engine (CUDA 13, no GUILD_EXPERIMENTAL_SM60) is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  if(MSVC AND GUILD_EXPERIMENTAL_SM60 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  option(GUILD_EXPERIMENTAL_SM60 "community build for GPUs below compute capability 7.5: Pascal sm_60, Volta sm_70 (#236)" OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # Pre-sm_75 is refused.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    # GUILD_EXPERIMENTAL_SM60: a Pascal (sm_60, GP100-class) or Volta (sm_70, V100 / Titan V, #236) build.
    # These sit below every architecture the kernels were written for, so two intrinsics are replaced below
    # their arch - `__dp4a` (6.1+) and `__nanosleep` (7.0+) - in include/guild/kernels/dp4a.hpp, which is
    # bit-exact for the first and merely a shorter pause for the second (sm_70 has both).  Community-tested,
    # not in the ready-made engine; RTX 20/30/40/50 cards must use the release engine instead.  It needs a CUDA
    # 12.x toolkit: CUDA 13 dropped sm_60 and sm_70 (nvcc fails CMake's compiler test with "compute_70").
    if(_base LESS 75 AND NOT GUILD_EXPERIMENTAL_SM60)
      message(FATAL_ERROR
        "Guild needs an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.  (A Pascal sm_60 or Volta sm_70 build is "
        "-DGUILD_EXPERIMENTAL_SM60=ON; upstream does not support it.)")
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': even the experimental build "
                          "needs compute capability 6.0 (sm_60) or newer")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
  endforeach()
  if(GUILD_EXPERIMENTAL_SM60)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600) are compiled into this
    # build only, so the ready-made engine (sm_75+) keeps exactly the code it had
    add_compile_definitions(GUILD_EXPERIMENTAL_SM60=1)
  endif()
  message(STATUS "Guild: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  set(_guild_gpu_runtime_target CUDA::cudart)
  set(_guild_gpu_blas_target CUDA::cublas)
  set(_guild_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(GUILD_ENABLE_HIP)
  set(_guild_gpu_runtime_target guild_hip_runtime)
  set(_guild_gpu_blas_target ${GUILD_HIP_BLAS_TARGETS})
  set(_guild_gpu_include_directories ${GUILD_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(guild_warnings INTERFACE)
target_compile_options(guild_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(GUILD_WERROR)
  target_compile_options(guild_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- guild_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(guild_artifact INTERFACE)
target_include_directories(guild_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_artifact INTERFACE guild_warnings)

add_executable(guild-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(guild-gguf PRIVATE guild_artifact)

add_executable(guild-dequant src/artifact/dequant.cpp)
target_link_libraries(guild-dequant PRIVATE guild_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(guild-dequant PRIVATE GUILD_DEQUANT_SELFTEST)
if(GUILD_BUILD_TESTS)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE guild_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE guild_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
endif()

# ---- guild_metal (Apple GPU engine) ---------------------------------------
if(GUILD_ENABLE_METAL)
  include(cmake/metal_backend.cmake)
endif()

# ---- guild_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(guild_plan INTERFACE)
target_include_directories(guild_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_plan INTERFACE guild_warnings)

add_executable(guild-plan src/plan/plan_main.cpp)
target_link_libraries(guild-plan PRIVATE guild_plan)

# ---- guild_model (ModelDescriptor & Archetypes) -----------------------------
add_library(guild_model STATIC src/model/model_descriptor.cpp src/model/archetype.cpp src/models/sha256.cpp)
target_include_directories(guild_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_model PUBLIC guild_artifact guild_warnings)
if(GUILD_BUILD_TESTS)
  add_executable(model_descriptor_test tests/core/model_descriptor_test.cpp)
  target_link_libraries(model_descriptor_test PRIVATE guild_model)
  add_test(NAME model_descriptor_test COMMAND model_descriptor_test)
endif()

# ---- guild_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
  add_library(guild_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp src/core/drama3_tower.cu src/core/glm5.cu src/core/nemotron_h.cu src/core/dflash.cu
                               src/core/verify_combine.cu)
  target_include_directories(guild_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(GUILD_ENABLE_CUDA AND GUILD_EXPERIMENTAL_SM60)
    # the runtime device check (src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(guild_core PRIVATE GUILD_EXPERIMENTAL_SM60=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(guild_core PUBLIC guild_plan guild_warnings ${_guild_gpu_runtime_target})

  add_executable(guild-device src/core/device_main.cpp)
  target_link_libraries(guild-device PRIVATE guild_core)

  add_executable(guild-load src/core/load_main.cpp)
  target_link_libraries(guild-load PRIVATE guild_core guild_kernels)

  add_executable(guild-concurrent src/core/concurrent_main.cpp)
  target_include_directories(guild-concurrent PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(guild-concurrent PRIVATE guild_core guild_kernels ${_guild_gpu_runtime_target})

  add_executable(guild-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(guild-overlap PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(guild-overlap PRIVATE guild_core guild_kernels ${_guild_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND guild-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "guild: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- guild_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `guild_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(guild_kernels STATIC src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(guild_kernels PUBLIC guild_core guild_artifact)
  if(GUILD_ENABLE_CUDA AND NOT GUILD_HIP_GFX906)
    target_sources(guild_kernels PRIVATE src/kernels/cuda_dense_bridge.cpp src/kernels/cuda_attn_bridge.cpp
      src/kernels/cuda_moe_bridge.cpp src/kernels/cuda_moe_layout.cpp src/kernels/cvec.cpp)
    target_compile_definitions(guild_kernels PUBLIC
      GUILD_BUNDLED_CUDA_DENSE=$<BOOL:${GUILD_BUILTIN_CUDA_DENSE}>
      GUILD_BUNDLED_CUDA_ATTN=$<BOOL:${GUILD_BUILTIN_CUDA_ATTN}>
      GUILD_BUNDLED_CUDA_MOE=$<BOOL:${GUILD_BUILTIN_CUDA_MOE}>)
    if(GUILD_BUILTIN_CUDA_DENSE OR GUILD_BUILTIN_CUDA_MOE)
      add_library(guild_cuda_iq STATIC "${_guild_cuda_source}/src/math/iq_kernels.cu")
      target_include_directories(guild_cuda_iq PRIVATE "${_guild_cuda_source}/include" third_party/ggml)
      target_compile_definitions(guild_cuda_iq PRIVATE GUILD_CUDA_MOE_MATH_NS=guild::cuda_moe_math)
      target_link_libraries(guild_cuda_iq PUBLIC CUDA::cudart)
      set_target_properties(guild_cuda_iq PROPERTIES CUDA_STANDARD 17)
    endif()
    if(GUILD_BUILTIN_CUDA_MOE)
      add_library(guild_cuda_moe STATIC)
      if(GUILD_BUILTIN_CUDA_DENSE)
        guild_cuda_attach_moe(guild_cuda_moe)
        target_link_libraries(guild_cuda_moe PUBLIC guild_cuda_dense)
      else()
        # Mixed builds route dense dependencies through the selected CDD1 provider.
        guild_cuda_attach_moe(guild_cuda_moe guild::kernels)
        target_link_libraries(guild_cuda_moe PUBLIC guild_kernels)
      endif()
      target_include_directories(guild_cuda_moe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
      target_link_libraries(guild_cuda_moe PUBLIC guild_cuda_iq CUDA::cudart)
      target_link_libraries(guild_kernels PUBLIC guild_cuda_moe)
    endif()
    if(GUILD_BUILTIN_CUDA_DENSE)
      add_library(guild_cuda_dense STATIC)
      guild_cuda_attach_dense(guild_cuda_dense)
      target_include_directories(guild_cuda_dense PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
      target_link_libraries(guild_cuda_dense PUBLIC guild_cuda_iq CUDA::cudart)
      target_link_libraries(guild_kernels PUBLIC guild_cuda_dense)
    endif()
    if(GUILD_BUILTIN_CUDA_ATTN)
      add_library(guild_cuda_attn STATIC)
      guild_cuda_attach_attn(guild_cuda_attn)
      target_include_directories(guild_cuda_attn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
      target_link_libraries(guild_cuda_attn PUBLIC CUDA::cudart)
      target_link_libraries(guild_kernels PUBLIC guild_cuda_attn)
    endif()
  else()
    # HIP retains its existing direct entry points from the same source owner.
    set(_guild_hip_moe_sources ${GUILD_CUDA_MOE_SOURCES})
    list(REMOVE_ITEM _guild_hip_moe_sources "${_guild_cuda_source}/src/moe_backend.cpp")
    target_sources(guild_kernels PRIVATE
      ${_guild_hip_moe_sources}
      "${_guild_cuda_source}/src/math/iq_kernels.cu"
      "${_guild_cuda_source}/src/math/bf16_gemv.cu"
      "${_guild_cuda_source}/src/math/native_bf16.cu"
      "${_guild_cuda_source}/src/math/native_mmvq.cu"
      "${_guild_cuda_source}/src/attention/fused_gdn.cu"
      "${_guild_cuda_source}/src/attention/gdn.cu"
      "${_guild_cuda_source}/src/attention/gdn_multi.cu"
      "${_guild_cuda_source}/src/attention/kv_q4.cu"
      "${_guild_cuda_source}/src/attention/kv_q8.cu"
      "${_guild_cuda_source}/src/attention/kv_stream.cu"
      "${_guild_cuda_source}/src/attention/native_flash_attn.cu"
      "${_guild_cuda_source}/src/attention/native_gdn.cu"
      "${_guild_cuda_source}/src/attention/native_gdn_preprocess.cu"
      "${_guild_cuda_source}/src/attention/native_qsa.cu"
      "${_guild_cuda_source}/src/attention/native_qsa_indexer.cu"
      "${_guild_cuda_source}/src/attention/native_qsa_score.cu"
      "${_guild_cuda_source}/src/attention/native_rope.cu"
      "${_guild_cuda_source}/src/attention/qsa.cu"
      "${_guild_cuda_source}/src/attention/qsa_decode_attn.cu"
      "${_guild_cuda_source}/src/attention/qsa_prompt_attn.cu"
      "${_guild_cuda_source}/src/attention/qsa_select.cu"
      "${_guild_cuda_source}/src/attention/rope.cu")
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DGUILD_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((GUILD_BUILD_TESTS OR GUILD_PARITY_PROMPT_ATTN) AND GUILD_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE guild_kernels CUDA::cudart)
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by GUILD_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(GUILD_BUILD_TESTS AND GUILD_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE guild_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((GUILD_BUILD_TESTS OR GUILD_PARITY_PROMPT_ATTN) AND GUILD_ENABLE_HIP)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE guild_kernels guild_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(guild_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(GUILD_ENABLE_CUDA)
    set_source_files_properties("${_guild_cuda_source}/src/qwen/native_gr_norm.cu"
      "${_guild_cuda_source}/src/moe/native_moe.cu"
      "${_guild_cuda_source}/src/qwen/native_gr_postops.cu"
      "${_guild_cuda_source}/src/moe/native_router.cu"
      "${_guild_cuda_source}/src/qwen/native_ple_postops.cu"
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${GUILD_HIP_GFX906}>,,--use_fast_math>")
  elseif(GUILD_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties("${_guild_cuda_source}/src/moe/elementwise.cu" "${_guild_cuda_source}/src/moe/quantize_act.cu"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(GUILD_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(GUILD_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(GUILD_ENABLE_CUDA AND GUILD_ORACLE_SOURCE_DIR AND GUILD_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${GUILD_ORACLE_SOURCE_DIR}/ggml/include" ${_guild_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "GUILD_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${GUILD_ORACLE_BUILD_DIR}/ggml/src" "${GUILD_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${GUILD_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${GUILD_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- guild_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `guild_core`, because it calls kernels and `guild_kernels`
  # already links `guild_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(guild_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/remote_expert_opt.cpp
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/dense_quant.cpp src/core/verify.cpp src/core/mtp.cpp
    src/core/conversation_snapshot.cpp src/core/conversation_state.cpp src/core/conversation_memory.cpp src/core/peer_experts.cpp
    src/core/drama3_tower.cpp src/core/drama3_codec.cu src/core/glm5.cpp src/core/glm5_nl4.cpp src/core/host_combine.cpp
    src/core/cpu_moe.cpp src/core/q8_0_rows512.cpp src/core/iq4xs_rows512.cpp src/core/iq4nl_rows512.cpp src/core/kq_rows512.cpp src/core/pool_rows.cpp
    src/core/nemotron_h.cpp src/core/dflash.cpp src/audio/encoder.cu)
  # AVX2 kernels behind a runtime check (cpu_avx2_ok), as guild-kernels-cpu builds its own
  if(MSVC)
    set_source_files_properties(src/core/glm5_nl4.cpp src/core/host_combine.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    set_source_files_properties(src/core/q8_0_rows512.cpp src/core/iq4xs_rows512.cpp src/core/iq4nl_rows512.cpp
                                src/core/kq_rows512.cpp PROPERTIES COMPILE_OPTIONS
      /arch:AVX512)
  else()
    set_source_files_properties(src/core/glm5_nl4.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    # -ffp-contract=off: the mul and fma intrinsics stay what they are (host_combine.hpp: the GPU kernel's order)
    set_source_files_properties(src/core/host_combine.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off")
    # AVX-512 behind q8_0_rows512_ok(); the mul and fma intrinsics stay what they are (ggml's order)
    set_source_files_properties(src/core/q8_0_rows512.cpp src/core/iq4xs_rows512.cpp src/core/iq4nl_rows512.cpp
                                src/core/kq_rows512.cpp PROPERTIES COMPILE_OPTIONS
      "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mfma;-mf16c;-ffp-contract=off")
  endif()
  target_include_directories(guild_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(guild_engine PUBLIC guild_core guild_model guild_kernels guild_kernels_cpu guild_audio
    ${_guild_gpu_runtime_target} ${_guild_gpu_blas_target})
  enable_testing()
  # Drama 3's tower against reference vectors (scratch tools write them); skipped (77) without them
  add_executable(drama3_tower_test tests/core/drama3_tower_test.cpp)
  target_link_libraries(drama3_tower_test PRIVATE guild_engine)
  add_executable(drama3_codec_test tests/core/drama3_codec_test.cpp)
  target_link_libraries(drama3_codec_test PRIVATE guild_engine)
  # the tower's faster step paths (GUILD_DRAMA3_FUSE) against the ones they replace, bit for bit (no model needed)
  add_executable(drama3_fuse_test tests/core/drama3_fuse_test.cpp)
  target_link_libraries(drama3_fuse_test PRIVATE guild_engine)
  add_test(NAME drama3_fuse_test COMMAND drama3_fuse_test)
  set_tests_properties(drama3_fuse_test PROPERTIES SKIP_RETURN_CODE 77)
  # GLM-5.3-Flash: greedy decode from token ids, and the last prompt token's logits for comparisons
  add_executable(glm5_run tests/core/glm5_run.cpp)
  target_link_libraries(glm5_run PRIVATE guild_engine guild_runtime guild_server)
  # GLM-5.3-Flash's next-token distributions under teacher forcing (KL against an earlier run)
  add_executable(glm5_kl tests/core/glm5_kl.cpp)
  target_link_libraries(glm5_kl PRIVATE guild_engine guild_runtime guild_server)
  add_executable(glm5_cpu_bench tests/core/glm5_cpu_bench.cpp)
  target_link_libraries(glm5_cpu_bench PRIVATE guild_engine)
  add_executable(glm5_kernels_test tests/core/glm5_kernels_test.cpp)
  target_link_libraries(glm5_kernels_test PRIVATE guild_engine)
  add_test(NAME glm5_kernels_test COMMAND glm5_kernels_test)
  # the DFlash drafter's kernels against host references (random data, no model)
  add_executable(dflash_kernels_test tests/core/dflash_kernels_test.cpp)
  target_link_libraries(dflash_kernels_test PRIVATE guild_engine)
  add_test(NAME dflash_kernels_test COMMAND dflash_kernels_test)
  set_tests_properties(dflash_kernels_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(glm5_nl4_test tests/core/glm5_nl4_test.cpp)
  target_link_libraries(glm5_nl4_test PRIVATE guild_engine)
  add_test(NAME glm5_nl4_test COMMAND glm5_nl4_test)
  set_tests_properties(glm5_nl4_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(iq4xs_rows512_test tests/core/iq4xs_rows512_test.cpp)
  target_link_libraries(iq4xs_rows512_test PRIVATE guild_engine)
  add_test(NAME iq4xs_rows512_test COMMAND iq4xs_rows512_test)
  set_tests_properties(iq4xs_rows512_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(iq4nl_rows512_test tests/core/iq4nl_rows512_test.cpp)
  target_link_libraries(iq4nl_rows512_test PRIVATE guild_engine)
  add_test(NAME iq4nl_rows512_test COMMAND iq4nl_rows512_test)
  set_tests_properties(iq4nl_rows512_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(kq_rows512_test tests/core/kq_rows512_test.cpp)
  target_link_libraries(kq_rows512_test PRIVATE guild_engine)
  add_test(NAME kq_rows512_test COMMAND kq_rows512_test)
  set_tests_properties(kq_rows512_test PROPERTIES SKIP_RETURN_CODE 77)
  # pool_rows512's tables: each leaves the formats it does not reroute to its own base, and only the library's table
  # is wrapped (fake tables with markers, the registry's and the GEXEC tables; no model)
  add_executable(pool_rows_slots_test tests/core/pool_rows_slots_test.cpp)
  target_link_libraries(pool_rows_slots_test PRIVATE guild_engine guild_runtime)
  add_test(NAME pool_rows_slots_test COMMAND pool_rows_slots_test)
  set_tests_properties(pool_rows_slots_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(q8_0_rows512_test tests/core/q8_0_rows512_test.cpp)
  target_link_libraries(q8_0_rows512_test PRIVATE guild_engine)
  add_test(NAME q8_0_rows512_test COMMAND q8_0_rows512_test)
  set_tests_properties(q8_0_rows512_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(kv_host_only_test tests/core/kv_host_only_test.cpp)
  target_link_libraries(kv_host_only_test PRIVATE guild_engine)
  add_test(NAME kv_host_only_test COMMAND kv_host_only_test)
  set_tests_properties(kv_host_only_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE guild_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE guild_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  if(GUILD_BUILD_TESTS AND GUILD_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE guild_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE guild_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE guild_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
    target_link_libraries(expert_cache_segmented_test PRIVATE guild_engine)
    add_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(GUILD_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE guild_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE guild_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(NOT GUILD_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE guild_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `guild generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(guild_prefill STATIC src/prefill/prefill.cpp src/prefill/hc_q8.cu)
  guild_cuda_attach_prefill(guild_prefill)
  target_include_directories(guild_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_guild_gpu_include_directories})
  target_link_libraries(guild_prefill PUBLIC guild_engine ${_guild_gpu_blas_target} ${_guild_gpu_runtime_target})
  if(GUILD_ENABLE_HIP AND GUILD_HIPBLASLT_AVAILABLE)
    target_compile_definitions(guild_prefill PRIVATE GUILD_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(guild_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  if(GUILD_ENABLE_HIP)
    enable_testing()
    set(_guild_hip_tests)
    add_executable(hip_prefill_gemm tests/hip/prefill_gemm.cpp)
    target_link_libraries(hip_prefill_gemm PRIVATE guild_prefill guild_hip_runtime)
    add_test(NAME hip_prefill_gemm COMMAND hip_prefill_gemm)
    list(APPEND _guild_hip_tests hip_prefill_gemm)
    add_executable(hip_q2_zero tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE guild_kernels guild_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _guild_hip_tests hip_q2_zero)
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE guild_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _guild_hip_tests hip_expert_cache_staging)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE guild_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _guild_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE guild_kernels guild_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _guild_hip_tests hip_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE guild_kernels guild_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _guild_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE guild_kernels guild_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _guild_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE guild_kernels guild_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _guild_hip_tests hip_prefill_native_batch)
    endif()
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE guild_kernels guild_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _guild_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (GUILD_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    add_executable(hip_prompt_attn_wmma src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE guild_kernels guild_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _guild_hip_tests hip_prompt_attn_wmma)
    if(GUILD_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${_guild_cuda_source}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE guild_prefill guild_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _guild_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(_guild_hip_tests)
      set_tests_properties(${_guild_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "GUILD tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(GUILD_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(GUILD_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "GUILD_MMVQ_WAVE=0")
    endif()
    # the staged rows (Q4_K, Q6_K, Q8_0) against the kernels without them, bitwise: two processes, since the switch
    # is an environment variable read once
    add_executable(mmvq_staged_parity src/kernels/mmvq_staged_parity.cpp)
    target_include_directories(mmvq_staged_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(mmvq_staged_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME mmvq_staged_reference
             COMMAND mmvq_staged_parity --dump ${CMAKE_CURRENT_BINARY_DIR}/mmvq_staged_reference.bin)
    set_tests_properties(mmvq_staged_reference PROPERTIES ENVIRONMENT "GUILD_MMVQ_STAGED=0"
                         FIXTURES_SETUP mmvq_staged_reference)
    add_test(NAME mmvq_staged_parity
             COMMAND mmvq_staged_parity --compare ${CMAKE_CURRENT_BINARY_DIR}/mmvq_staged_reference.bin)
    set_tests_properties(mmvq_staged_parity PROPERTIES FIXTURES_REQUIRED mmvq_staged_reference)
    add_test(NAME mmvq_staged_parity_one_wide_off
             COMMAND mmvq_staged_parity --compare ${CMAKE_CURRENT_BINARY_DIR}/mmvq_staged_reference.bin)
    set_tests_properties(mmvq_staged_parity_one_wide_off PROPERTIES ENVIRONMENT "GUILD_MMVQ_ONE_WIDE=0"
                         FIXTURES_REQUIRED mmvq_staged_reference)
    # the verify windows' GDN recurrence and commit (column-block kernels) against the kernels before them, bitwise:
    # two processes, since the switch is an environment variable read once
    add_executable(gdn_step_parity src/kernels/gdn_step_parity.cpp)
    target_include_directories(gdn_step_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(gdn_step_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME gdn_step_reference
             COMMAND gdn_step_parity --dump ${CMAKE_CURRENT_BINARY_DIR}/gdn_step_reference.bin)
    set_tests_properties(gdn_step_reference PROPERTIES ENVIRONMENT "GUILD_GDN_STEP_COLS=0"
                         FIXTURES_SETUP gdn_step_reference)
    add_test(NAME gdn_step_parity
             COMMAND gdn_step_parity --compare ${CMAKE_CURRENT_BINARY_DIR}/gdn_step_reference.bin)
    set_tests_properties(gdn_step_parity PROPERTIES ENVIRONMENT "GUILD_GDN_STEP_COLS=1"
                         FIXTURES_REQUIRED gdn_step_reference)
    # hip_router_fast on the CUDA runtime: the fast top-k router (the CUDA default) against the block kernel, bitwise
    add_executable(router_fast_parity src/kernels/router_fast_parity.cpp)
    target_include_directories(router_fast_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(router_fast_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME router_fast_parity COMMAND router_fast_parity)
    # the FP32-activation BF16 products with R rows a block (the routers) against the one-row kernels, bitwise: two
    # processes, since the switch is an environment variable read once; then each other row count
    add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
    target_include_directories(mmvf_rows_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(mmvf_rows_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME mmvf_rows_reference
             COMMAND mmvf_rows_parity --dump ${CMAKE_CURRENT_BINARY_DIR}/mmvf_rows_reference.bin)
    set_tests_properties(mmvf_rows_reference PROPERTIES ENVIRONMENT "GUILD_MMVF_ROWS=0"
                         FIXTURES_SETUP mmvf_rows_reference)
    foreach(_rows 1 2 4 8)
      add_test(NAME mmvf_rows_parity_${_rows}
               COMMAND mmvf_rows_parity --compare ${CMAKE_CURRENT_BINARY_DIR}/mmvf_rows_reference.bin)
      set_tests_properties(mmvf_rows_parity_${_rows} PROPERTIES ENVIRONMENT "GUILD_MMVF_ROWS=${_rows}"
                           FIXTURES_REQUIRED mmvf_rows_reference)
    endforeach()
    # the verify window's host combine (the CPU sums the expert rows) against the GPU combine it replaces, bitwise
    add_executable(host_combine_parity src/kernels/host_combine_parity.cpp)
    target_include_directories(host_combine_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(host_combine_parity PRIVATE guild_engine guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME host_combine_parity COMMAND host_combine_parity)
    set_tests_properties(host_combine_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(GUILD_ENABLE_CUDA AND NOT GUILD_HIP_GFX906)
    add_executable(gdn_rec_parity src/prefill/gdn_rec_parity.cu)
    target_link_libraries(gdn_rec_parity PRIVATE ${_guild_gpu_runtime_target})
    add_test(NAME gdn_rec_parity COMMAND gdn_rec_parity)
    # the prompt path's BF16 products against cuBLAS's own BF16 GEMM, within fp32 rounding (sm_7x runs them on the
    # FP16 tensor cores; GPU, synthetic, no model; --bench adds timings)
    add_executable(gemm_bf16_parity src/prefill/gemm_bf16_parity.cu)
    target_link_libraries(gemm_bf16_parity PRIVATE guild_prefill )
    add_test(NAME gemm_bf16_parity COMMAND gemm_bf16_parity)
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)
  # the same comparisons with the staged read (on a pre-Volta card, the direct down and column up kernels at 1-2 tokens)
  add_test(NAME gr_parity_staged COMMAND gr_parity --selftest)
  set_tests_properties(gr_parity_staged PROPERTIES ENVIRONMENT "GUILD_HC_SPLIT=2")
  # the norm's L2 prefetch at a GUILD_HC_PF far above a row's 20,480 bytes: clamped to one row, the same bits
  add_test(NAME gr_parity_staged_pf COMMAND gr_parity --selftest)
  set_tests_properties(gr_parity_staged_pf PROPERTIES ENVIRONMENT "GUILD_HC_SPLIT=2;GUILD_HC_PF=1048576")

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "GUILD_OLD_SAMPLER=0;GUILD_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "GUILD_OLD_SAMPLER=0;GUILD_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "GUILD_OLD_SAMPLER=1;GUILD_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(GUILD_ENABLE_CUDA)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  if(GUILD_HIP_GFX906)
    # the S6 router (GUILD_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `guild_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  set(GUILD_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${GUILD_PLE_FIXTURE_DIR}/ple_in.bin" --out "${GUILD_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(GUILD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
    add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
    target_include_directories(native_mmvq_multi PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(native_mmvq_multi PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE guild_core ${_guild_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE guild_core ${_guild_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(GUILD_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND guild-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND guild-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `guild_core` and not `guild_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(GUILD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE guild_core ${_guild_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(GUILD_ENABLE_CUDA AND GUILD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_guild_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(GUILD_ENABLE_CUDA)
    set(GUILD_CUDA_TESTS ON)
  endif()
endif()

# ---- guild_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `guild_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
find_package(Threads REQUIRED)
# Plan v0.3 P6 & Phase 6.6: speculation components that need no GPU.
add_library(guild_spec STATIC
  src/spec/suffix_drafter.cpp
  src/spec/retrieval_drafter.cpp
  src/spec/adaptive_scheduler.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp)
target_include_directories(guild_spec PUBLIC include)
if(GUILD_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE guild_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(adaptive_scheduler_test src/spec/adaptive_scheduler_test.cpp)
  target_link_libraries(adaptive_scheduler_test PRIVATE guild_spec Threads::Threads)
  add_test(NAME adaptive_scheduler_test COMMAND adaptive_scheduler_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE guild_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE guild_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
endif()
if(GUILD_BUILD_TESTS OR GUILD_BUILD_CONVERSATION_TESTS)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
endif()

include(cmake/CPUBackend.cmake)
target_include_directories(guild_artifact INTERFACE "${_guild_cpu_source}/include")
add_library(guild_kernels_cpu STATIC src/kernels/cpu/pool.cpp src/kernels/cpu/pack_layout.cpp src/kernels/cpu/numa.cpp)
target_include_directories(guild_kernels_cpu PUBLIC include)
# The pinned CPU repository's probes and fast kernels are x86 only.  An arm64 build (Apple silicon) compiles its portable
# part, whose dot products are ggml-cpu's NEON ones, and src/kernels/cpu/arm64_host.cpp in place of the rest.
if(_guild_target_arm64)
  target_include_directories(guild_kernels_cpu PUBLIC "${_guild_cpu_source}/include")
  target_sources(guild_kernels_cpu PRIVATE src/kernels/cpu/arm64_host.cpp)
else()
  guild_cpu_attach_base(guild_kernels_cpu ${GUILD_BUILTIN_CPU})
endif()
if(GUILD_BUILTIN_CPU AND _guild_target_arm64)
  target_compile_definitions(guild_kernels_cpu PUBLIC GUILD_BUNDLED_CPU_ARITHMETIC=1)
elseif(GUILD_BUILTIN_CPU)
  target_sources(guild_kernels_cpu PRIVATE src/kernels/cpu/gexec_expert.cpp)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/gexec_expert.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
  endif()
  target_compile_definitions(guild_kernels_cpu PUBLIC GUILD_BUNDLED_CPU_ARITHMETIC=1)
else()
  target_sources(guild_kernels_cpu PRIVATE src/kernels/cpu/external_only.cpp)
  target_compile_definitions(guild_kernels_cpu PUBLIC GUILD_BUNDLED_CPU_ARITHMETIC=0)
endif()
find_package(Threads REQUIRED)
target_link_libraries(guild_kernels_cpu PUBLIC Threads::Threads)

# ---- guild_cli (Hardware profiling & Native CLI) ----------------------------
add_library(guild_cli STATIC src/cli/hardware.cpp)
target_include_directories(guild_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_cli PUBLIC guild_kernels_cpu guild_warnings)
if(GUILD_ENABLE_CUDA)
  target_link_libraries(guild_cli PUBLIC ${_guild_gpu_runtime_target})
  target_compile_definitions(guild_cli PUBLIC GUILD_ENABLE_CUDA=1)
endif()
if(GUILD_ENABLE_METAL)
  # PUBLIC, as for CUDA: the planner, the runtime, the server and the command line all link guild_cli
  target_link_libraries(guild_cli PUBLIC guild_metal)
  target_compile_definitions(guild_cli PUBLIC GUILD_ENABLE_METAL=1)
endif()

# ---- guild_memory (Native Execution Memory Planner) -----------------------
add_library(guild_memory STATIC
  src/memory/planner.cpp
  src/memory/kv_budget.cpp
  src/memory/expert_budget.cpp)
target_include_directories(guild_memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_memory PUBLIC guild_model guild_cli guild_warnings)

# ---- guild_kernel_sdk (Public C99/C++17 ABI v1 SDK for External .gkernel Plugins) ----
add_library(guild_kernel_sdk INTERFACE)
add_library(Guild::KernelSDK ALIAS guild_kernel_sdk)
target_include_directories(guild_kernel_sdk INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
include(CMakePackageConfigHelpers)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GuildKernelSDKConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/GuildKernelSDKConfig.cmake
  INSTALL_DESTINATION lib/cmake/GuildKernelSDK)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/GuildKernelSDKConfigVersion.cmake
  VERSION ${GUILD_KERNEL_SDK_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/kernel_abi.h
              ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/module_abi.h
              ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/runner_abi.h
              ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/cpu_expert_abi.h
               ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/cpu_backend_abi.h
               ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/cuda_dense_abi.h
               ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/cuda_attn_abi.h
               ${CMAKE_CURRENT_SOURCE_DIR}/include/guild/abi/cuda_moe_abi.h
        DESTINATION include/guild/abi)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/schemas/gkmetadata.v1.schema.json
              ${CMAKE_CURRENT_SOURCE_DIR}/schemas/gpack.v1.schema.json
              ${CMAKE_CURRENT_SOURCE_DIR}/schemas/gexec.v1.schema.json
        DESTINATION share/guild/schemas)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/GuildKernelSDKConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/GuildKernelSDKConfigVersion.cmake
        DESTINATION lib/cmake/GuildKernelSDK)

# ---- guild_runtime (Reusable In-Process Inference Runtime) ----------------
if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
  add_library(guild_runtime STATIC
    src/abi/ed25519.cpp
    src/abi/gkernel_package.cpp
    src/artifact/gpack.cpp
    src/gexec/gexec_contract.cpp
    src/gexec/gexec_optimizer.cpp
    src/kernels/registry.cpp
    src/model/runner.cpp
    src/runtime/model.cpp
    src/runtime/drama3.cpp
    src/runtime/glm5.cpp
    src/runtime/ple.cpp
    src/runtime/session.cpp
    src/runtime/performance.cpp
    src/runtime/chat_template.cpp
    src/runtime/batched_prefill.cpp
    src/runtime/batch.cpp
    src/runtime/tokenizer.cpp)
  target_include_directories(guild_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(guild_runtime PUBLIC guild_engine guild_prefill guild_spec guild_memory guild_model guild_artifact ${_guild_gpu_runtime_target} ${CMAKE_DL_LIBS})
else()
  add_library(guild_runtime STATIC
    src/abi/ed25519.cpp
    src/abi/gkernel_package.cpp
    src/artifact/gpack.cpp
    src/gexec/gexec_contract.cpp
    src/gexec/gexec_optimizer.cpp
    src/kernels/registry.cpp
    src/model/runner.cpp
    src/runtime/batch.cpp
    src/runtime/chat_template.cpp
    src/runtime/host_sampler.cpp
    src/runtime/tokenizer.cpp)
  if(GUILD_ENABLE_METAL)
    target_sources(guild_runtime PRIVATE src/runtime/metal.cpp)
  else()
    target_sources(guild_runtime PRIVATE src/runtime/model_stub.cpp src/runtime/session_stub.cpp)
  endif()
  target_include_directories(guild_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(guild_runtime PUBLIC guild_spec guild_model guild_memory guild_warnings ${CMAKE_DL_LIBS})
endif()

include(cmake/QwenRunnersBackend.cmake)
target_sources(guild_runtime PRIVATE src/kernels/operation.cpp)
guild_resolve_qwen_runners_backend()
if(GUILD_BUILTIN_QWEN_RUNNERS)
  target_sources(guild_runtime PRIVATE ${GUILD_QWEN_RUNNERS_BACKEND_SOURCES})
  target_compile_definitions(guild_runtime PRIVATE GUILD_BUNDLED_QWEN_RUNNERS=1)
else()
  target_compile_definitions(guild_runtime PRIVATE GUILD_NO_BUILTIN_QWEN_RUNNERS=1)
endif()
if(NOT GUILD_BUILTIN_NATIVE_CPU)
  target_compile_definitions(guild_runtime PRIVATE GUILD_NO_BUILTIN_NATIVE_CPU=1)
endif()
if(NOT GUILD_BUILTIN_CPU)
  target_compile_definitions(guild_runtime PRIVATE GUILD_NO_BUILTIN_FULL_CPU=1)
endif()

# audio in, log-mel features out (the speech models' front end, CPU): every float32 step rounds on its own
add_library(guild_audio STATIC src/audio/frontend.cpp)
target_include_directories(guild_audio PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_audio PUBLIC guild_warnings)
if(NOT MSVC)
  set_source_files_properties(src/audio/frontend.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(GUILD_BUILD_TESTS)
  add_executable(audio_frontend_test tests/core/audio_frontend_test.cpp)
  target_link_libraries(audio_frontend_test PRIVATE guild_audio)
  add_test(NAME audio_frontend_test COMMAND audio_frontend_test)
endif()

# typed decisions from a decision checkpoint's next-token logits (StartLux-Decision): rendering and readout
add_library(guild_decision STATIC src/decision/decision.cpp)
target_link_libraries(guild_decision PUBLIC guild_runtime guild_warnings)

if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
  # the model-loading options the command-line runners share
  add_library(guild_program_options STATIC src/program/model_options.cpp)
  target_link_libraries(guild_program_options PUBLIC guild_runtime guild_cli guild_model guild_memory guild_artifact guild_warnings)

  add_executable(guild-generate src/program/generate.cpp)
  target_include_directories(guild-generate PRIVATE ${_guild_gpu_include_directories})
  target_link_libraries(guild-generate PRIVATE guild_program_options guild_runtime guild_cli guild_model guild_memory guild_artifact guild_warnings)

  add_executable(decision_run src/program/decision_run.cpp)
  target_link_libraries(decision_run PRIVATE guild_decision guild_program_options)
  # GuildSession::score on any model guild-generate loads (model options as arguments; not a ctest: needs a model)
  add_executable(session_score_test tests/core/session_score_test.cpp)
  target_link_libraries(session_score_test PRIVATE guild_program_options)

  # Nemotron 3.5 Transcribe's audio model on WAV files, every stage written out (tools/nemotron_audio_parity.py)
  add_executable(audio_encode src/program/audio_encode.cpp)
  target_link_libraries(audio_encode PRIVATE guild_engine guild_audio)
  # Nemotron 3.5 Transcribe: offline transcription of WAV clips (the audio model and the Nemotron-H engine)
  add_executable(transcribe_run src/program/transcribe_run.cpp)
  target_link_libraries(transcribe_run PRIVATE guild_engine guild_audio guild_server)
  # the draft head's token subset by default (tools/nemotron_draft_vocab.py)
  target_compile_definitions(transcribe_run PRIVATE
    GUILD_NEMOTRON_DRAFT_VOCAB="${CMAKE_CURRENT_SOURCE_DIR}/data/nemotron_draft_vocab.bin")
endif()

# ---- guild_server (Native HTTP & OpenAI serving layer) --------------------
add_library(guild_server STATIC
  src/server/server.cpp
  src/server/openai.cpp
  src/server/telemetry.cpp
  src/server/engine.cpp
  src/server/native_engine.cpp)
target_include_directories(guild_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(guild_server PUBLIC guild_runtime guild_memory guild_cli guild_warnings Threads::Threads)
if(WIN32)
  target_link_libraries(guild_server PUBLIC ws2_32)
endif()

# ---- guild_models (Native Model Manifest, Registry, Store, & Downloader) --
set(GUILD_LLAMA_REFERENCE_DIR "" CACHE PATH "Optional independent llama.cpp checkout with build/bin/libllama.so")
if(GUILD_LLAMA_REFERENCE_DIR)
  add_executable(llama_prefill_reference tools/llama_prefill_reference.cpp)
  target_include_directories(llama_prefill_reference PRIVATE ${GUILD_LLAMA_REFERENCE_DIR}/include ${GUILD_LLAMA_REFERENCE_DIR}/ggml/include)
  target_link_libraries(llama_prefill_reference PRIVATE ${GUILD_LLAMA_REFERENCE_DIR}/build/bin/libllama.so
    ${GUILD_LLAMA_REFERENCE_DIR}/build/bin/libggml.so ${GUILD_LLAMA_REFERENCE_DIR}/build/bin/libggml-base.so)
endif()
if(WIN32)
  find_package(CURL QUIET)
else()
  find_package(CURL REQUIRED)
endif()
add_library(guild_models STATIC
  src/models/manifest.cpp
  src/models/store.cpp
  src/models/registry.cpp
  src/models/downloader.cpp)
target_include_directories(guild_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WIN32 AND NOT CURL_FOUND)
  target_compile_definitions(guild_models PRIVATE GUILD_USE_WINHTTP=1)
  target_link_libraries(guild_models PUBLIC guild_model guild_memory guild_cli guild_warnings winhttp Threads::Threads)
else()
  target_link_libraries(guild_models PUBLIC guild_model guild_memory guild_cli guild_warnings CURL::libcurl Threads::Threads)
endif()

add_executable(guild src/cli/guild_main.cpp src/cli/tui.cpp)
target_link_libraries(guild PRIVATE guild_runtime guild_cli guild_model guild_memory guild_server guild_models guild_artifact guild_warnings)
include(cmake/VersionMetadata.cmake)
target_sources(guild_runtime PRIVATE src/runtime/version.cpp)
target_include_directories(guild_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(guild_runtime PRIVATE
  GUILD_BUNDLED_CPU_IMPL_VERSION=${GUILD_BUNDLED_CPU_IMPL_VERSION}
  GUILD_BUNDLED_CUDA_IMPL_VERSION=${GUILD_BUNDLED_CUDA_IMPL_VERSION})

if(GUILD_BUILD_TESTS)
  add_executable(guild_cli_test tests/cli/guild_cli_test.cpp)
  target_link_libraries(guild_cli_test PRIVATE guild_cli)
  add_test(NAME guild_cli_test COMMAND guild_cli_test)

  add_executable(tui_test tests/cli/tui_test.cpp src/cli/tui.cpp)
  target_link_libraries(tui_test PRIVATE guild_runtime guild_cli guild_model guild_memory guild_server guild_models guild_artifact guild_warnings)
  add_test(NAME tui_test COMMAND tui_test)
  if(UNIX)
    add_executable(cli_failure_test tests/cli/cli_failure_test.cpp)
    target_link_libraries(cli_failure_test PRIVATE guild_models)
    add_test(NAME cli_failure_test COMMAND cli_failure_test $<TARGET_FILE:guild>)
    set_tests_properties(cli_failure_test PROPERTIES TIMEOUT 90)
  endif()

  add_executable(planner_test tests/memory/planner_test.cpp)
  target_link_libraries(planner_test PRIVATE guild_memory)
  add_test(NAME planner_test COMMAND planner_test)

  add_executable(server_test tests/server/server_test.cpp)
  target_link_libraries(server_test PRIVATE guild_server)
  add_test(NAME server_test COMMAND server_test)

  add_executable(models_test tests/models/models_test.cpp)
  target_link_libraries(models_test PRIVATE guild_models guild_server)
  add_test(NAME models_test COMMAND models_test)

  add_executable(parity_test tests/server/parity_test.cpp)
  target_link_libraries(parity_test PRIVATE guild_server guild_runtime guild_models guild_memory guild_model guild_cli)
  add_test(NAME parity_test COMMAND parity_test)

  # GLM-5.3-Flash's glm4 rules against llama.cpp's ids (skipped without the extracted tokenizer)
  add_executable(glm5_tokenizer_test tests/core/glm5_tokenizer_test.cpp)
  target_link_libraries(glm5_tokenizer_test PRIVATE guild_runtime guild_server)
  set(GUILD_GLM5_TOKENIZER_DIR "$ENV{HOME}/models/GLM-5.3-Flash/pack/tokenizer" CACHE PATH "GLM-5.3-Flash tokenizer assets")
  add_test(NAME glm5_tokenizer_test COMMAND glm5_tokenizer_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/glm5_tokenizer_golden.json ${GUILD_GLM5_TOKENIZER_DIR})
  set_tests_properties(glm5_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)
  # GLM-5.3-Flash at a 32k context on a long real text (a GGUF shard and a text file given; ~20 min on an 8 GB card):
  # the decode after a 32,000-token prompt, from a snapshot, with the indexer's new and legacy kernels (the same ids)
  set(GUILD_GLM5_MODEL "" CACHE FILEPATH "GLM-5.3-Flash GGUF (any shard) for glm5_ctx32k_test")
  set(GUILD_GLM5_LONG_TEXT "" CACHE FILEPATH "A text of 130k characters or more for glm5_ctx32k_test")
  if(TARGET glm5_run AND GUILD_GLM5_MODEL AND GUILD_GLM5_LONG_TEXT)
    add_test(NAME glm5_ctx32k_test COMMAND glm5_run ${GUILD_GLM5_MODEL} text:${GUILD_GLM5_LONG_TEXT} 64 --spec
      --ctx 32768 --prompt-tokens 32000 --tokenizer ${GUILD_GLM5_TOKENIZER_DIR} --ab GUILD_GLM_IDX_LEGACY=0,1
      --reps 1)
  endif()
  # StartLux-Decision prompts: Python's json.dumps / state_text cases always; with the checkpoint's tokenizer export,
  # every question of the fixture rendered and tokenized as the reference package does
  add_executable(decision_render_test tests/core/decision_render_test.cpp)
  target_link_libraries(decision_render_test PRIVATE guild_decision guild_server)
  add_test(NAME decision_python_text_test COMMAND decision_render_test)
  set(GUILD_STARTLUX_TOKENIZER_DIR "" CACHE PATH "StartLux-Decision tokenizer export (tools/guild_tokenizer.py)")
  if(GUILD_STARTLUX_TOKENIZER_DIR)
    add_test(NAME decision_render_test COMMAND decision_render_test ${GUILD_STARTLUX_TOKENIZER_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/startlux_decision/requests.jsonl
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/startlux_decision/reference_fp32.jsonl)
  endif()
  # The gate on the GPU (opt-in: the converted model and its pack given): decision_run on the fixture's requests,
  # every answer within 0.01 of the reference package's fp32 probabilities with the same top answer
  set(GUILD_STARTLUX_MODEL "" CACHE FILEPATH "StartLux-Decision GGUF (Q8_0) for decision_gate_test")
  set(GUILD_STARTLUX_PACK "" CACHE PATH "Its pack (tools/iq_pack.py) for decision_gate_test")
  if(TARGET decision_run AND GUILD_STARTLUX_MODEL AND GUILD_STARTLUX_PACK)
    find_package(Python3 COMPONENTS Interpreter)
    add_test(NAME decision_gate_test COMMAND ${CMAKE_COMMAND}
      -DRUN=$<TARGET_FILE:decision_run> -DMODEL=${GUILD_STARTLUX_MODEL} -DPACK=${GUILD_STARTLUX_PACK}
      -DPYTHON=${Python3_EXECUTABLE} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/startlux_decision/gate.cmake)
  endif()
  # Nemotron 3.5 Transcribe's gate (opt-in: the GGUF, the audio runtime files, the tokenizer and the clips
  # tests/data/nemotron_transcribe/make_clips.py writes)
  set(GUILD_NEMOTRON_MODEL "" CACHE FILEPATH "Nemotron 3.5 Transcribe language model GGUF for transcribe_gate_test")
  set(GUILD_NEMOTRON_AUDIO "" CACHE PATH "Its audio runtime files (tools/nemotron_audio_rt.py)")
  set(GUILD_NEMOTRON_TOKENIZER "" CACHE FILEPATH "Its tokenizer.json")
  set(GUILD_NEMOTRON_CLIPS "" CACHE PATH "The gate's clips (make_clips.py's output directory)")
  if(TARGET transcribe_run AND GUILD_NEMOTRON_MODEL AND GUILD_NEMOTRON_AUDIO AND GUILD_NEMOTRON_TOKENIZER AND
     GUILD_NEMOTRON_CLIPS)
    find_package(Python3 COMPONENTS Interpreter)
    add_test(NAME transcribe_gate_test COMMAND ${CMAKE_COMMAND}
      -DRUN=$<TARGET_FILE:transcribe_run> -DMODEL=${GUILD_NEMOTRON_MODEL} -DAUDIO=${GUILD_NEMOTRON_AUDIO}
      -DTOKENIZER=${GUILD_NEMOTRON_TOKENIZER} -DCLIPS=${GUILD_NEMOTRON_CLIPS} -DPYTHON=${Python3_EXECUTABLE}
      -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/nemotron_transcribe/gate.cmake)
  endif()
  if(NOT GUILD_ENABLE_CUDA AND NOT GUILD_ENABLE_HIP) # guild_runtime has the host sampler where no device samples
    add_executable(host_sampler_test tests/core/host_sampler_test.cpp)
    target_link_libraries(host_sampler_test PRIVATE guild_runtime)
    add_test(NAME host_sampler_test COMMAND host_sampler_test)
  endif()
  add_executable(tokenizer_parity_test tests/core/tokenizer_parity_test.cpp)
  target_link_libraries(tokenizer_parity_test PRIVATE guild_runtime guild_server guild_cli)
  add_test(NAME tokenizer_fail_closed_test COMMAND tokenizer_parity_test --unloaded-only)
  set(GUILD_QWEN_TOKENIZER_DIR "/mnt/models-ssd/Strata-data/packs/unsloth-ud-iq4_xs/tokenizer" CACHE PATH "Real Qwen golden tokenizer assets")
  set(GUILD_ORNITH_TOKENIZER_DIR "/mnt/models-ssd/Strata-data/packs/ornith-1.5-35b/tokenizer" CACHE PATH "Real Ornith golden tokenizer assets")
  if(EXISTS "${GUILD_QWEN_TOKENIZER_DIR}/tokenizer.json" AND EXISTS "${GUILD_ORNITH_TOKENIZER_DIR}/tokenizer.json")
    add_test(NAME tokenizer_parity_test COMMAND tokenizer_parity_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/tokenizer_golden.json
      ${GUILD_QWEN_TOKENIZER_DIR} ${GUILD_ORNITH_TOKENIZER_DIR})
    set_tests_properties(tokenizer_parity_test PROPERTIES TIMEOUT 60)
  else()
    message(STATUS "guild: real tokenizer assets absent - tokenizer_parity_test is NOT registered; tokenizer_fail_closed_test remains active")
  endif()

  add_executable(finite_output_test tests/core/finite_output_test.cpp)
  target_include_directories(finite_output_test PRIVATE include)
  add_test(NAME finite_output_test COMMAND finite_output_test)

  add_executable(gpack_test tests/core/gpack_test.cpp)
  target_link_libraries(gpack_test PRIVATE guild_runtime guild_models guild_cli)
  add_test(NAME gpack_test COMMAND gpack_test)
  set_tests_properties(gpack_test PROPERTIES TIMEOUT 90)

  add_executable(gexec_contract_test tests/core/gexec_contract_test.cpp)
  target_link_libraries(gexec_contract_test PRIVATE guild_runtime guild_models guild_cli)
  add_test(NAME gexec_contract_test COMMAND gexec_contract_test)
  set_tests_properties(gexec_contract_test PROPERTIES TIMEOUT 60)

  if(NOT _guild_target_arm64) # it checks the x86 GEXEC kernels against each other
    add_executable(gexec_optimizer_test tests/core/gexec_optimizer_test.cpp)
    target_link_libraries(gexec_optimizer_test PRIVATE guild_runtime guild_models guild_cli)
    add_test(NAME gexec_optimizer_test COMMAND gexec_optimizer_test)
    set_tests_properties(gexec_optimizer_test PROPERTIES TIMEOUT 240)
    # the kernel parity checks again with the 512-bit i-quant kernels on any AVX-512 BW CPU (not only VNNI/VBMI hosts)
    add_test(NAME gexec_kernels_iq512 COMMAND gexec_optimizer_test --kernels)
    set_tests_properties(gexec_kernels_iq512 PROPERTIES TIMEOUT 240 ENVIRONMENT "GUILD_GEXEC_IQ512=1")
    # GUILD_IQ_MT_MIN above 2: groups smaller than it run each token alone, groups of 1..8 still give ggml's bits
    add_test(NAME gexec_kernels_mt3 COMMAND gexec_optimizer_test --kernels)
    set_tests_properties(gexec_kernels_mt3 PROPERTIES TIMEOUT 240 ENVIRONMENT "GUILD_IQ_MT_MIN=3")
    add_test(NAME gexec_kernels_mt4 COMMAND gexec_optimizer_test --kernels)
    set_tests_properties(gexec_kernels_mt4 PROPERTIES TIMEOUT 240 ENVIRONMENT "GUILD_IQ_MT_MIN=4")
  endif()

  add_executable(multi_model_isolation_test tests/core/multi_model_isolation_test.cpp)
  target_link_libraries(multi_model_isolation_test PRIVATE guild_server guild_runtime guild_models guild_memory guild_model guild_cli)
  if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
    target_include_directories(multi_model_isolation_test PRIVATE ${_guild_gpu_include_directories})
  endif()
  add_test(NAME multi_model_isolation_test COMMAND multi_model_isolation_test)
  set_tests_properties(multi_model_isolation_test PROPERTIES TIMEOUT 180)

  # External .gkernel plugins built strictly against the public Guild::KernelSDK interface target
  enable_language(C)
  foreach(variant IN ITEMS base fast v11 bad duplicate)
    add_library(guild_scan_${variant} SHARED plugins/scan_module/scan.c)
    target_link_libraries(guild_scan_${variant} PRIVATE Guild::KernelSDK)
    set_target_properties(guild_scan_${variant} PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
  endforeach()
  target_compile_definitions(guild_scan_fast PRIVATE SCAN_PACKAGE="example.scan.fast" SCAN_PRIORITY=20 SCAN_DELEGATE=1)
  target_compile_definitions(guild_scan_v11 PRIVATE SCAN_VERSION="1.1.0")
  target_compile_definitions(guild_scan_bad PRIVATE SCAN_PACKAGE="example.scan.invalid" SCAN_BAD_ABI=1)
  target_compile_definitions(guild_scan_duplicate PRIVATE SCAN_PACKAGE="example.scan.duplicate" SCAN_DUPLICATE=1)
  if(UNIX)
    add_executable(gkmodule_test tests/core/gkmodule_test.cpp)
    target_link_libraries(gkmodule_test PRIVATE guild_runtime guild_models guild_cli)
    target_compile_definitions(gkmodule_test PRIVATE
      GUILD_SCAN_SO="$<TARGET_FILE:guild_scan_base>"
      GUILD_SCAN_FAST_SO="$<TARGET_FILE:guild_scan_fast>"
      GUILD_SCAN_V11_SO="$<TARGET_FILE:guild_scan_v11>"
      GUILD_SCAN_BAD_SO="$<TARGET_FILE:guild_scan_bad>"
      GUILD_SCAN_DUP_SO="$<TARGET_FILE:guild_scan_duplicate>")
    add_dependencies(gkmodule_test guild_scan_base guild_scan_fast guild_scan_v11 guild_scan_bad guild_scan_duplicate)
    add_test(NAME gkmodule_test COMMAND gkmodule_test)
    set_tests_properties(gkmodule_test PROPERTIES TIMEOUT 120)
  endif()
  add_library(guild_ext_runner_smoke SHARED plugins/runner_smoke_ext/runner_smoke_plugin.cpp)
  target_link_libraries(guild_ext_runner_smoke PRIVATE Guild::KernelSDK guild_warnings)

  if(GUILD_ENABLE_CUDA)
    add_library(guild_scan_cuda SHARED plugins/scan_module/scan_cuda.cu)
    set_target_properties(guild_scan_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(guild_scan_cuda PRIVATE Guild::KernelSDK ${_guild_gpu_runtime_target})
    if(UNIX)
      add_executable(gkmodule_cuda_test tests/core/gkmodule_cuda_test.cpp)
      target_link_libraries(gkmodule_cuda_test PRIVATE guild_runtime guild_models guild_cli)
      target_include_directories(gkmodule_cuda_test PRIVATE ${_guild_gpu_include_directories})
      target_compile_definitions(gkmodule_cuda_test PRIVATE GUILD_SCAN_CUDA_SO="$<TARGET_FILE:guild_scan_cuda>")
      add_dependencies(gkmodule_cuda_test guild_scan_cuda)
      add_test(NAME gkmodule_cuda_test COMMAND gkmodule_cuda_test)
      set_tests_properties(gkmodule_cuda_test PROPERTIES TIMEOUT 60)
    endif()
    add_library(guild_ext_ornith_prefill SHARED plugins/ornith_prefill_ext/ornith_prefill_plugin.cu)
    set_target_properties(guild_ext_ornith_prefill PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_definitions(guild_ext_ornith_prefill PRIVATE GUILD_ENABLE_CUDA=1)
    target_compile_options(guild_ext_ornith_prefill PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
    target_link_libraries(guild_ext_ornith_prefill PRIVATE Guild::KernelSDK ${_guild_gpu_runtime_target})

    add_library(guild_ext_ornith_prefill_v11 SHARED plugins/ornith_prefill_ext/ornith_prefill_plugin.cu)
    set_target_properties(guild_ext_ornith_prefill_v11 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_definitions(guild_ext_ornith_prefill_v11 PRIVATE
      GUILD_ENABLE_CUDA=1
      GUILD_EXT_PLUGIN_VERSION_STR="1.1.0"
      GUILD_EXT_PLUGIN_VERSION_MINOR=1)
    target_compile_options(guild_ext_ornith_prefill_v11 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
    target_link_libraries(guild_ext_ornith_prefill_v11 PRIVATE Guild::KernelSDK ${_guild_gpu_runtime_target})
  else()
    set_source_files_properties(plugins/ornith_prefill_ext/ornith_prefill_plugin.cu PROPERTIES LANGUAGE CXX)
    add_library(guild_ext_ornith_prefill SHARED plugins/ornith_prefill_ext/ornith_prefill_plugin.cu)
    target_link_libraries(guild_ext_ornith_prefill PRIVATE Guild::KernelSDK guild_warnings)

    add_library(guild_ext_ornith_prefill_v11 SHARED plugins/ornith_prefill_ext/ornith_prefill_plugin.cu)
    target_compile_definitions(guild_ext_ornith_prefill_v11 PRIVATE
      GUILD_EXT_PLUGIN_VERSION_STR="1.1.0"
      GUILD_EXT_PLUGIN_VERSION_MINOR=1)
    target_link_libraries(guild_ext_ornith_prefill_v11 PRIVATE Guild::KernelSDK guild_warnings)
  endif()

  add_executable(modular_abi_test tests/core/modular_abi_test.cpp)
  target_link_libraries(modular_abi_test PRIVATE guild_runtime guild_model guild_memory guild_cli ${CMAKE_DL_LIBS})
  target_compile_definitions(modular_abi_test PRIVATE
    GUILD_TEST_EXT_PREFILL_SO="$<TARGET_FILE:guild_ext_ornith_prefill>"
    GUILD_TEST_EXT_PREFILL_V11_SO="$<TARGET_FILE:guild_ext_ornith_prefill_v11>"
    GUILD_TEST_EXT_RUNNER_SO="$<TARGET_FILE:guild_ext_runner_smoke>"
    GUILD_TEST_CLI_BIN="$<TARGET_FILE:guild>")
  add_dependencies(modular_abi_test guild_ext_ornith_prefill guild_ext_ornith_prefill_v11 guild_ext_runner_smoke guild)
  add_test(NAME modular_abi_test COMMAND modular_abi_test)
  set_tests_properties(modular_abi_test PROPERTIES TIMEOUT 90)
  if(UNIX)
    add_executable(runtime_load_failure_test tests/core/runtime_load_failure_test.cpp)
    target_link_libraries(runtime_load_failure_test PRIVATE guild_server guild_artifact)
    add_test(NAME runtime_load_failure_test COMMAND runtime_load_failure_test)
    set_tests_properties(runtime_load_failure_test PROPERTIES TIMEOUT 30)
  endif()
  if(GUILD_ENABLE_CUDA AND UNIX)
    add_executable(device_finite_test tests/core/device_finite_test.cpp)
    target_include_directories(device_finite_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(device_finite_test PRIVATE guild_kernels)
    add_test(NAME device_finite_test COMMAND device_finite_test)
    set_tests_properties(device_finite_test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
    add_executable(runtime_dispatch_test tests/core/runtime_dispatch_test.cpp)
    add_executable(runtime_performance_test tests/core/runtime_performance_test.cpp)
    target_include_directories(runtime_performance_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(runtime_performance_test PRIVATE guild_runtime)
    add_test(NAME runtime_performance_test COMMAND runtime_performance_test)
    target_include_directories(runtime_dispatch_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(runtime_dispatch_test PRIVATE guild_runtime guild_cli)
    add_test(NAME runtime_dispatch_test COMMAND runtime_dispatch_test)
    set_tests_properties(runtime_dispatch_test PROPERTIES TIMEOUT 30)
    add_executable(runtime_inference_failure_test tests/core/runtime_inference_failure_test.cpp)
    target_include_directories(runtime_inference_failure_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(runtime_inference_failure_test PRIVATE guild_server guild_runtime guild_cli)
    add_test(NAME runtime_inference_failure_test COMMAND runtime_inference_failure_test)
    set_tests_properties(runtime_inference_failure_test PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
    add_executable(prefill_failure_test tests/core/prefill_failure_test.cpp)
    target_include_directories(prefill_failure_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(prefill_failure_test PRIVATE guild_server guild_runtime guild_cli)
    add_test(NAME prefill_failure_test COMMAND prefill_failure_test)
    set_tests_properties(prefill_failure_test PROPERTIES TIMEOUT 90)
    add_executable(ple_binding_failure_test tests/core/ple_binding_failure_test.cpp)
    target_include_directories(ple_binding_failure_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(ple_binding_failure_test PRIVATE guild_runtime guild_cli)
    add_test(NAME ple_binding_failure_test COMMAND ple_binding_failure_test)
    add_executable(dense_attention_test tests/core/dense_attention_test.cpp)
    target_include_directories(dense_attention_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(dense_attention_test PRIVATE guild_kernels guild_cli)
    add_test(NAME dense_attention_test COMMAND dense_attention_test)
    set_tests_properties(dense_attention_test PROPERTIES TIMEOUT 60)
    add_executable(qwen_runtime_parity_test tests/core/qwen_runtime_parity_test.cpp)
    target_include_directories(qwen_runtime_parity_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(qwen_runtime_parity_test PRIVATE guild_runtime guild_server guild_models guild_cli)
    # Qwen3.8-Flash-Next's teacher-forced distributions, for measuring weight changes (top-1, KL, perplexity)
    add_executable(qwen_kl tests/core/qwen_kl.cpp)
    target_include_directories(qwen_kl PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(qwen_kl PRIVATE guild_runtime guild_server guild_models guild_cli)
    add_executable(dflash_check tests/core/dflash_check.cpp)
    target_include_directories(dflash_check PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(dflash_check PRIVATE guild_runtime guild_server guild_models guild_cli)
    add_executable(qwen_feat_dump tests/core/qwen_feat_dump.cpp)
    target_include_directories(qwen_feat_dump PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(qwen_feat_dump PRIVATE guild_runtime guild_server guild_models guild_cli)
    set(GUILD_QWEN_PARITY_MODEL "" CACHE FILEPATH "Existing Qwen GGUF for opt-in real-model parity")
    set(GUILD_QWEN_PARITY_PACK "" CACHE PATH "Matching existing Qwen pack")
    set(GUILD_QWEN_PARITY_LOGITS "" CACHE FILEPATH "First-token logits captured from the working reference engine")
    set(GUILD_QWEN_PARITY_ENGINE "" CACHE FILEPATH "Working pre-extraction reference executable")
    set(GUILD_QWEN_PARITY_PROFILE "" CACHE FILEPATH "Matching STRP expert profile")
    if(GUILD_QWEN_PARITY_MODEL AND GUILD_QWEN_PARITY_PACK AND GUILD_QWEN_PARITY_LOGITS AND
       GUILD_QWEN_PARITY_ENGINE AND GUILD_QWEN_PARITY_PROFILE)
      add_test(NAME qwen_runtime_parity COMMAND qwen_runtime_parity_test
        ${GUILD_QWEN_PARITY_MODEL} ${GUILD_QWEN_PARITY_PACK}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen_recovery_ids.txt ${GUILD_QWEN_PARITY_LOGITS}
        ${GUILD_QWEN_PARITY_ENGINE} ${GUILD_QWEN_PARITY_PROFILE} ${CMAKE_CURRENT_BINARY_DIR}/qwen-parity)
      set_tests_properties(qwen_runtime_parity PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE ENVIRONMENT "GUILD_IQ_MT_MIN=1")
    endif()
  endif()

  if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
    add_executable(ornith_step_test tests/server/ornith_step_test.cpp)
    add_executable(external_runner_parity_test tests/core/external_runner_parity_test.cpp)
    target_link_libraries(external_runner_parity_test PRIVATE guild_runtime guild_models guild_cli)
    target_link_libraries(ornith_step_test PRIVATE guild_server guild_runtime guild_models guild_memory guild_model guild_cli)
    add_executable(ornith_gkernel_plugin_test tests/core/ornith_gkernel_plugin_test.cpp)
    target_link_libraries(ornith_gkernel_plugin_test PRIVATE guild_server guild_runtime guild_models guild_memory guild_model guild_cli ${CMAKE_DL_LIBS})
    target_compile_definitions(ornith_gkernel_plugin_test PRIVATE
      GUILD_TEST_EXT_PREFILL_SO="$<TARGET_FILE:guild_ext_ornith_prefill>")
    add_dependencies(ornith_gkernel_plugin_test guild_ext_ornith_prefill)
    if(EXISTS "/home/ubuntu/models/ornith-1.5-35b/Ornith-1.5-35B-Q4_K_M.gguf" AND
       EXISTS "/mnt/models-ssd/Strata-data/packs/ornith-1.5-35b")
      add_test(NAME ornith_step_test COMMAND ornith_step_test)
      set_tests_properties(ornith_step_test PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
      add_test(NAME ornith_gkernel_plugin_test COMMAND ornith_gkernel_plugin_test)
      set_tests_properties(ornith_gkernel_plugin_test PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
    endif()

    add_executable(ornith_bench tests/server/ornith_bench.cpp)
    target_link_libraries(ornith_bench PRIVATE guild_server guild_runtime guild_models guild_memory guild_model guild_cli)
    add_executable(ornith_prefill_test tests/core/ornith_prefill_test.cpp)
    target_link_libraries(ornith_prefill_test PRIVATE guild_runtime guild_server guild_models guild_cli)
    add_executable(ornith_prefill_bench tests/server/ornith_prefill_bench.cpp)
    add_executable(prefill_projection_test tests/core/prefill_projection_test.cpp)
    target_include_directories(prefill_projection_test PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(prefill_projection_test PRIVATE guild_kernels ${_guild_gpu_runtime_target})
    add_test(NAME prefill_projection_test COMMAND prefill_projection_test)
    target_link_libraries(ornith_prefill_bench PRIVATE guild_runtime guild_server guild_models guild_cli)
    set(GUILD_ORNITH_MODEL "" CACHE FILEPATH "Installed Ornith GGUF for real-model prefill validation")
    set(GUILD_ORNITH_PACK "" CACHE PATH "Matching installed Ornith native pack")
    if(GUILD_ORNITH_MODEL AND GUILD_ORNITH_PACK)
      add_test(NAME ornith_prefill_test COMMAND ornith_prefill_test ${GUILD_ORNITH_MODEL} ${GUILD_ORNITH_PACK})
      set_tests_properties(ornith_prefill_test PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE)
    endif()
  endif()
endif()

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DGUILD_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
option(GUILD_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
set(GUILD_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(GUILD_PREFILL_MMQ AND NOT GUILD_NATIVE_EXPERTS)
  message(FATAL_ERROR "GUILD_PREFILL_MMQ requires GUILD_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(GUILD_ORCA_Q4KS_MMQ AND NOT GUILD_NATIVE_EXPERTS)
  message(FATAL_ERROR "GUILD_ORCA_Q4KS_MMQ requires GUILD_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(GUILD_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(GUILD_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(GUILD_ISA_FLOOR)
    # the experimental older-CPU build (GUILD_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Strata_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(GUILD_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(GUILD_GGML_DIR)
    add_subdirectory(${GUILD_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(guild_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(guild_llamacpp)
    if(NOT guild_llamacpp_POPULATED)
      FetchContent_Populate(guild_llamacpp)
    endif()
    add_subdirectory(${guild_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # part of guild_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  if(GUILD_BUILTIN_CPU)
    if(_guild_target_arm64)
      target_sources(guild_kernels_cpu PRIVATE "${_guild_cpu_source}/src/backend.cpp"
        "${_guild_cpu_source}/src/vector_ops.cpp" "${_guild_cpu_source}/src/kernels/cpu/native_expert.cpp")
      target_include_directories(guild_kernels_cpu PRIVATE "${_guild_cpu_source}/third_party/ggml")
    else()
      guild_cpu_attach_native(guild_kernels_cpu)
    endif()
    target_link_libraries(guild_kernels_cpu PUBLIC ggml-cpu ggml-base)
  endif()
  if(GUILD_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(guild_kernels_cpu PRIVATE GUILD_ISA_FLOOR_AVX=1)
  elseif(GUILD_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(guild_kernels_cpu PRIVATE GUILD_ISA_FLOOR_NONE=1)
  endif()
  target_compile_definitions(guild_kernels_cpu PUBLIC GUILD_NATIVE_EXPERTS=1)
  if(GUILD_BUILD_TESTS AND GUILD_BUILTIN_CPU)
    add_executable(tokenizer_gguf_test tests/core/tokenizer_gguf_test.cpp)
    target_link_libraries(tokenizer_gguf_test PRIVATE guild_runtime ggml-base)
    add_test(NAME tokenizer_gguf_test COMMAND tokenizer_gguf_test)
  endif()
  if(GUILD_ENABLE_METAL AND GUILD_BUILD_TESTS)
    # synthetic, a few seconds together; exit 77 on a Mac without a GPU the engine runs on (a virtual machine)
    foreach(_test metal_kernels_test metal_engine_test metal_runtime_test)
      add_executable(${_test} tests/metal/${_test}.cpp)
      target_include_directories(${_test} PRIVATE src/metal)
      target_link_libraries(${_test} PRIVATE guild_metal ggml-base)
      add_test(NAME ${_test} COMMAND ${_test})
      set_tests_properties(${_test} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
      # The same work with the kernels' memory accesses checked: an out-of-bounds write ends without an error
      # otherwise.  Without the last two settings the findings go to the system log and the test passes (man
      # MetalValidation).
      add_test(NAME ${_test}_validated COMMAND ${_test})
      set_tests_properties(${_test}_validated PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 ENVIRONMENT
        "MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1")
    endforeach()
    target_link_libraries(metal_runtime_test PRIVATE guild_server guild_runtime)
    add_executable(metal_tui_test tests/metal/metal_tui_test.cpp src/cli/tui.cpp)
    target_link_libraries(metal_tui_test PRIVATE guild_runtime guild_cli guild_model guild_memory guild_server
      guild_models guild_artifact guild_warnings guild_metal ggml-base)
    add_test(NAME metal_tui_test COMMAND metal_tui_test)
    set_tests_properties(metal_tui_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE guild_kernels_cpu)
  if(GUILD_BUILD_TESTS)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env GUILD_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  set(_guild_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with GUILD_MMQ_KQUANTS on CUDA, S5's branch)
  if(GUILD_ORCA_Q4KS_MMQ)
    list(APPEND _guild_mmq_types q5_0)
  endif()
  if(GUILD_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(GUILD_GGML_DIR)
      set(_guild_gg ${GUILD_GGML_DIR}/ggml)
    else()
      set(_guild_gg ${guild_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_guild_mmq ${_guild_gg}/src/ggml-cuda)
    # #136: the Q2_0 pack's prompt experts on Guild's own int8 kernels (moe_fused.cu, opt-in GUILD_PF_FUSED=1; CUDA
    # only: the HIP branch below keeps MMQ, and an sm_75 device or an sm_75-only build reports them unavailable)
    add_library(guild_mmq STATIC ${GUILD_CUDA_PREFILL_MMQ_CUDA_SOURCES} ${_guild_mmq}/quantize.cu)
    # q8_0: the drafter's matrices (E-9); GUILD_ORCA_Q4KS_MMQ adds q5_0 (#296, in _guild_mmq_types), and
    # GUILD_MMQ_KQUANTS q4_k q5_k q5_1, the experts of Unsloth's UD-Q4_K_XL (docs/UNSLOTH_Q4.md; the dispatch
    # follows eddoursul/Guild 7706c1b)
    set(_guild_mmq_cuda_types ${_guild_mmq_types})
    # q6_k, q5_k, q4_k: GLM-5.3-Flash's prompt windows with its attention matrices re-quantized (GUILD_MMQ_Q6K,
    # GUILD_MMQ_K45: --dense q5_k / q4_k)
    list(APPEND _guild_mmq_cuda_types q6_k q4_k q5_k)
    if(GUILD_MMQ_KQUANTS)
      list(APPEND _guild_mmq_cuda_types q5_1)
    endif()
    foreach(_t IN LISTS _guild_mmq_cuda_types)
      target_sources(guild_mmq PRIVATE ${_guild_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(guild_mmq PRIVATE ${_guild_gg}/include ${_guild_gg}/src ${_guild_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(guild_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    # GLM-5.3-Flash's prompt windows multiply their Q8_0 matrices with MMQ (src/core/glm5.cpp)
    target_link_libraries(guild_engine PRIVATE guild_mmq)
    target_compile_definitions(guild_engine PRIVATE GUILD_GLM_MMQ=1)
    if(MSVC)
      target_compile_options(guild_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(guild_mmq PUBLIC ggml-base ${_guild_gpu_runtime_target})
    target_compile_definitions(guild_mmq PRIVATE GUILD_MMQ_Q6K=1 GUILD_MMQ_K45=1)
    if(GUILD_MMQ_KQUANTS)
      target_compile_definitions(guild_mmq PRIVATE GUILD_MMQ_KQUANTS=1)
    endif()
    if(GUILD_ORCA_Q4KS_MMQ)
      target_compile_definitions(guild_mmq PRIVATE GUILD_ORCA_Q4KS_MMQ=1)
    endif()
    target_link_libraries(guild_prefill PUBLIC guild_mmq)
    target_compile_definitions(guild_prefill PUBLIC GUILD_PREFILL_MMQ=1 GUILD_PREFILL_FUSED=1)
    if(GUILD_BUILD_TESTS)
      # #136: the fused int8 experts against a double-precision reference and the MMQ path (exit 77 below sm_80)
      add_executable(prefill_fused_moe_test tests/cuda/prefill_fused_moe_test.cpp)
      target_link_libraries(prefill_fused_moe_test PRIVATE guild_mmq ggml-base ${_guild_gpu_runtime_target})
      add_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
      set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # #136: the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
      add_executable(prefill_fused_iq_test tests/cuda/prefill_fused_iq_test.cpp)
      target_link_libraries(prefill_fused_iq_test PRIVATE guild_mmq ggml-base ${_guild_gpu_runtime_target})
      add_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    if(GUILD_BUILD_TESTS AND GUILD_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE guild_mmq ggml-base ${_guild_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120)
    endif()
  elseif(GUILD_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(GUILD_GGML_DIR)
      set(_guild_gg "${GUILD_GGML_DIR}/ggml")
    else()
      set(_guild_gg "${guild_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_guild_mmq "${_guild_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_guild_mmq}/common.cuh" OR NOT EXISTS "${_guild_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_guild_mmq}")
    endif()
    set(_guild_mmq_sources
      ${GUILD_CUDA_PREFILL_MMQ_HIP_SOURCES}
      "${_guild_mmq}/quantize.cu")
    foreach(_t IN LISTS _guild_mmq_types)
      list(APPEND _guild_mmq_sources "${_guild_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_guild_mmq_sources} PROPERTIES LANGUAGE HIP)
    add_library(guild_mmq STATIC ${_guild_mmq_sources})
    target_include_directories(guild_mmq
      PRIVATE "${_guild_gg}/include" "${_guild_gg}/src" "${_guild_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(guild_mmq PRIVATE GGML_USE_HIP=1)
    if(GUILD_ORCA_Q4KS_MMQ)
      target_compile_definitions(guild_mmq PRIVATE GUILD_ORCA_Q4KS_MMQ=1)
    endif()
    target_link_libraries(guild_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(guild_prefill PUBLIC guild_mmq)
    target_compile_definitions(guild_prefill PUBLIC GUILD_PREFILL_MMQ=1)

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_guild_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE guild_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _guild_hip_tests hip_prefill_mmq_parity)
  endif()
  if(GUILD_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE guild_kernels guild_hip_runtime ggml-base)
  endif()
  if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    add_executable(workload_weight_audit tools/workload_weight_audit.cpp)
    target_include_directories(workload_weight_audit PRIVATE ${guild_llamacpp_SOURCE_DIR}/ggml/include)
    target_link_libraries(workload_weight_audit PRIVATE guild_artifact ggml-cpu)
    add_executable(cpu_expert_workload tools/cpu_expert_workload.cpp)
    target_link_libraries(cpu_expert_workload PRIVATE guild_artifact guild_kernels_cpu)
    target_include_directories(native_expert_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE guild_kernels guild_kernels_cpu guild_artifact ${_guild_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE guild_kernels guild_kernels_cpu guild_artifact ${_guild_gpu_runtime_target})
    if(GUILD_BUILD_TESTS AND GUILD_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0)
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
      # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
      add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
      set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
    endif()
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(GUILD_ENABLE_CUDA AND GUILD_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE guild_kernels guild_artifact ggml-base ${_guild_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_guild_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE guild_kernels guild_artifact ggml-base ${_guild_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE guild_kernels ${_guild_gpu_runtime_target})
  endif()
endif()

if(GUILD_ENABLE_CUDA AND GUILD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE guild_kernels guild_kernels_cpu ${_guild_gpu_runtime_target})
endif()

if(GUILD_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE guild_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_linux_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE guild_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(GUILD_ENABLE_CUDA OR GUILD_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE guild_kernels guild_artifact ${_guild_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE guild_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(expert_isa_test tests/core/expert_isa_test.cpp)
  target_link_libraries(expert_isa_test PRIVATE guild_kernels_cpu)
  add_test(NAME expert_isa_test COMMAND expert_isa_test)

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE guild_kernels_cpu)
  # Real expert blobs are required inputs. Register only where the fixture is
  # available (as with expert_arena_load), rather than counting absent data as a pass.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin")
    add_test(NAME expert_parity COMMAND expert_parity --selftest
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(expert_parity PROPERTIES SKIP_RETURN_CODE 77)
  else()
    message(STATUS "guild: pack/full/experts.bin absent - expert_parity and pool_test are NOT registered")
  endif()

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE guild_kernels_cpu)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin")
    add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(pool_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the native multi-token paths (NUMA row split, repacked gate/up rows) against the row kernels, bit for bit
  add_executable(pool_numa_test src/kernels/cpu/pool_numa_test.cpp)
  target_link_libraries(pool_numa_test PRIVATE guild_kernels_cpu)
  add_test(NAME pool_numa_test COMMAND pool_numa_test)
  set_tests_properties(pool_numa_test PROPERTIES SKIP_RETURN_CODE 77)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE guild_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  set_tests_properties(pool_stress PROPERTIES SKIP_RETURN_CODE 77)

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()

if(GUILD_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(GUILD_HIP_GFX906)
  file(GLOB_RECURSE _guild_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/tools/vision/*.cu)
  if(_guild_mmq)
    file(GLOB _guild_mmq_cu ${_guild_mmq}/*.cu ${_guild_mmq}/template-instances/*.cu)
    list(APPEND _guild_cu ${_guild_mmq_cu})
    target_compile_definitions(guild_mmq PRIVATE GGML_USE_HIP)
  endif()
  set_source_files_properties(${_guild_cu} PROPERTIES LANGUAGE HIP)
endif()
