# Opt-in Metal engine for Apple silicon (GUILD_ENABLE_METAL): include/guild/metal/, src/metal/.
#
# It is not one of the CUDA-shaped backends.  guild_core, guild_kernels, guild_engine and guild_prefill stay unbuilt; the
# model runs on guild_metal, an engine written for one memory shared by the CPU and the GPU
# (docs/architecture/METAL_BACKEND.md).  The Command Line Tools are enough: the shaders are compiled when the engine
# starts, from source text linked into the binary.
if(NOT APPLE OR NOT _guild_target_arm64)
  message(FATAL_ERROR "GUILD_ENABLE_METAL needs macOS on Apple silicon")
endif()
if(CMAKE_OSX_DEPLOYMENT_TARGET AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 15.0)
  message(FATAL_ERROR "GUILD_ENABLE_METAL needs macOS 15 or newer (Metal Shading Language 3.2, residency sets); "
                      "CMAKE_OSX_DEPLOYMENT_TARGET is ${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif() # without a target the compiler goes by the system it runs on, which src/metal/device.mm checks
enable_language(OBJCXX)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
find_library(GUILD_METAL_FRAMEWORK Metal REQUIRED)
find_library(GUILD_FOUNDATION_FRAMEWORK Foundation REQUIRED)
# nothing here calls it, but Apple asks command line programs to link it for MTLCreateSystemDefaultDevice
find_library(GUILD_COREGRAPHICS_FRAMEWORK CoreGraphics REQUIRED)

# Two libraries of shaders: the engine's, and the batched products that need a newer shading language.  args.h comes
# first in each: it declares what the other files use.
function(guild_metal_shaders name out)
  set(_files "")
  foreach(_file IN LISTS ARGN)
    list(APPEND _files ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/${_file})
  endforeach()
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} "-DOUT=${out}" -DNAME=${name} "-DIN=${_files}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/MetalSources.cmake
    DEPENDS ${_files} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/MetalSources.cmake
    COMMENT "Joining the Metal shaders (${name})" VERBATIM)
endfunction()
set(_guild_metal_sources ${CMAKE_CURRENT_BINARY_DIR}/guild_metal_shaders.cpp ${CMAKE_CURRENT_BINARY_DIR}/guild_metal_matmul.cpp)
list(GET _guild_metal_sources 0 _shaders)
list(GET _guild_metal_sources 1 _matmul)
guild_metal_shaders(kShaderSource ${_shaders} args.h formats.metal matvec.metal layer.metal)
guild_metal_shaders(kMatmulSource ${_matmul} args.h formats.metal matmul.metal)

add_library(guild_metal STATIC src/metal/device.mm src/metal/qwen35.cpp ${_guild_metal_sources})
target_include_directories(guild_metal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/metal)
target_compile_options(guild_metal PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-Wall;-Wextra>)
target_link_libraries(guild_metal PUBLIC guild_artifact PRIVATE ${GUILD_METAL_FRAMEWORK} ${GUILD_FOUNDATION_FRAMEWORK}
  ${GUILD_COREGRAPHICS_FRAMEWORK})
message(STATUS "Guild: Metal enabled")
