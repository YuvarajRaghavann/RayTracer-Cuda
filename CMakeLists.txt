# CMake build for the headless CUDA renderer used by the web API.
# The interactive SFML viewer is still built with premake5 on Windows
# (see premake5.lua); this file adds a cross-platform headless target.
#
#   bash scripts/fetch_assets.sh
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#   ./build/crt_headless --info
cmake_minimum_required(VERSION 3.18)
project(CudaRayTracer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Turing (T4) through Hopper by default; override with -DCMAKE_CUDA_ARCHITECTURES=86 etc.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
endif()

set(CRT_SRC ${CMAKE_CURRENT_SOURCE_DIR}/CudaRayTracer/src)
set(CRT_VENDOR ${CMAKE_CURRENT_SOURCE_DIR}/CudaRayTracer/vendor)

foreach(hdr tinyObjLoader/tiny_obj_loader.h stb_image/stb_image_write.h)
  if(NOT EXISTS ${CRT_VENDOR}/${hdr})
    message(FATAL_ERROR "Missing ${CRT_VENDOR}/${hdr}. Run: bash scripts/fetch_assets.sh")
  endif()
endforeach()

add_executable(crt_headless ${CRT_SRC}/Headless/HeadlessMain.cu)
target_include_directories(crt_headless PRIVATE
  ${CRT_SRC}
  ${CRT_VENDOR}/tinyObjLoader
  ${CRT_VENDOR}/stb_image)
target_compile_definitions(crt_headless PRIVATE CRT_HEADLESS=1 CRT_RELEASE)
target_compile_options(crt_headless PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)
