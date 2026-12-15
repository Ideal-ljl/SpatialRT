# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)

# Default to NVIDIA Ampere (A100/A800/3090), Ada Lovelace (4090/L40S), and Hopper (H100/H800/H20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
endif()

project(spatialrt LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(spatialrt_cuda SHARED
  csrc/splitspace_kernels.cu
)

target_include_directories(spatialrt_cuda PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_compile_definitions(spatialrt_cuda PRIVATE SPATIALRT_EXPORTS=1)

target_compile_options(spatialrt_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
)

if(UNIX)
  set_target_properties(spatialrt_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static
    OUTPUT_NAME "spatialrt_cuda"
  )
endif()

install(TARGETS spatialrt_cuda
  LIBRARY DESTINATION spatialrt/_bin
  RUNTIME DESTINATION spatialrt/_bin
)
