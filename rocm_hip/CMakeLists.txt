# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.21)
project(spatialrt_hip_mode_b LANGUAGES CXX HIP)

if(NOT CMAKE_HIP_ARCHITECTURES)
  message(FATAL_ERROR "Set CMAKE_HIP_ARCHITECTURES to the target ROCm architecture")
endif()

add_library(spatialrt_hip SHARED csrc/splitspace_kernels_hip.hip)
target_compile_features(spatialrt_hip PUBLIC cxx_std_17)
target_include_directories(spatialrt_hip PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/csrc>
  $<INSTALL_INTERFACE:_include>)
set_target_properties(spatialrt_hip PROPERTIES
  OUTPUT_NAME spatialrt_hip
  POSITION_INDEPENDENT_CODE ON)
install(TARGETS spatialrt_hip LIBRARY DESTINATION _lib)
install(FILES csrc/splitspace_kernels_hip.h DESTINATION _include)
