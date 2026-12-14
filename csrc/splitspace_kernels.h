// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Pure-CUDA SplitSpace Operator Header (sm_80 / sm_86 / sm_89 / sm_90+)
// Zero graphics-API, zero Vulkan/OpenGL context, and zero hardware RT-Core dependency.

#pragma once

#include <stdint.h>

#if defined(_WIN32)
  #if defined(SPATIALRT_EXPORTS)
    #define SPATIALRT_API extern "C" __declspec(dllexport)
  #else
    #define SPATIALRT_API extern "C"
  #endif
#else
  #define SPATIALRT_API extern "C" __attribute__((visibility("default")))
#endif

#define SPATIALRT_TILE_SZ 16
#define SPATIALRT_MAX_TILE_TRIS 4096

struct __align__(16) SpatialRTCam {
    float eye[3];
    float cx;
    float fwd[3];
    float cy;
    float right[3];
    float pad2;
    float up[3];
    float focal;
    int bg_idx;
    int world_idx;
    int pad3[2];
};

struct __align__(16) SpatialRTProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

// Returns packed semantic kernel version (0x000100 == v0.1.0).
SPATIALRT_API int spatialrt_cuda_kernel_version();

// Mode A: Live G-Buffer SplitSpace Compositor
// Composites N_cams views of dynamic articulated links (from N_worlds = N_cams / cams_per_world)
// against pre-rendered background RGB + metric planar depth buffers in GPU HBM.
SPATIALRT_API int spatialrt_cuda_render_gbuffer_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode B: Standalone 360-Degree Spherical Light-Field + Dynamic Articulated Mesh SplitSpace Operator
// Evaluates 5-step fixed-point spherical depth-field ray intersection across top-3 visible scene
// capsule probes, fused in on-chip shared memory with 1/z perspective-exact dynamic triangle Z-buffering
// and N_worlds x K (cams_per_world) multi-agent 3D mutual occlusion.
SPATIALRT_API int spatialrt_cuda_create_rgb_texture(
    const void* rgba,
    int width,
    int rows,
    int pitch_bytes,
    unsigned long long* out_texture
);

SPATIALRT_API int spatialrt_cuda_destroy_rgb_texture(unsigned long long texture);

SPATIALRT_API int spatialrt_cuda_render_lightfield_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const float* poses,
    const float* cam_deg,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode A Extended: Live G-Buffer SplitSpace Compositor with Per-World Dynamic Link & Tabletop Material DR
// (Camera intrinsics remain locked to the pre-rendered G-Buffer view to preserve foreground/background geometry.)
SPATIALRT_API int spatialrt_cuda_render_gbuffer_dr_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode B Extended: 360-Degree Light-Field + Dynamic Mesh Operator with Per-Camera Intrinsics & Per-World 3D Material DR
SPATIALRT_API int spatialrt_cuda_render_lightfield_dr_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const float* poses,
    const float* cam_deg,
    const float* cam_intrinsics_dr,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Decoupled Single-Pass Fused Sensor Observation DR Operator (Photometric + Parameterized Depth Noise/Dropout)
// Reads clean ground-truth FP16 RGB-D `[N_cams, H, W, 4]` once and writes degraded sensor observation
// into a separate `out_obs_rgbd_f16` buffer without mutating clean geometric depth/RGB.
SPATIALRT_API int spatialrt_cuda_apply_sensor_dr_batch(
    const void* clean_rgbd_f16,
    void* out_obs_rgbd_f16,
    const float* photo_params,
    const float* depth_params,
    const uint64_t* cam_base_seeds,
    const uint32_t* cam_frame_indices,
    int N_cams,
    int W,
    int H,
    int enable_photo,
    int enable_depth,
    int need_halo,
    int cam_offset,
    uint64_t rng_seed,
    uint32_t frame_idx,
    void* stream_ptr
);
