#include <metal_stdlib>
using namespace metal;

kernel void tile_scale(device float* dst [[buffer(0)]],
                       const device float* src [[buffer(1)]],
                       constant float& k [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  dst[gid] = src[gid] * k;
}
