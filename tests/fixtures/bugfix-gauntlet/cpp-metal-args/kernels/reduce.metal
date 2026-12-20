#include <metal_stdlib>
using namespace metal;

kernel void reduce_tile(device float* out [[buffer(0)]],
                        const device float* in [[buffer(1)]],
                        constant uint& n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid == 0) {
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) acc += in[i];
    out[0] = acc;
  }
}
