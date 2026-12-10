// Module: tests.gpu.probe.fill_kernel
// Purpose: The kernel the HSA dispatch probe loads: writes value + index to out[index].
// Created: 2026-12-10
// Architecture: hipcc --offload-device-only --no-gpu-bundle-output --offload-arch=gfx1100 -o fill_kernel.hsaco fill_kernel.hip
#include <hip/hip_runtime.h>
extern "C" __global__ void fill(unsigned *out, unsigned value) {
    // Fixed 256-wide groups: no implicit (hidden) kernel arguments are needed.
    unsigned i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    out[i] = value + i;
}
