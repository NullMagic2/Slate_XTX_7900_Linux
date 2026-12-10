// Module: tests.gpu.hip.steps
// Purpose: Bring-up probe for a new driver: each HIP step printed (and flushed) before it
// runs, so a hang names the step: device query, allocation, kernel launch and wait,
// device-to-host copy, host-to-device copy.
// Created: 2026-12-10
// Architecture: build with `hipcc --offload-arch=gfx1100 -o steps steps.hip`; run through
// slate-xtx-rocm (test.sh gpu:bringup ... rocm --hip).
#include <hip/hip_runtime.h>
#include <cstdio>

#define STEP(name) do { std::printf("step: %s\n", name); std::fflush(stdout); } while (0)
#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
    std::printf("%s failed: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

__global__ void fill(unsigned *out, unsigned value, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = value + i;
}

int main() {
    const int n = 1 << 20;
    unsigned *device = nullptr;
    static unsigned host[1 << 20];

    STEP("device properties");
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s %s\n", prop.name, prop.gcnArchName);
    STEP("hipMalloc");
    CHECK(hipMalloc(&device, n * sizeof(unsigned)));
    STEP("kernel launch");
    hipLaunchKernelGGL(fill, dim3(n / 256), dim3(256), 0, 0, device, 7u, n);
    CHECK(hipGetLastError());
    STEP("hipDeviceSynchronize");
    CHECK(hipDeviceSynchronize());
    STEP("hipMemcpy device to host");
    CHECK(hipMemcpy(host, device, n * sizeof(unsigned), hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (host[i] != 7u + i) { std::printf("mismatch at %d: %u\n", i, host[i]); return 1; }
    STEP("hipMemcpy host to device");
    CHECK(hipMemcpy(device, host, n * sizeof(unsigned), hipMemcpyHostToDevice));
    STEP("done");
    return 0;
}
