// Module: tests.gpu.hip.vector_add
// Purpose: Smallest HIP check for Slate's KFD: run one kernel on gfx1100 and verify the result.
// Created: 2026-12-10
// Architecture: build with `hipcc --offload-arch=gfx1100 -o vector_add vector_add.hip`, run
// through slate-xtx-rocm (test.sh gpu:bringup ... rocm --hip ./vector_add).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

int main() {
    const int n = 1 << 24;
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) { a[i] = float(i); b[i] = 2.0f * float(i); }
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device 0: %s (%s)\n", prop.name, prop.gcnArchName);
    float *da, *db, *dc;
    CHECK(hipMalloc(&da, n * sizeof(float)));
    CHECK(hipMalloc(&db, n * sizeof(float)));
    CHECK(hipMalloc(&dc, n * sizeof(float)));
    CHECK(hipMemcpy(da, a.data(), n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b.data(), n * sizeof(float), hipMemcpyHostToDevice));
    for (int round = 0; round < 100; ++round)
        hipLaunchKernelGGL(add, dim3((n + 255) / 256), dim3(256), 0, 0, da, db, dc, n);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(c.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (c[i] != 3.0f * float(i)) { std::fprintf(stderr, "mismatch at %d\n", i); return 1; }
    CHECK(hipFree(da)); CHECK(hipFree(db)); CHECK(hipFree(dc));
    std::printf("vector_add: %d elements x 100 launches OK\n", n);
    return 0;
}
