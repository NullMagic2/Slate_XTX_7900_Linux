// Module: tests.gpu.hip.perf
// Purpose: Compute performance comparison between drivers on the same card: device memory
// bandwidth, host transfers, FP32 throughput and kernel launch latency, printed as
// "name value unit" lines so two runs (amdgpu and Slate) can be compared line by line.
// Created: 2026-12-10
// Architecture: build with `hipcc --offload-arch=gfx1100 -O2 -o perf perf.hip`; run directly
// under amdgpu, or through slate-xtx-rocm under Slate. The default reports the best of 5 runs.
// --fp32-only adds a sustained median and checks the final output against CPU FMAs.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

__global__ void copy_kernel(const float4 *src, float4 *dst, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

__global__ void fma_kernel(float *out, int iterations) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = 0.5f;
    for (int i = 0; i < iterations; ++i) {
        a = fmaf(a, b, c); d = fmaf(d, c, b);
        a = fmaf(a, b, c); d = fmaf(d, c, b);
        a = fmaf(a, b, c); d = fmaf(d, c, b);
        a = fmaf(a, b, c); d = fmaf(d, c, b);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a + d;
}

__global__ void empty_kernel() {}

static double best_ms(const std::vector<double> &samples) {
    return *std::min_element(samples.begin(), samples.end());
}

// A position-dependent pattern catches dropped, shifted and repeated writes.
__global__ void pattern_kernel(unsigned *p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = unsigned(i) * 2654435761u + 17u;
}

// Check VRAM independently of the large pageable readback. Report only the
// first error per thread so a bad buffer cannot cause an atomic per word.
__global__ void check_pattern(const unsigned *p, size_t n, unsigned *first) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (p[i] != unsigned(i) * 2654435761u + 17u) {
            atomicMin(first, unsigned(i));
            break;
        }
    }
}

constexpr int threads = 256, iterations = 4096, blocks_per_cu = 64;

// Keep the original one-dispatch measurement and use identical work for each batch.
static int measure_fp32(float *out, int cu, hipEvent_t start, hipEvent_t stop, int launches) {
    const int blocks = cu * blocks_per_cu;
    const double flops = 2.0 * 8 * iterations * double(blocks) * threads * launches;
    std::vector<double> rates, wall_us;
    for (int r = 0; r < 6; ++r) {
        // GPU timestamps can miss the delay before the first packet runs.
        auto begin = std::chrono::steady_clock::now();
        CHECK(hipEventRecord(start));
        for (int j = 0; j < launches; ++j)
            hipLaunchKernelGGL(fma_kernel, dim3(blocks), dim3(threads), 0, 0, out, iterations);
        CHECK(hipGetLastError());
        CHECK(hipEventRecord(stop));
        CHECK(hipEventSynchronize(stop));
        auto end = std::chrono::steady_clock::now();
        if (r) wall_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
        float ms;
        CHECK(hipEventElapsedTime(&ms, start, stop));
        if (!(ms > 0)) return 1;
        double rate = flops / (ms * 1e9);
        if (launches > 1) std::printf("fp32_batch %d %.1f TFLOPS\n", r, rate);
        if (r) rates.push_back(rate);
    }
    std::sort(wall_us.begin(), wall_us.end());
    std::printf("fp32_%s_wall_median %.2f us\n", launches == 1 ? "single" : "batch", wall_us[wall_us.size() / 2]);
    std::sort(rates.begin(), rates.end());
    if (launches == 1) std::printf("fp32_fma %.1f TFLOPS\n", rates.back());
    else std::printf("fp32_sustained_median %.1f TFLOPS\n", rates[rates.size() / 2]);
    return 0;
}

static int fp32_only(int cu) {
    const size_t count = size_t(cu) * blocks_per_cu * threads;
    const size_t bytes = count * sizeof(float);
    // Keep pageable registration out of compute validation. The separate
    // --copy-only probe exercises that path and fails on every mismatch.
    float *out, *result;
    CHECK(hipHostMalloc(&result, bytes));
    hipEvent_t start, stop;
    CHECK(hipMalloc(&out, bytes));
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    if (measure_fp32(out, cu, start, stop, 1)) return 1;
    CHECK(hipMemset(out, 0, bytes));
    if (measure_fp32(out, cu, start, stop, 32)) return 1;
    CHECK(hipMemcpy(result, out, bytes, hipMemcpyDeviceToHost));
    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(stop));
    CHECK(hipFree(out));

    // The input depends only on threadIdx.x, so one CPU block covers every block.
    for (int lane = 0; lane < threads; ++lane) {
        float a = lane * 1e-3f, d = 0.5f;
        for (int i = 0; i < iterations * 4; ++i) {
            a = std::fma(a, 1.0001f, 0.9999f);
            d = std::fma(d, 0.9999f, 1.0001f);
        }
        for (size_t i = lane; i < count; i += threads) {
            if (result[i] != a + d) {
                std::fprintf(stderr, "FP32 mismatch at %zu: got %a expected %a\n", i, result[i], a + d);
                CHECK(hipHostFree(result));
                return 1;
            }
        }
    }
    CHECK(hipHostFree(result));
    std::printf("verified %zu FP32 results\n", count);
    return 0;
}

int main(int argc, char **argv) {
    const bool pinned = argc == 2 && !std::strcmp(argv[1], "--copy-pinned");
    const bool copy_only = pinned || (argc == 2 && !std::strcmp(argv[1], "--copy-only"));
    const bool fp32 = argc == 2 && !std::strcmp(argv[1], "--fp32-only");
    if (argc > 1 && !copy_only && !fp32) return 2;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s %s cu %d\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    if (fp32) return fp32_only(prop.multiProcessorCount);

    const size_t bytes = size_t(1) << 30;
    float4 *a, *b;
    CHECK(hipMalloc(&a, bytes));
    CHECK(hipMalloc(&b, bytes));
    const size_t words = bytes / sizeof(unsigned);
    std::vector<unsigned> pageable(copy_only && !pinned ? words : 0);
    unsigned *result = pageable.data();
    if (pinned) CHECK(hipHostMalloc(&result, bytes));
    CHECK(hipMemset(a, 1, bytes));
    hipEvent_t start, stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));

    // Device copy bandwidth: read + write of 1 GiB.
    std::vector<double> t;
    for (int r = 0; r < 6; ++r) {
        CHECK(hipEventRecord(start));
        hipLaunchKernelGGL(copy_kernel, dim3(prop.multiProcessorCount * 16), dim3(256), 0, 0, a, b, bytes / 16);
        CHECK(hipEventRecord(stop));
        CHECK(hipEventSynchronize(stop));
        float ms; CHECK(hipEventElapsedTime(&ms, start, stop));
        if (r) t.push_back(ms);
    }
    std::printf("device_copy_bandwidth %.1f GB/s\n", 2.0 * bytes / (best_ms(t) * 1e6));

    if (copy_only) {
        // Preserve the original six-copy measurement above. Batch the same kernel
        // to separate sustained throughput from power-state ramp and launch cost.
        constexpr int copies = 16;
        const int blocks = prop.multiProcessorCount * 16;
        unsigned *bad;
        CHECK(hipMalloc(&bad, 2 * sizeof(unsigned)));
        CHECK(hipMemset(bad, 0xff, 2 * sizeof(unsigned)));
        hipLaunchKernelGGL(pattern_kernel, dim3(blocks), dim3(256), 0, 0, (unsigned *)a, bytes / 4);
        CHECK(hipGetLastError());
        t.clear();
        for (int r = 0; r < 6; ++r) {
            CHECK(hipEventRecord(start));
            for (int j = 0; j < copies; ++j)
                hipLaunchKernelGGL(copy_kernel, dim3(blocks), dim3(256), 0, 0, a, b, bytes / 16);
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            float ms;
            CHECK(hipEventElapsedTime(&ms, start, stop));
            if (!(ms > 0)) return 1;
            double bw = 2.0 * bytes * copies / (ms * 1e6);
            std::printf("batch %d %.1f GB/s\n", r, bw);
            if (r) t.push_back(bw);
        }
        std::sort(t.begin(), t.end());
        std::printf("sustained_median %.1f GB/s\n", t[t.size() / 2]);
        unsigned first[2] = {};
        hipLaunchKernelGGL(check_pattern, dim3(blocks), dim3(256), 0, 0, (unsigned *)a, bytes / 4, bad);
        hipLaunchKernelGGL(check_pattern, dim3(blocks), dim3(256), 0, 0, (unsigned *)b, bytes / 4, bad + 1);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(first, bad, sizeof(first), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(result, b, bytes, hipMemcpyDeviceToHost));
        CHECK(hipFree(bad));
        bool verified = first[0] == ~0u && first[1] == ~0u;
        if (!verified)
            std::fprintf(stderr, "GPU first bad word (ffffffff = clean): src=%08x dst=%08x\n", first[0], first[1]);
        for (size_t i = 0; i < words; ++i) {
            unsigned expected = unsigned(i) * 2654435761u + 17u;
            if (result[i] != expected) {
                std::fprintf(stderr, "host mismatch at word %zu: got %08x expected %08x, GPU src=%08x dst=%08x\n",
                             i, result[i], expected, first[0], first[1]);
                size_t end = i + 1;
                while (end < words && result[end] != unsigned(end) * 2654435761u + 17u) ++end;
                std::fprintf(stderr, "first bad span [%zu, %zu) of %zu words (%s)\n",
                             i, end, words, pinned ? "pinned" : "pageable");
                verified = false;
                break;
            }
        }
        CHECK(hipEventDestroy(start));
        CHECK(hipEventDestroy(stop));
        CHECK(hipFree(a));
        CHECK(hipFree(b));
        if (pinned) CHECK(hipHostFree(result));
        if (!verified) return 1;
        std::printf("verified 1 GiB on GPU and %s host memory\n", pinned ? "pinned" : "pageable");
        return 0;
    }

    // Host transfers through pinned memory, 256 MiB each way.
    const size_t host_bytes = size_t(256) << 20;
    void *host;
    CHECK(hipHostMalloc(&host, host_bytes));
    for (int dir = 0; dir < 2; ++dir) {
        t.clear();
        for (int r = 0; r < 6; ++r) {
            CHECK(hipEventRecord(start));
            if (dir == 0) CHECK(hipMemcpyAsync(a, host, host_bytes, hipMemcpyHostToDevice));
            else CHECK(hipMemcpyAsync(host, a, host_bytes, hipMemcpyDeviceToHost));
            CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            float ms; CHECK(hipEventElapsedTime(&ms, start, stop));
            if (r) t.push_back(ms);
        }
        std::printf("%s %.1f GB/s\n", dir == 0 ? "host_to_device" : "device_to_host",
                    host_bytes / (best_ms(t) * 1e6));
    }

    if (measure_fp32((float *)b, prop.multiProcessorCount, start, stop, 1)) return 1;

    // Launch latency: 10000 empty kernels, synchronized at the end.
    t.clear();
    for (int r = 0; r < 6; ++r) {
        auto host_start = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000; ++i) hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(1), 0, 0);
        CHECK(hipDeviceSynchronize());
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - host_start).count();
        if (r) t.push_back(us / 10000.0);
    }
    std::printf("launch_latency %.2f us\n", best_ms(t));

    // Round trip: one empty kernel and a synchronize, 1000 times.
    t.clear();
    for (int r = 0; r < 6; ++r) {
        auto host_start = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {
            hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(1), 0, 0);
            CHECK(hipDeviceSynchronize());
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - host_start).count();
        if (r) t.push_back(us / 1000.0);
    }
    std::printf("dispatch_round_trip %.2f us\n", best_ms(t));

    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(stop));
    CHECK(hipHostFree(host));
    CHECK(hipFree(a));
    CHECK(hipFree(b));
    return 0;
}
