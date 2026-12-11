/* Measure first CPU access to one maximized-window-sized GEM buffer.
 * Build: cc -O2 gem_prefault.c -o gem-prefault $(pkg-config --cflags --libs libdrm_amdgpu)
 * Run: ./gem-prefault /dev/dri/renderD129
 */
#define _GNU_SOURCE
#include <amdgpu.h>
#include <amdgpu_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double monotonic_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int measure(amdgpu_device_handle dev, uint32_t domain, size_t page_size)
{
    /* The test desktop's maximized Xwayland client area at 150% display scale. */
    uint64_t pixels = 5120ULL * 2822;
    uint64_t count = (pixels * 4 + page_size - 1) / page_size;
    struct amdgpu_bo_alloc_request req = {
        .alloc_size = count * page_size, .phys_alignment = page_size,
        .preferred_heap = domain, .flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED
    };
    struct rusage before, after;
    amdgpu_bo_handle bo;
    void *map;
    int rc = amdgpu_bo_alloc(dev, &req, &bo);
    if (rc)
        return rc;
    rc = amdgpu_bo_cpu_map(bo, &map);
    if (!rc) {
        volatile unsigned char *bytes = map;
        getrusage(RUSAGE_THREAD, &before);
        double start = monotonic_ms();
        for (uint64_t page = 0; page < count; page++)
            bytes[page * page_size] = (unsigned char)page;
        double ms = monotonic_ms() - start;
        getrusage(RUSAGE_THREAD, &after);
        printf("%s: %" PRIu64 " pages, %.2f ms, %ld minor faults\n",
               domain == AMDGPU_GEM_DOMAIN_VRAM ? "VRAM" : "GTT",
               count, ms, after.ru_minflt - before.ru_minflt);
        amdgpu_bo_cpu_unmap(bo);
    }
    amdgpu_bo_free(bo);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s RENDER_NODE\n", argv[0]);
        return 2;
    }
    int fd = open(argv[1], O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        perror("open render node");
        return 1;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    amdgpu_device_handle dev;
    uint32_t major, minor;
    int rc = page_size > 0 ? amdgpu_device_initialize(fd, &major, &minor, &dev) : -EINVAL;
    if (!rc) {
        for (int i = 0; i < 3 && !rc; i++) {
            rc = measure(dev, AMDGPU_GEM_DOMAIN_GTT, page_size);
            if (!rc)
                rc = measure(dev, AMDGPU_GEM_DOMAIN_VRAM, page_size);
        }
        amdgpu_device_deinitialize(dev);
    }
    close(fd);
    if (rc)
        fprintf(stderr, "GEM mapping test failed (%d)\n", rc);
    return rc != 0;
}
