/* Two independent DRM opens force PRIME to consult the driver's import hook.
 * On one DRM device a reimport must refer to the original GEM object. Its
 * mmap offset is allocated per object, unlike its per-file handle number.
 * Build with cc $(pkg-config --cflags libdrm) prime_self_import.c -o prime_self_import. */
#include <amdgpu_drm.h>
#include <drm.h>
#include <err.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

static __u64 mmap_offset(int fd, __u32 handle)
{
    union drm_amdgpu_gem_mmap map = { .in.handle = handle };

    if (ioctl(fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &map))
        err(1, "GEM_MMAP");
    return map.out.addr_ptr;
}

int main(int argc, char **argv)
{
    union drm_amdgpu_gem_create create = { .in = {
        .bo_size = 1 << 20, .alignment = 4096, .domains = AMDGPU_GEM_DOMAIN_VRAM,
        .domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
    } };
    struct drm_prime_handle prime = { .flags = DRM_CLOEXEC | DRM_RDWR };

    if (argc != 2)
        errx(2, "usage: %s RENDER_NODE", argv[0]);
    int producer = open(argv[1], O_RDWR | O_CLOEXEC);
    int consumer = open(argv[1], O_RDWR | O_CLOEXEC);
    if (producer < 0 || consumer < 0)
        err(1, "open %s", argv[1]);
    if (ioctl(producer, DRM_IOCTL_AMDGPU_GEM_CREATE, &create))
        err(1, "GEM_CREATE");
    __u64 original = mmap_offset(producer, create.out.handle);
    prime.handle = create.out.handle;
    if (ioctl(producer, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime))
        err(1, "PRIME_HANDLE_TO_FD");
    prime.handle = 0;
    prime.flags = 0;
    if (ioctl(consumer, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime))
        err(1, "PRIME_FD_TO_HANDLE");
    close(prime.fd);
    close(producer);
    __u64 imported = mmap_offset(consumer, prime.handle);
    if (original != imported)
        errx(1, "different GEM offsets: %#llx and %#llx", (unsigned long long)original, (unsigned long long)imported);
    printf("PASS: both opens refer to GEM offset %#llx; importer survived exporter close\n",
           (unsigned long long)imported);
    close(consumer);
    return 0;
}
