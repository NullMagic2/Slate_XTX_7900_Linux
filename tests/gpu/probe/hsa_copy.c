/* Module: tests.gpu.probe.hsa_copy
 * Purpose: Bring-up probe below HIP: hsa_amd_memory_async_copy between system memory
 * and VRAM (ROCr uses an SDMA user queue for it unless HSA_ENABLE_SDMA=0), waited with
 * a timeout; reports which direction stalls.
 * Created: 2026-12-10
 * Architecture: gcc -O2 -o hsa_copy hsa_copy.c -lhsa-runtime64; run through slate-xtx-rocm. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <string.h>

static hsa_agent_t gpu, cpu;
static hsa_amd_memory_pool_t vram, sysmem;

static hsa_status_t find_agents(hsa_agent_t agent, void *data)
{
    hsa_device_type_t type;
    (void)data;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU && !gpu.handle) gpu = agent;
    if (type == HSA_DEVICE_TYPE_CPU && !cpu.handle) cpu = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void *data)
{
    hsa_amd_segment_t segment;
    bool alloc = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    if (segment == HSA_AMD_SEGMENT_GLOBAL && alloc) {
        *(hsa_amd_memory_pool_t *)data = pool;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

#define CHECK(call) do { hsa_status_t s = (call); if (s != HSA_STATUS_SUCCESS) { \
    const char *m; hsa_status_string(s, &m); printf("%s failed: %s\n", #call, m); return 1; } } while (0)

static int copy(void *dst, hsa_agent_t dst_agent, void *src, hsa_agent_t src_agent, size_t bytes, const char *name)
{
    hsa_signal_t done;
    CHECK(hsa_signal_create(1, 0, NULL, &done));
    CHECK(hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, bytes, 0, NULL, done));
    hsa_signal_value_t value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3000000000ull,
                                                         HSA_WAIT_STATE_BLOCKED);
    printf("%s: signal %ld\n", name, (long)value);
    fflush(stdout);
    hsa_signal_destroy(done);
    return value != 0;
}

int main(void)
{
    const size_t bytes = 1 << 20;
    void *host, *device, *back;
    hsa_agent_t both[2];

    CHECK(hsa_init());
    hsa_iterate_agents(find_agents, NULL);
    hsa_amd_agent_iterate_memory_pools(gpu, find_pool, &vram);
    hsa_amd_agent_iterate_memory_pools(cpu, find_pool, &sysmem);
    CHECK(hsa_amd_memory_pool_allocate(sysmem, bytes, 0, &host));
    CHECK(hsa_amd_memory_pool_allocate(sysmem, bytes, 0, &back));
    CHECK(hsa_amd_memory_pool_allocate(vram, bytes, 0, &device));
    both[0] = gpu;
    both[1] = cpu;
    CHECK(hsa_amd_agents_allow_access(2, both, NULL, host));
    CHECK(hsa_amd_agents_allow_access(2, both, NULL, back));
    memset(host, 0x5a, bytes);
    memset(back, 0, bytes);

    int failed = copy(device, gpu, host, cpu, bytes, "host to device");
    failed |= copy(back, cpu, device, gpu, bytes, "device to host");
    printf("data %s\n", !failed && memcmp(host, back, bytes) == 0 ? "matches" : "differs");
    hsa_shut_down();
    return failed;
}
