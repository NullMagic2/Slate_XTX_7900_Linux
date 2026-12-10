/* Module: tests.gpu.probe.hsa_dispatch
 * Purpose: Bring-up probe below HIP: one kernel dispatch on an AQL queue of our own
 * (fill_kernel.hsaco), its completion signal polled with a timeout, the queue indices
 * and the output checked. Isolates shader execution from HIP's runtime setup.
 * Created: 2026-12-10
 * Architecture: gcc -O2 -o hsa_dispatch hsa_dispatch.c -lhsa-runtime64; the code object
 * path is argv[1] (default: fill_kernel.hsaco beside the program), the group count argv[2]; run through slate-xtx-rocm. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

static hsa_agent_t gpu, cpu;
static hsa_amd_memory_pool_t kernarg_pool, fine_pool, vram_pool;

static hsa_status_t find_agents(hsa_agent_t agent, void *data)
{
    hsa_device_type_t type;
    (void)data;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU && !gpu.handle) {
        char name[64];
        if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) == HSA_STATUS_SUCCESS &&
            !strcmp(name, "gfx1100"))
            gpu = agent;
    }
    if (type == HSA_DEVICE_TYPE_CPU && !cpu.handle) cpu = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_pools(hsa_amd_memory_pool_t pool, void *data)
{
    hsa_amd_segment_t segment;
    uint32_t flags = 0;
    (void)data;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
    if (segment != HSA_AMD_SEGMENT_GLOBAL)
        return HSA_STATUS_SUCCESS;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) kernarg_pool = pool;
    if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) fine_pool = pool;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_vram(hsa_amd_memory_pool_t pool, void *data)
{
    hsa_amd_segment_t segment;
    (void)data;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
    if (segment == HSA_AMD_SEGMENT_GLOBAL && !vram_pool.handle)
        vram_pool = pool;
    return HSA_STATUS_SUCCESS;
}

#define CHECK(call) do { hsa_status_t s = (call); if (s != HSA_STATUS_SUCCESS) { \
    const char *m; hsa_status_string(s, &m); printf("%s failed: %s\n", #call, m); return 1; } } while (0)

int main(int argc, char **argv)
{
    char fallback[4096];
    const char *slash = strrchr(argv[0], '/');
    snprintf(fallback, sizeof(fallback), "%.*sfill_kernel.hsaco", slash ? (int)(slash - argv[0] + 1) : 0, argv[0]);
    const char *path = argc > 1 && strcmp(argv[1], "-") ? argv[1] : fallback;
    const unsigned threads = 256, blocks = argc > 2 ? (unsigned)atoi(argv[2]) : 4096, n = threads * blocks;
    FILE *file = fopen(path, "rb");
    if (!file) { printf("cannot open %s\n", path); return 1; }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *blob = malloc(size);
    if (fread(blob, 1, size, file) != (size_t)size) return 1;
    fclose(file);

    CHECK(hsa_init());
    CHECK(hsa_iterate_agents(find_agents, NULL));
    if (!gpu.handle || !cpu.handle) { puts("missing gfx1100 or CPU agent"); return 1; }
    uint64_t hz;
    CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hz));
    hsa_amd_agent_iterate_memory_pools(cpu, find_pools, NULL);
    hsa_amd_agent_iterate_memory_pools(gpu, find_vram, NULL);

    hsa_code_object_reader_t reader;
    hsa_executable_t executable;
    hsa_executable_symbol_t symbol;
    uint64_t kernel_object;
    uint32_t kernarg_size, group, priv;
    CHECK(hsa_code_object_reader_create_from_memory(blob, size, &reader));
    CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &executable));
    CHECK(hsa_executable_load_agent_code_object(executable, gpu, reader, NULL, NULL));
    CHECK(hsa_executable_freeze(executable, NULL));
    /* argv[4]: another kernel symbol, a HIP-compiled one with v5 hidden arguments
     * (fill(unsigned*, unsigned, int) from tests/gpu/hip/steps.hip). */
    const char *name = argc > 4 ? argv[4] : "fill.kd";
    int hidden = argc > 4;
    CHECK(hsa_executable_get_symbol_by_name(executable, name, &gpu, &symbol));
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel_object);
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size);
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group);
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv);
    printf("kernel object %#lx kernarg %u group %u private %u\n", (unsigned long)kernel_object, kernarg_size, group, priv);
    fflush(stdout);

    unsigned *out;
    void *kernargs;
    /* argv[6] "vramout": the output in VRAM (hipMalloc's pool), read back through a
     * host copy. */
    int vram_out = argc > 6 && !strcmp(argv[6], "vramout");
    unsigned *device_out = NULL;
    CHECK(hsa_amd_memory_pool_allocate(fine_pool, n * sizeof(unsigned), 0, (void **)&out));
    CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, out));
    if (vram_out)
        CHECK(hsa_amd_memory_pool_allocate(vram_pool, n * sizeof(unsigned), 0, (void **)&device_out));
    /* argv[5] "vram": kernel arguments in VRAM written through the BAR, as HIP's
     * device kernarg pool does on large-BAR cards. */
    int vram_args = argc > 5 && !strcmp(argv[5], "vram");
    CHECK(hsa_amd_memory_pool_allocate(vram_args ? vram_pool : kernarg_pool, kernarg_size > 16 ? kernarg_size : 16, 0,
                                       &kernargs));
    CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, kernargs));
    memset(out, 0, n * sizeof(unsigned));
    struct { unsigned *out; unsigned value; } args = { vram_out ? device_out : out, 7 };
    memcpy(kernargs, &args, sizeof(args));
    if (hidden) {
        /* Explicit: out (8), value (4), n (4); then the v5 hidden block counts and
         * group sizes at 16. */
        char *k = kernargs;
        unsigned count = n;
        memset(k + 12, 0, kernarg_size - 12);
        memcpy(k + 12, &count, 4);
        unsigned blocks_xyz[3] = { blocks, 1, 1 };
        unsigned short group_xyz[3] = { (unsigned short)threads, 1, 1 };
        memcpy(k + 16, blocks_xyz, sizeof(blocks_xyz));
        memcpy(k + 28, group_xyz, sizeof(group_xyz));
    }

    hsa_queue_t *queue;
    hsa_signal_t done;
    CHECK(hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue));
    CHECK(hsa_signal_create(1, 0, NULL, &done));

    uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
    hsa_kernel_dispatch_packet_t *packet = (hsa_kernel_dispatch_packet_t *)queue->base_address + (index % queue->size);
    memset((char *)packet + 4, 0, sizeof(*packet) - 4);
    packet->workgroup_size_x = threads;
    packet->workgroup_size_y = 1;
    packet->workgroup_size_z = 1;
    packet->grid_size_x = n;
    packet->grid_size_y = 1;
    packet->grid_size_z = 1;
    packet->private_segment_size = priv;
    packet->group_segment_size = group;
    packet->kernel_object = kernel_object;
    packet->kernarg_address = kernargs;
    /* argv[3] "hip": as HIP sends it, agent-scope fences and the barrier bit, no
     * completion signal, then a barrier-AND that carries the signal. */
    int hip_style = argc > 3 && !strcmp(argv[3], "hip");
    packet->completion_signal = hip_style ? (hsa_signal_t){ 0 } : done;
    uint32_t scope = hip_style ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_SYSTEM;
    uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE |
                      scope << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE |
                      scope << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE |
                      (hip_style ? 1u << HSA_PACKET_HEADER_BARRIER : 0);
    uint32_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    __atomic_store_n((uint32_t *)packet, header | setup << 16, __ATOMIC_RELEASE);
    /* PROBE_SPLIT=1: ring the doorbell after each packet with a pause between them, as
     * HIP does; PROBE_BLOCKED=1: wait on the interrupt instead of spinning. */
    int split = getenv("PROBE_SPLIT") != NULL;
    struct timespec first, second;
    if (split && hip_style) {
        clock_gettime(CLOCK_MONOTONIC, &first);
        hsa_signal_store_screlease(queue->doorbell_signal, index);
        usleep(getenv("PROBE_SLEEP_US") ? atoi(getenv("PROBE_SLEEP_US")) : 20000);
    }
    if (hip_style) {
        index = hsa_queue_add_write_index_relaxed(queue, 1);
        hsa_barrier_and_packet_t *barrier = (hsa_barrier_and_packet_t *)queue->base_address + (index % queue->size);
        memset((char *)barrier + 4, 0, sizeof(*barrier) - 4);
        barrier->completion_signal = done;
        uint16_t bheader = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER |
                           HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE |
                           HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
        __atomic_store_n((uint16_t *)barrier, bheader, __ATOMIC_RELEASE);
    }
    if (split && hip_style)
        clock_gettime(CLOCK_MONOTONIC, &second);
    hsa_signal_store_screlease(queue->doorbell_signal, index);
    if (split && hip_style)
        printf("doorbell gap %.1f us\n", (second.tv_sec - first.tv_sec) * 1e6 +
               (second.tv_nsec - first.tv_nsec) / 1e3);

    hsa_signal_value_t value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, getenv("PROBE_HOLD") ? 15 * hz : 3 * hz,
                                                         getenv("PROBE_BLOCKED") ? HSA_WAIT_STATE_BLOCKED : HSA_WAIT_STATE_ACTIVE);
    /* PROBE_REKICK=1: a stalled queue gets its doorbell rung once more. */
    if (value != 0 && getenv("PROBE_REKICK")) {
        printf("stalled: read %lu, ringing again\n", (unsigned long)hsa_queue_load_read_index_relaxed(queue));
        hsa_signal_store_screlease(queue->doorbell_signal, index);
        value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 3 * hz, HSA_WAIT_STATE_ACTIVE);
    }
    printf("dispatch: signal %ld read %lu write %lu\n", (long)value,
           (unsigned long)hsa_queue_load_read_index_relaxed(queue), (unsigned long)hsa_queue_load_write_index_relaxed(queue));
    if (value != 0) {
        puts("dispatch incomplete, output not checked");
        return 1;
    }
    if (vram_out) {
        hsa_signal_t copied;
        CHECK(hsa_signal_create(1, 0, NULL, &copied));
        CHECK(hsa_amd_memory_async_copy(out, cpu, device_out, gpu, n * sizeof(unsigned), 0, NULL, copied));
        if (hsa_signal_wait_scacquire(copied, HSA_SIGNAL_CONDITION_LT, 1, 3 * hz, HSA_WAIT_STATE_BLOCKED) != 0) {
            puts("readback incomplete, output not checked");
            return 1;
        }
    }
    unsigned bad = 0;
    for (unsigned i = 0; i < n; i++)
        bad += out[i] != 7 + i;
    printf("output: %u of %u wrong (out[0]=%u out[n-1]=%u)\n", bad, n, out[0], out[n - 1]);
    return bad != 0;
}
