/* Module: tests.gpu.probe.hsa_barrier
 * Purpose: Bring-up probe below HIP: an AQL queue of our own, one barrier-AND packet
 * with no dependencies and a completion signal, then the signal is polled with a
 * timeout. It shows whether the CP processes packets and completes signals in host
 * memory, with no shader involved. Prints the queue's read and write indices.
 * Created: 2026-12-10
 * Architecture: build with `gcc -O2 -o hsa_barrier hsa_barrier.c -lhsa-runtime64`; run
 * through slate-xtx-rocm (test.sh gpu:bringup ... rocm --hip). */
#include <hsa/hsa.h>
#include <stdio.h>
#include <string.h>

static hsa_agent_t gpu;

static hsa_status_t find_gpu(hsa_agent_t agent, void *data)
{
    hsa_device_type_t type;
    (void)data;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU) {
        gpu = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

#define CHECK(call) do { hsa_status_t s = (call); if (s != HSA_STATUS_SUCCESS) { \
    const char *m; hsa_status_string(s, &m); printf("%s failed: %s\n", #call, m); return 1; } } while (0)

int main(void)
{
    hsa_queue_t *queue;
    hsa_signal_t done;

    CHECK(hsa_init());
    hsa_iterate_agents(find_gpu, NULL);
    CHECK(hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &queue));
    CHECK(hsa_signal_create(1, 0, NULL, &done));
    printf("queue %p base %p size %u\n", (void *)queue, queue->base_address, queue->size);
    fflush(stdout);

    for (int round = 0; round < 3; round++) {
        uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
        hsa_barrier_and_packet_t *packet = (hsa_barrier_and_packet_t *)queue->base_address + (index % queue->size);
        memset((char *)packet + 4, 0, sizeof(*packet) - 4);
        packet->completion_signal = done;
        uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE |
                          HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE |
                          HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
        __atomic_store_n((uint16_t *)packet, header, __ATOMIC_RELEASE);
        hsa_signal_store_screlease(queue->doorbell_signal, index);

        hsa_signal_value_t value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1 - round, 3000000000ull,
                                                             HSA_WAIT_STATE_ACTIVE);
        printf("round %d: signal %ld (want %d) read %lu write %lu\n", round, (long)value, -round,
               (unsigned long)hsa_queue_load_read_index_relaxed(queue),
               (unsigned long)hsa_queue_load_write_index_relaxed(queue));
        fflush(stdout);
        if (value != -round)
            return 1;
    }
    printf("barrier packets complete\n");
    hsa_signal_destroy(done);
    hsa_queue_destroy(queue);
    hsa_shut_down();
    return 0;
}
