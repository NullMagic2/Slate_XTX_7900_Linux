// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dma_bridge
 * Purpose: coherent DMA buffers and DMA-mapped system pages for Rust owners.
 * Created: 2026-12-09
 * Architecture: kernel/objects.rs calls these for slate_xtx::owners::objects
 * DmaBuffer and DmaPage; each create returns a handle that exactly one Rust owner
 * releases. Rust checks sizes and ranges first; these functions re-check bounds
 * and make no placement or reserve decisions.
 */

#include <linux/dma-mapping.h>
#include <linux/gfp.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/string.h>

#include "bridge.h"

/* Owner of one coherent DMA buffer. */
struct slate_xtx_dma_buffer {
    struct device *dev;
    void *cpu;
    dma_addr_t bus;
    size_t size;
};

/* Owner of one system page mapped for the device. */
struct slate_xtx_dma_page {
    struct device *dev;
    struct page *page;
    dma_addr_t bus;
};

int slate_xtx_bridge_dma_alloc(u64 pdev, u64 size, u64 *handle, u64 *bus_address)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_dma_buffer *buffer;

    if (!size)
        return -EINVAL;

    buffer = kzalloc(sizeof(*buffer), GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    /* dma_alloc_coherent returns zeroed memory on every supported kernel. */
    buffer->cpu = dma_alloc_coherent(&device->dev, size, &buffer->bus, GFP_KERNEL);
    if (!buffer->cpu) {
        kfree(buffer);
        return -ENOMEM;
    }

    buffer->dev = &device->dev;
    buffer->size = size;
    *handle = (u64)(uintptr_t)buffer;
    *bus_address = buffer->bus;
    return 0;
}

/* Returns the CPU address of [offset, offset + length) or NULL when out of range. */
static void *slate_xtx_dma_range(struct slate_xtx_dma_buffer *buffer, u64 offset, u64 length)
{
    if (offset > buffer->size || length > buffer->size - offset)
        return NULL;

    return (u8 *)buffer->cpu + offset;
}

int slate_xtx_bridge_dma_copy_to(u64 handle, u64 offset, const u8 *source, u64 length)
{
    void *target = slate_xtx_dma_range((struct slate_xtx_dma_buffer *)(uintptr_t)handle, offset, length);

    if (!target)
        return -EINVAL;

    if (length == sizeof(u64) && IS_ALIGNED(offset, sizeof(u64))) {
        u64 value;

        /* A polled CP write pointer must be published in one aligned store,
         * after the ring contents, even if the GPU polls before the doorbell.
         * Match amdgpu_ring_commit and gfx_v11_0_ring_set_wptr_gfx. */
        memcpy(&value, source, sizeof(value));
        mb();
        WRITE_ONCE(*(u64 *)target, value);
    } else {
        memcpy(target, source, length);
    }
    return 0;
}

int slate_xtx_bridge_dma_copy_from(u64 handle, u64 offset, u8 *destination, u64 length)
{
    void *origin = slate_xtx_dma_range((struct slate_xtx_dma_buffer *)(uintptr_t)handle, offset, length);

    if (!origin)
        return -EINVAL;

    memcpy(destination, origin, length);
    return 0;
}

void slate_xtx_bridge_dma_free(u64 handle)
{
    struct slate_xtx_dma_buffer *buffer = (struct slate_xtx_dma_buffer *)(uintptr_t)handle;

    dma_free_coherent(buffer->dev, buffer->size, buffer->cpu, buffer->bus);
    kfree(buffer);
}

int slate_xtx_bridge_dma_page_alloc(u64 pdev, u64 *handle, u64 *bus_address)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_dma_page *mapping;

    mapping = kzalloc(sizeof(*mapping), GFP_KERNEL);
    if (!mapping)
        return -ENOMEM;

    mapping->page = alloc_page(GFP_KERNEL | __GFP_ZERO);
    if (!mapping->page)
        goto free_mapping;

    mapping->bus = dma_map_page(&device->dev, mapping->page, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(&device->dev, mapping->bus))
        goto free_page;

    mapping->dev = &device->dev;
    *handle = (u64)(uintptr_t)mapping;
    *bus_address = mapping->bus;
    return 0;

free_page:
    __free_page(mapping->page);
free_mapping:
    kfree(mapping);
    return -ENOMEM;
}

void slate_xtx_bridge_dma_page_free(u64 handle)
{
    struct slate_xtx_dma_page *mapping = (struct slate_xtx_dma_page *)(uintptr_t)handle;

    dma_unmap_page(mapping->dev, mapping->bus, PAGE_SIZE, DMA_BIDIRECTIONAL);
    __free_page(mapping->page);
    kfree(mapping);
}
