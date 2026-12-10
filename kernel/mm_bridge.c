// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.mm_bridge
 * Purpose: zeroed kernel buffers that Rust owns, and copies of the VBIOS sources.
 * Created: 2026-12-09
 * Architecture: Rust asks for a buffer (VBIOS copy, ATOM scratch, ATOM workspace) and
 * owns the returned handle through a KernelBuffer owner whose drop frees it. DMA
 * buffers live in dma_bridge.c; this file never decides what to allocate.
 */

#include <linux/acpi.h>
#include <linux/mm.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/vgaarb.h>

#include "bridge.h"
#include "compat.h"

/* A buffer handle: its size followed by the data, from one kvzalloc. */
struct slate_xtx_buffer {
    u64 bytes;
    u8 data[];
};

static int slate_xtx_new_buffer(u64 bytes, struct slate_xtx_buffer **out)
{
    struct slate_xtx_buffer *buffer;

    if (!bytes || bytes > SLATE_XTX_MAX_BUFFER_BYTES)
        return -EINVAL;

    buffer = kvzalloc(sizeof(*buffer) + bytes, GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    buffer->bytes = bytes;
    *out = buffer;
    return 0;
}

int slate_xtx_bridge_alloc_buffer(u64 bytes, u64 *handle)
{
    struct slate_xtx_buffer *buffer;
    int error = slate_xtx_new_buffer(bytes, &buffer);

    if (error)
        return error;

    *handle = (u64)(uintptr_t)buffer;
    return 0;
}

void slate_xtx_bridge_free_buffer(u64 handle)
{
    kvfree((void *)(uintptr_t)handle);
}

int slate_xtx_bridge_buffer_view(u64 handle, u64 *address, u64 *bytes)
{
    struct slate_xtx_buffer *buffer = (struct slate_xtx_buffer *)(uintptr_t)handle;

    *address = (u64)(uintptr_t)buffer->data;
    *bytes = buffer->bytes;
    return 0;
}

/* Copies the whole ACPI VFCT table; Rust finds this card's image inside it. */
int slate_xtx_bridge_fetch_vfct(u64 *handle)
{
#ifdef CONFIG_ACPI
    struct acpi_table_header *header;
    struct slate_xtx_buffer *buffer;
    int error;

    if (!ACPI_SUCCESS(acpi_get_table("VFCT", 1, &header)))
        return -ENODEV;

    error = slate_xtx_new_buffer(header->length, &buffer);
    if (!error) {
        memcpy(buffer->data, header, header->length);
        *handle = (u64)(uintptr_t)buffer;
    }

    acpi_put_table(header);
    return error;
#else
    return -ENODEV;
#endif
}

/* Copies the PCI option ROM, as amdgpu_read_bios does. */
int slate_xtx_bridge_fetch_rom(u64 pdev, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_buffer *buffer;
    void __iomem *rom;
    size_t size;
    int error;

    rom = pci_map_rom(device, &size);
    if (!rom)
        return -ENODEV;

    error = slate_xtx_new_buffer(size, &buffer);
    if (!error) {
        memcpy_fromio(buffer->data, rom, size);
        *handle = (u64)(uintptr_t)buffer;
    }

    pci_unmap_rom(device, rom);
    return error;
}

/* Copies the platform's shadow of the option ROM, as amdgpu_read_platform_bios does. */
int slate_xtx_bridge_fetch_platform_rom(u64 pdev, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_buffer *buffer;
    void __iomem *rom;
    int error;

    if (!device->rom || !device->romlen)
        return -ENODEV;

    rom = ioremap(device->rom, device->romlen);
    if (!rom)
        return -ENOMEM;

    error = slate_xtx_new_buffer(device->romlen, &buffer);
    if (!error) {
        memcpy_fromio(buffer->data, rom, device->romlen);
        *handle = (u64)(uintptr_t)buffer;
    }

    iounmap(rom);
    return error;
}

/*
 * Facts for choosing VBIOS sources: whether the device is removable (ATRM is for
 * on-board devices only) and whether its ROM resource is preferred over a platform
 * copy (a shadowed ROM, or the default VGA device).
 */
int slate_xtx_bridge_vbios_facts(u64 pdev, u32 *removable, u32 *prefer_rom)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct resource *rom = &device->resource[PCI_ROM_RESOURCE];

    *removable = dev_is_removable(&device->dev) || pci_is_thunderbolt_attached(device);
    *prefer_rom = (rom->flags & IORESOURCE_ROM_SHADOW) || device == vga_default_device();
    return 0;
}

#ifdef CONFIG_ACPI
/* One ATRM call: copies up to length bytes of the image at offset; returns the count. */
static int slate_xtx_atrm_call(acpi_handle method, u8 *data, u32 offset, u32 length)
{
    union acpi_object arguments[2];
    struct acpi_object_list list = { .count = 2, .pointer = arguments };
    struct acpi_buffer result = { ACPI_ALLOCATE_BUFFER, NULL };
    union acpi_object *object;
    u32 copied;

    arguments[0].type = ACPI_TYPE_INTEGER;
    arguments[0].integer.value = offset;
    arguments[1].type = ACPI_TYPE_INTEGER;
    arguments[1].integer.value = length;

    if (ACPI_FAILURE(acpi_evaluate_object(method, NULL, &list, &result)))
        return -ENODEV;

    object = result.pointer;
    if (!object || object->type != ACPI_TYPE_BUFFER) {
        kfree(result.pointer);
        return -EINVAL;
    }

    copied = min_t(u32, object->buffer.length, length);
    memcpy(data + offset, object->buffer.pointer, copied);
    kfree(result.pointer);
    return copied;
}
#endif

/*
 * Copies the image from the ACPI ATRM method in pages, as amdgpu_atrm_get_bios does:
 * the first display device whose ACPI node has ATRM answers, up to bytes in total.
 */
int slate_xtx_bridge_fetch_atrm(u64 bytes, u32 page, u64 *handle)
{
#ifdef CONFIG_ACPI
    struct pci_dev *display = NULL;
    struct slate_xtx_buffer *buffer;
    acpi_handle method = NULL;
    u64 offset;
    int error;

    while ((display = slate_xtx_next_display(display))) {
        acpi_handle node;

        if (display->class != PCI_CLASS_DISPLAY_VGA << 8 && display->class != PCI_CLASS_DISPLAY_OTHER << 8)
            continue;

        node = ACPI_HANDLE(&display->dev);
        if (node && ACPI_SUCCESS(acpi_get_handle(node, "ATRM", &method))) {
            pci_dev_put(display);
            break;
        }

        method = NULL;
    }

    if (!method)
        return -ENODEV;

    error = slate_xtx_new_buffer(bytes, &buffer);
    if (error)
        return error;

    for (offset = 0; offset + page <= bytes; offset += page) {
        if (slate_xtx_atrm_call(method, buffer->data, offset, page) < (int)page)
            break;
    }

    *handle = (u64)(uintptr_t)buffer;
    return 0;
#else
    return -ENODEV;
#endif
}
