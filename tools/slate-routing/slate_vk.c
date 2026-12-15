// Slate's instance-only Vulkan device selection layer. No device or queue hooks.
// Freeze the policy per instance so a count query and the following enumeration
// agree even if another client frees VRAM between them.
#include <vulkan/vk_layer.h>
#include <glob.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SLATE_DRIVER_DIR
#define SLATE_DRIVER_DIR "/sys/bus/pci/drivers/slate_xtx_7900"
#endif

struct route {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next;
    PFN_GetPhysicalDeviceProcAddr physical;
    PFN_vkDestroyInstance destroy;
    PFN_vkEnumeratePhysicalDevices enumerate;
    PFN_vkGetPhysicalDeviceProperties properties;
    PFN_vkEnumeratePhysicalDeviceGroups groups, groups_khr;
    unsigned vendor, device;
    struct route *link;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct route *instances;

// Destruction requires external synchronization by the Vulkan client.
static struct route *lookup(VkInstance instance)
{
    pthread_mutex_lock(&lock);
    struct route *r = instances;
    while (r && r->instance != instance)
        r = r->link;
    pthread_mutex_unlock(&lock);
    return r;
}

static FILE *card_file(const char *card, const char *name)
{
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/%s", card, name);
    return n > 0 && (size_t)n < sizeof(path) ? fopen(path, "re") : NULL;
}

static unsigned attribute(const char *card, const char *name)
{
    FILE *f = card_file(card, name);
    if (!f)
        return 0;
    int value = 0;
    if (fscanf(f, "%i", &value) != 1 || value < 0)
        value = 0;
    fclose(f);
    return value;
}

// Steam Linux Runtime can see host DRM sysfs even when the host's /run
// directory isn't mounted. Read the same live counters as slate-xtx-ctl.
static void read_route(struct route *r)
{
    if (getenv("SLATE_XTX_FORCE_GPU") || getenv("MESA_VK_DEVICE_SELECT"))
        return;
    glob_t cards = {0};
    if (glob(SLATE_DRIVER_DIR "/*:*:*.*", 0, NULL, &cards) == 0 && cards.gl_pathc == 1) {
        const char *card = cards.gl_pathv[0];
        FILE *f = attribute(card, "reserve/shared_gui_mb")
            ? card_file(card, "reserve/vram_moves") : NULL;
        if (f) {
            char line[128];
            unsigned long long budget = UINT64_MAX;
            unsigned pressure = 0;
            while (fgets(line, sizeof(line), f)) {
                if (sscanf(line, "launch_vram_bytes %llu", &budget) != 1)
                    sscanf(line, "under_pressure %u", &pressure);
            }
            fclose(f);
            if (pressure || budget < (4ULL << 30)) {
                r->vendor = attribute(card, "vendor");
                r->device = attribute(card, "device");
            }
        }
    }
    globfree(&cards);
}

static VkResult create_instance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator,
                                VkInstance *out)
{
    const VkBaseInStructure *p = info->pNext;
    while (p && (p->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
                 ((const VkLayerInstanceCreateInfo *)p)->function != VK_LAYER_LINK_INFO))
        p = p->pNext;
    if (!p)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)p;
    VkLayerInstanceLink *link = chain->u.pLayerInfo;
    PFN_vkGetInstanceProcAddr next = link->pfnNextGetInstanceProcAddr;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)next(NULL, "vkCreateInstance");
    if (!create)
        return VK_ERROR_INITIALIZATION_FAILED;
    struct route *r = calloc(1, sizeof(*r));
    if (!r)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    r->physical = link->pfnNextGetPhysicalDeviceProcAddr;
    chain->u.pLayerInfo = link->pNext;
    VkResult result = create(info, allocator, out);
    if (result != VK_SUCCESS) {
        free(r);
        return result;
    }
    r->instance = *out;
    r->next = next;
    r->destroy = (PFN_vkDestroyInstance)next(*out, "vkDestroyInstance");
    r->enumerate = (PFN_vkEnumeratePhysicalDevices)next(*out, "vkEnumeratePhysicalDevices");
    r->properties = (PFN_vkGetPhysicalDeviceProperties)next(*out, "vkGetPhysicalDeviceProperties");
    r->groups = (PFN_vkEnumeratePhysicalDeviceGroups)next(*out, "vkEnumeratePhysicalDeviceGroups");
    r->groups_khr = (PFN_vkEnumeratePhysicalDeviceGroups)next(*out, "vkEnumeratePhysicalDeviceGroupsKHR");
    read_route(r);
    pthread_mutex_lock(&lock);
    r->link = instances;
    instances = r;
    pthread_mutex_unlock(&lock);
    return result;
}

static void destroy_instance(VkInstance instance, const VkAllocationCallbacks *allocator)
{
    pthread_mutex_lock(&lock);
    struct route **pos = &instances;
    while (*pos && (*pos)->instance != instance)
        pos = &(*pos)->link;
    struct route *r = *pos;
    if (r)
        *pos = r->link;
    pthread_mutex_unlock(&lock);
    if (r) {
        r->destroy(instance, allocator);
        free(r);
    }
}

// Only constrain an actual hybrid pair. If either adapter is unavailable,
// leave enumeration entirely to the next layer.
static VkPhysicalDevice selected(struct route *r)
{
    VkPhysicalDevice devices[16], target = VK_NULL_HANDLE;
    uint32_t count = sizeof(devices) / sizeof(*devices);
    if (r->enumerate(r->instance, &count, devices) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    int primary = 0;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props;
        r->properties(devices[i], &props);
        if (props.vendorID == r->vendor && props.deviceID == r->device)
            primary = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            if (target)
                return VK_NULL_HANDLE;
            target = devices[i];
        }
    }
    return primary ? target : VK_NULL_HANDLE;
}

static VkResult enumerate_devices(VkInstance instance, uint32_t *count, VkPhysicalDevice *out)
{
    struct route *r = lookup(instance);
    VkPhysicalDevice gpu = selected(r);
    if (!gpu)
        return r->enumerate(instance, count, out);
    if (out && !*count)
        return VK_INCOMPLETE;
    if (out)
        out[0] = gpu;
    *count = 1;
    return VK_SUCCESS;
}

static VkResult enumerate_groups(VkInstance instance, uint32_t *count, VkPhysicalDeviceGroupProperties *out)
{
    struct route *r = lookup(instance);
    VkPhysicalDevice gpu = selected(r);
    if (!gpu) {
        PFN_vkEnumeratePhysicalDeviceGroups next = r->groups ? r->groups : r->groups_khr;
        return next(instance, count, out);
    }
    if (out && !*count)
        return VK_INCOMPLETE;
    if (out) {
        out->physicalDeviceCount = 1;
        out->physicalDevices[0] = gpu;
        out->subsetAllocation = VK_FALSE;
    }
    *count = 1;
    return VK_SUCCESS;
}

static PFN_vkVoidFunction physical_proc(VkInstance instance, const char *name)
{
    struct route *r = lookup(instance);
    return r && r->physical ? r->physical(instance, name) : NULL;
}

static PFN_vkVoidFunction instance_proc(VkInstance instance, const char *name)
{
    if (!strcmp(name, "vkGetInstanceProcAddr"))
        return (PFN_vkVoidFunction)instance_proc;
    if (!strcmp(name, "vkCreateInstance"))
        return (PFN_vkVoidFunction)create_instance;
    if (!strcmp(name, "vkDestroyInstance"))
        return (PFN_vkVoidFunction)destroy_instance;
    struct route *r = lookup(instance);
    if (!r)
        return NULL;
    if (!r->vendor || !r->device)
        return r->next(instance, name);
    if (!strcmp(name, "vkEnumeratePhysicalDevices"))
        return (PFN_vkVoidFunction)enumerate_devices;
    if ((r->groups && !strcmp(name, "vkEnumeratePhysicalDeviceGroups")) ||
        (r->groups_khr && !strcmp(name, "vkEnumeratePhysicalDeviceGroupsKHR")))
        return (PFN_vkVoidFunction)enumerate_groups;
    return r->next(instance, name);
}

VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
    if (v->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = instance_proc;
    v->pfnGetDeviceProcAddr = NULL;
    v->pfnGetPhysicalDeviceProcAddr = physical_proc;
    return VK_SUCCESS;
}
