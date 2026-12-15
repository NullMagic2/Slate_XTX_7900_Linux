/* Exercise both enumeration paths and real logical device creation, without display ownership. */
#include <vulkan/vulkan.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    setbuf(stdout, NULL);
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo info = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance instance;
    assert(vkCreateInstance(&info, NULL, &instance) == VK_SUCCESS);
    uint32_t n = 0;
    assert(vkEnumeratePhysicalDevices(instance, &n, NULL) == VK_SUCCESS && n > 0);
    VkPhysicalDevice *devices = calloc(n, sizeof(*devices));
    assert(vkEnumeratePhysicalDevices(instance, &n, devices) == VK_SUCCESS);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devices[0], &props);
    printf("%zu-bit: %u device(s), first %s\n", 8 * sizeof(void *), n, props.deviceName);
    if (argc > 1) {
        assert(n == 1 && props.deviceID == strtoul(argv[1], NULL, 16));
        uint32_t count = 0;
        assert(vkEnumeratePhysicalDeviceGroups(instance, &count, NULL) == VK_SUCCESS);
        /* Mesa can expose more groups when it handles a manual device pin. */
        if (!getenv("MESA_VK_DEVICE_SELECT"))
            assert(count == 1);
        VkPhysicalDeviceGroupProperties *groups = calloc(count, sizeof(*groups));
        for (unsigned i = 0; i < count; i++)
            groups[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        assert(vkEnumeratePhysicalDeviceGroups(instance, &count, groups) == VK_SUCCESS);
        int found = 0;
        for (unsigned i = 0; i < count; i++)
            if (groups[i].physicalDeviceCount == 1 && groups[i].physicalDevices[0] == devices[0])
                found = 1;
        assert(found);
        free(groups);
    }
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCount = 1, .pQueuePriorities = &priority };
    VkDeviceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue };
    VkDevice device;
    assert(vkCreateDevice(devices[0], &ci, NULL, &device) == VK_SUCCESS);
    vkDestroyDevice(device, NULL);
    free(devices);
    vkDestroyInstance(instance, NULL);
    return 0;
}
