# Coordinated graphics

Enable Shared system memory in Slate Display to opt into coordinated routing.
When Slate reports memory pressure or less than 4 GiB of launch headroom,
new graphics clients prefer the integrated GPU. A running client keeps its
device. New clients get normal platform selection again when pressure clears
and the budget recovers.

* For Mesa OpenGL, slate-xtx-route samples the driver every 250 ms and
  publishes a drirc default under /run. DRI_PRIME overrides that default.
* For Vulkan, the 32-bit and 64-bit implicit layers sample sysfs at instance
  creation. They expose just the integrated GPU when both the Slate device
  and a single integrated GPU are present under pressure. This also affects
  Vulkan compute. Use SLATE_DISABLE_ROUTING=1 to bypass the layer.
  MESA_VK_DEVICE_SELECT and Slate's explicit GPU overrides take precedence.
  DRI_PRIME by itself does not disable Vulkan routing.
* Slate's launcher still handles application profiles and estimated memory
  requirements. Standalone clients do not need to run the launcher for
  pressure routing. Clients with private loaders, sandboxed driver stacks,
  or direct device access can bypass the defaults.

Building the amd64 Ubuntu package also requires libvulkan-dev and
libc6-dev-i386. Build the Vulkan smoke test with
`cc tests/gpu/test_slate_vulkan.c -lvulkan -o /tmp/slate-vk-test`.
Run it with no arguments to check enumeration and device creation, or
pass the expected single PCI device ID in hexadecimal to check routing.
