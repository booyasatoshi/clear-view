# SPDX-License-Identifier: Apache-2.0
"""Read physical device UUIDs in Vulkan order, without creating compute queues.

Use the same NVIDIA-only Vulkan ICD environment as the RIFE child. Vulkan
device indices need not match CUDA_VISIBLE_DEVICES or nvidia-smi row numbers.
"""
import ctypes as c
import json
import uuid

P = c.c_void_p
U = c.c_uint32


class ApplicationInfo(c.Structure):
    _fields_ = [
        ("sType", U), ("pNext", P), ("name", c.c_char_p), ("version", U),
        ("engine", c.c_char_p), ("engineVersion", U), ("apiVersion", U),
    ]


class InstanceInfo(c.Structure):
    _fields_ = [
        ("sType", U), ("pNext", P), ("flags", U),
        ("application", c.POINTER(ApplicationInfo)),
        ("layers", U), ("layerNames", P), ("extensions", U), ("extensionNames", P),
    ]


class DeviceID(c.Structure):
    _fields_ = [
        ("sType", U), ("pNext", P), ("uuid", c.c_ubyte * 16),
        ("driverUUID", c.c_ubyte * 16), ("luid", c.c_ubyte * 8),
        ("nodeMask", U), ("valid", U),
    ]


class Properties(c.Structure):
    _fields_ = [
        ("sType", U), ("pNext", c.POINTER(DeviceID)),
        ("apiVersion", U), ("driverVersion", U), ("vendor", U),
        ("device", U), ("type", U), ("name", c.c_char * 256),
        # The rest of Vulkan 1.1 VkPhysicalDeviceProperties (cache UUID,
        # limits and sparse properties) is output only and opaque to us.
        ("unused", c.c_uint64 * 256),
    ]


def _ok(result):
    if result != 0:  # includes VK_INCOMPLETE if enumeration changed
        raise RuntimeError(f"Vulkan enumeration returned VkResult {result}")


def enumerate_devices():
    lib = c.CDLL("libvulkan.so.1")
    lib.vkCreateInstance.argtypes = (c.POINTER(InstanceInfo), P, c.POINTER(P))
    lib.vkEnumeratePhysicalDevices.argtypes = (P, c.POINTER(U), c.POINTER(P))
    lib.vkGetPhysicalDeviceProperties2.argtypes = (P, c.POINTER(Properties))
    lib.vkGetPhysicalDeviceProperties2.restype = None
    lib.vkDestroyInstance.argtypes = (P, P)
    lib.vkDestroyInstance.restype = None
    app = ApplicationInfo(sType=0, apiVersion=(1 << 22) | (1 << 12))  # Vulkan 1.1
    info = InstanceInfo(sType=1, application=c.pointer(app))
    instance = P()
    _ok(lib.vkCreateInstance(c.byref(info), None, c.byref(instance)))
    try:
        count = U()
        _ok(lib.vkEnumeratePhysicalDevices(instance, c.byref(count), None))
        cards = (P * count.value)()
        _ok(lib.vkEnumeratePhysicalDevices(instance, c.byref(count), cards))
        seen = set()
        output = []
        for index, card in enumerate(cards[:count.value]):
            ident = DeviceID(sType=1000071004)
            properties = Properties(sType=1000059001, pNext=c.pointer(ident))
            lib.vkGetPhysicalDeviceProperties2(card, c.byref(properties))
            device = uuid.UUID(bytes=bytes(ident.uuid))
            if not device.int or device in seen:
                raise RuntimeError("Missing or duplicate Vulkan device UUID")
            if properties.vendor != 0x10DE or properties.type != 2:
                raise RuntimeError("Use an NVIDIA-only ICD with discrete GPUs")
            seen.add(device)
            output.append({
                "index": index,
                "name": properties.name.decode("utf-8"),
                "uuid": f"GPU-{device}",
            })
        return output
    finally:
        lib.vkDestroyInstance(instance, None)


if __name__ == "__main__":
    print(json.dumps(enumerate_devices()))
