# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests. No Vulkan calls, external model or source media required."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import uuid

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("motion_vk_devices", HERE / "devices.py")
devices = importlib.util.module_from_spec(spec)
spec.loader.exec_module(devices)


class VulkanOrder(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.vkCreateInstance.return_value = 0
        self.lib.vkEnumeratePhysicalDevices.side_effect = self.enumerate
        self.lib.vkGetPhysicalDeviceProperties2.side_effect = self.properties
        self.identities = {1: 6, 2: 3}
        self.vendor = 0x10DE

    def enumerate(self, instance, count, cards):
        count._obj.value = 2
        if cards is not None:
            cards[0] = 1
            cards[1] = 2
        return 0

    def properties(self, card, output):
        prop = output._obj
        prop.type = 2
        prop.vendor = self.vendor
        prop.name = b"Same GPU name"
        prop.pNext.contents.uuid[:] = uuid.UUID(int=self.identities[card]).bytes

    def test_uuids_in_vulkan_order(self):
        with patch.object(ctypes, "CDLL", return_value=self.lib):
            result = devices.enumerate_devices()
        self.assertEqual(result, [
            {"index": i, "name": "Same GPU name", "uuid": f"GPU-{uuid.UUID(int=u)}"}
            for i, u in enumerate((6, 3))
        ])
        self.lib.vkDestroyInstance.assert_called_once()

    def test_fail_closed(self):
        for vendor, second_uuid in [(1, 3), (0x10DE, 0), (0x10DE, 6)]:
            self.vendor = vendor
            self.identities[2] = second_uuid
            with patch.object(ctypes, "CDLL", return_value=self.lib):
                with self.assertRaises(RuntimeError):
                    devices.enumerate_devices()
        self.assertEqual(self.lib.vkDestroyInstance.call_count, 3)


class Cadence(unittest.TestCase):
    def test_conversion_cuts_and_timeline(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            binary = Path(folder) / "cadence"
            subprocess.run([
                "g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                str(HERE / "test_cadence.cpp"), "-o", binary,
            ], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    unittest.main()
