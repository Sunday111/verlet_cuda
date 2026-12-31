"""Bounded startup probes. No window, simulation stream or particle workload."""

import json
import os
from pathlib import Path
import subprocess
import unittest


EXECUTABLE = Path(__file__).resolve().parents[1] / "build/bin/verlet_cuda"


def probe(*arguments, **environment):
    return subprocess.run(
        [EXECUTABLE, "--klvk", "graphics", "--json", "--safe-graphics", *arguments],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        timeout=30,
    )


class GraphicsRequirements(unittest.TestCase):
    def assert_rejected(self, result, pattern):
        self.assertGreater(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertFalse(report["accepted"])
        self.assertRegex(report["error"].lower(), pattern)

    def test_opengl_is_rejected_before_device_creation(self):
        result = probe("--api", "opengl", VK_DRIVER_FILES="/nonexistent")
        self.assert_rejected(result, "requires vulkan")

    def test_cuda_cannot_be_disabled(self):
        result = probe("--features", "cuda_interop=disabled")
        self.assert_rejected(result, "cuda_interop")

    def test_hidden_cuda_devices_prevent_startup(self):
        result = probe(CUDA_VISIBLE_DEVICES="")
        self.assert_rejected(result, "cuda_interop|cuda-visible|enumerating cuda|rejected devices")

    @unittest.skipUnless(os.environ.get("VERLET_TEST_CUDA") == "1", "requires a CUDA-visible GPU")
    def test_automatic_selection(self):
        result = probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["backend"], "vulkan")
        self.assertTrue(report["features"]["cuda_interop"]["enabled"])


if __name__ == "__main__":
    unittest.main()
