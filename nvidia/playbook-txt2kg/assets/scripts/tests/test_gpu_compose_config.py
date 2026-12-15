"""Validate GPU requests with the real Compose parser, without a Docker daemon."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest


ASSETS = Path(__file__).resolve().parents[2]
DOCKER = shutil.which("docker")


@unittest.skipUnless(DOCKER, "Docker CLI with Compose is required")
class GPUComposeConfigTests(unittest.TestCase):
    def check_request(self, filename, driver, device):
        for profiles in ([], ["--profile", "vector-search"]):
            with self.subTest(filename=filename, driver=driver, profiles=profiles):
                result = subprocess.run(
                    [DOCKER, "compose", "-f", f"deploy/compose/{filename}",
                     *profiles, "config", "--format", "json"],
                    cwd=ASSETS,
                    env={**os.environ, "TXT2KG_GPU_DRIVER": driver,
                         "TXT2KG_GPU_DEVICE": device, "NVIDIA_API_KEY": ""},
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                vllm = json.loads(result.stdout)["services"]["vllm"]
                for removed in ("runtime", "gpus", "devices"):
                    self.assertNotIn(removed, vllm)
                self.assertNotIn("NVIDIA_VISIBLE_DEVICES", vllm["environment"])
                requests = vllm["deploy"]["resources"]["reservations"]["devices"]
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0]["driver"], driver)
                self.assertEqual(requests[0]["device_ids"], [device])
                self.assertEqual(requests[0]["capabilities"], ["gpu"])
                self.assertNotIn("count", requests[0])

    def test_vllm_standard_device_request(self):
        self.check_request("docker-compose.vllm.yml", "nvidia", "0")

    def test_vllm_native_cdi_device_request(self):
        self.check_request("docker-compose.vllm.yml", "cdi", "nvidia.com/gpu=0")

    def test_complete_standard_device_request(self):
        self.check_request("docker-compose.complete.yml", "nvidia", "1")

    def test_complete_native_cdi_device_request(self):
        self.check_request("docker-compose.complete.yml", "cdi", "nvidia.com/gpu=GPU-123")


if __name__ == "__main__":
    unittest.main()
