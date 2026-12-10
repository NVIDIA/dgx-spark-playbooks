"""GPU startup tests with fake commands; no Docker daemon or GPU needed.

Run: python3 -m unittest discover -s scripts/tests -v
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ASSETS = Path(__file__).resolve().parents[2]
COMMAND_STUB = r"""#!/bin/bash
case "$(basename "$0")" in
  nvidia-smi)
    [ "$TEST_GPU_AVAILABLE" = true ] || exit 1
    echo 'NVIDIA test GPU, 65536 MiB'
    ;;
  docker)
    printf '%s\n' "$*" >> "$TEST_DOCKER_LOG"
    if [ "$1" = info ]; then
      [ "$TEST_DAEMON_AVAILABLE" = true ] || exit 1
      if [ "${2:-}" = --format ]; then
        [[ "$3" = *DiscoveredDevices* ]] || exit 2
        [ "$TEST_DISCOVERY_OK" = true ] || exit 1
        printf '%s\n' "$TEST_CDI_DEVICES"
      fi
    elif [ "$1" = compose ]; then
      [ "$2" != version ] || exit 0
      printf 'gpu-request=%s:%s\n' "$TXT2KG_GPU_DRIVER" "$TXT2KG_GPU_DEVICE" >> "$TEST_DOCKER_LOG"
      exit "$TEST_COMPOSE_EXIT"
    else
      exit 2
    fi
    ;;
  curl|sleep)
    exit 0
    ;;
  *) exit 2 ;;
esac
"""


class StartGPUAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.log = self.directory / "docker.log"
        for name in ("docker", "nvidia-smi", "curl", "sleep"):
            command = self.directory / name
            command.write_text(COMMAND_STUB)
            command.chmod(0o755)
        self.env = {
            **{key: value for key, value in os.environ.items()
               if not key.startswith("TXT2KG_GPU_")},
            "PATH": f"{self.directory}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "TEST_DOCKER_LOG": str(self.log),
            "TEST_GPU_AVAILABLE": "true",
            "TEST_DAEMON_AVAILABLE": "true",
            "TEST_DISCOVERY_OK": "true",
            "TEST_CDI_DEVICES": "",
            "TEST_COMPOSE_EXIT": "0",
        }

    def start(self, *flags, **environment):
        result = subprocess.run(
            ["bash", str(ASSETS / "start.sh"), *flags],
            cwd=ASSETS,
            env={**self.env, **environment},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=False,
        )
        calls = self.log.read_text() if self.log.exists() else ""
        return result, calls

    def test_missing_runtime_alias_does_not_block_standard_gpu_request(self):
        result, calls = self.start("--vllm")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=nvidia:0", calls)
        self.assertIn("up -d --build", calls)
        self.assertNotIn(".Runtimes", calls)
        self.assertNotIn("sudo", result.stdout)

    def test_cdi_device_is_selected_without_runtime_alias(self):
        result, calls = self.start(
            "--vllm", TEST_CDI_DEVICES="nvidia.com/gpu=all\nnvidia.com/gpu=0"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=cdi:nvidia.com/gpu=0", calls)
        self.assertNotIn(".Runtimes", calls)

    def test_cdi_ignores_other_vendors_and_selects_one_gpu(self):
        result, calls = self.start(
            "--vllm", TEST_CDI_DEVICES="other.com/gpu=0\nnvidia.com/gpu=all\nnvidia.com/gpu=GPU-123\nnvidia.com/gpu=1"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=cdi:nvidia.com/gpu=GPU-123", calls)

    def test_vector_profile_keeps_gpu_selection(self):
        result, calls = self.start(
            "--vllm", "--vector-search", TEST_CDI_DEVICES="nvidia.com/gpu=0"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--profile vector-search up -d --build", calls)
        self.assertIn("gpu-request=cdi:nvidia.com/gpu=0", calls)

    def test_old_engine_without_discovery_uses_standard_gpu_request(self):
        result, calls = self.start("--vllm", TEST_DISCOVERY_OK="false")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=nvidia:0", calls)

    def test_explicit_standard_request_overrides_cdi_discovery(self):
        result, calls = self.start(
            "--vllm", TXT2KG_GPU_DRIVER="nvidia", TXT2KG_GPU_DEVICE="1",
            TEST_CDI_DEVICES="nvidia.com/gpu=0"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=nvidia:1", calls)
        self.assertNotIn("DiscoveredDevices", calls)

    def test_explicit_cdi_request_overrides_discovery(self):
        result, calls = self.start(
            "--vllm", TXT2KG_GPU_DRIVER="cdi", TXT2KG_GPU_DEVICE="nvidia.com/gpu=GPU-123"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=cdi:nvidia.com/gpu=GPU-123", calls)
        self.assertNotIn("DiscoveredDevices", calls)

    def test_explicit_auto_selects_cdi(self):
        result, calls = self.start(
            "--vllm", TXT2KG_GPU_DRIVER="auto", TEST_CDI_DEVICES="nvidia.com/gpu=0"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("gpu-request=cdi:nvidia.com/gpu=0", calls)

    def test_invalid_driver_fails_before_build(self):
        result, calls = self.start("--vllm", TXT2KG_GPU_DRIVER="unsupported")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("must be auto, nvidia, or cdi", result.stdout)
        self.assertNotIn("up -d --build", calls)

    def test_host_gpu_warning_does_not_block_a_remote_docker_host(self):
        result, calls = self.start(
            "--vllm", TEST_GPU_AVAILABLE="false", TEST_CDI_DEVICES="nvidia.com/gpu=0"
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("no CPU fallback", result.stdout)
        self.assertNotIn("will run in CPU mode", result.stdout)
        self.assertIn("up -d --build", calls)

    def test_inaccessible_daemon_fails_before_build(self):
        result, calls = self.start("--vllm", TEST_DAEMON_AVAILABLE="false")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertNotIn("up -d --build", calls)

    def test_ollama_stacks_do_not_require_named_runtime(self):
        for flags, compose in (
            ((), "docker-compose.yml"),
            (("--neo4j",), "docker-compose.neo4j.yml"),
        ):
            with self.subTest(flags=flags):
                result, calls = self.start(*flags)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn(compose, calls)
                self.assertNotIn("info --format", calls)

    def test_ollama_retains_cpu_warning(self):
        result, _ = self.start(TEST_GPU_AVAILABLE="false")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Ollama may run in CPU mode", result.stdout)

    def test_compose_failure_remains_nonzero(self):
        result, calls = self.start(
            "--vllm", TEST_COMPOSE_EXIT="1"
        )
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("up -d --build", calls)
        self.assertIn("services failed to start", result.stdout)
        self.assertNotIn("txt2kg is now running", result.stdout)

    def test_help_does_not_check_docker(self):
        result, calls = self.start("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(calls, "")

    def test_conflicting_flags_fail_before_checks(self):
        result, calls = self.start("--vllm", "--neo4j")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Use only one", result.stdout)
        self.assertEqual(calls, "")


if __name__ == "__main__":
    unittest.main()
