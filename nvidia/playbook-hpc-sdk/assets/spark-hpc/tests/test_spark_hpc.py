"""Offline tests for spark-hpc: addressing plan, routing, cabling inference and generated scripts.

Run: python3 -m unittest discover -s tests -v   (from the devkit directory)
No node is contacted.
"""

import importlib.machinery
import importlib.util
import ipaddress
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent.parent
loader = importlib.machinery.SourceFileLoader("spark_hpc", str(HERE / "spark-hpc"))
spec = importlib.util.spec_from_loader("spark_hpc", loader)
sh = importlib.util.module_from_spec(spec)
loader.exec_module(sh)

CONF = textwrap.dedent("""\
    [cluster]
    mgmt = 192.0.2.11, 192.0.2.12, 192.0.2.13, 192.0.2.14
    names = node1, node2, node3, node4
    user = hpcuser
    ring_prefix = 10.20
    shared = /srv/hpc-shared
    """)


def make_cluster(text=CONF):
    fd, path = tempfile.mkstemp(suffix=".conf")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return sh.Cluster(path)


class SafetyRegressionTests(unittest.TestCase):
    def test_sdk_defaults_to_single_cuda_and_preserves_url_override(self):
        cluster = make_cluster()
        self.assertEqual(cluster.sdk_version, '26.9')
        self.assertEqual(cluster.sdk_cuda, '13.3')
        self.assertEqual(cluster.hpcx_version, '2.50')
        self.assertEqual(cluster.sdk_url, 'https://developer.download.nvidia.com/hpc-sdk/26.9/nvhpc_2026_269_Linux_aarch64_cuda_13.3.tar.gz')
        custom = make_cluster(CONF + '[sdk]\nurl = https://example.com/custom.tar.gz\n')
        self.assertEqual(custom.sdk_url, 'https://example.com/custom.tar.gz')
        newer = make_cluster(CONF + '[sdk]\nversion = 26.11\ncuda = 13.4\n')
        self.assertTrue(newer.sdk_url.endswith('nvhpc_2026_2611_Linux_aarch64_cuda_13.4.tar.gz'))
        with self.assertRaises(SystemExit):
            make_cluster(CONF + '[sdk]\ncuda = invalid\n')

    def test_single_cuda_install_script_uses_matching_archive_directory(self):
        scripts = []

        def run(node, script, **kwargs):
            scripts.append(script)
            return (0, 'present=no') if 'echo present=' in script else (0, 'installed')

        remote = SimpleNamespace(dry=False, name=lambda node: self.cl.names[node],
                                 confirm=lambda _: True, run=run)
        with patch.object(sh, 'cmd_sdk_verify', return_value=True) as verify:
            self.assertTrue(sh.cmd_sdk_install(self.cl, remote, SimpleNamespace(keep_download=False)))
            verify.assert_called_once()
        script = scripts[-1]
        archive = 'nvhpc_2026_269_Linux_aarch64_cuda_13.3'
        self.assertIn(f'tar xpzf {archive}.tar.gz', script)
        self.assertIn(f'./{archive}/install', script)
        self.assertNotIn('cuda_multi', script)
        subprocess.run(['bash', '-n'], input=script, text=True, check=True)

    def test_sdk_reuses_existing_installation_without_download(self):
        remote = SimpleNamespace(dry=False, run=lambda *args, **kwargs: (0, 'present=yes'))
        with patch.object(sh, 'cmd_sdk_verify', return_value=True) as verify:
            self.assertTrue(sh.cmd_sdk_install(self.cl, remote, SimpleNamespace(keep_download=False)))
            verify.assert_called_once()

    def test_benchmark_sampling_and_exclusive_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy(HERE / 'apps/lammps/bench.sh', root / 'bench.sh')
            runner = root / 'run.sh'
            runner.write_text('#!/bin/bash\nmkdir "$OUT" || exit 1\necho "10 Matom-step/s" > "$OUT/stdout.txt"\nsleep 0.1\n')
            runner.chmod(0o755)
            ssh = root / 'ssh'
            ssh.write_text('#!/bin/bash\nif [ "${FAIL_SAMPLER:-0}" = 1 ]; then exit 1; fi\necho "now, 99, 1000, 40, 20"\n')
            ssh.chmod(0o755)
            hostfile = root / 'hostfile'
            hostfile.write_text('node1\n')
            env = dict(os.environ, PATH=f'{root}:/usr/bin:/bin', BENCH_ROOT=str(root / 'results'),
                       RING_HOSTFILE=str(hostfile))
            command = ['bash', str(root / 'bench.sh'), 'lj', '1', '10', '1']
            first = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(first.returncode, 0, first.stderr)
            summary = root / 'results/lj-1n-device-aware-on/summary.txt'
            original = summary.read_bytes()
            second = subprocess.run(command, env=env, capture_output=True, timeout=15)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(summary.read_bytes(), original)
            env.update(BENCH_ROOT=str(root / 'failed'), FAIL_SAMPLER='1')
            failed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('GPU sampling incomplete', failed.stderr)

    def test_lammps_run_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ring').mkdir()
            (root / 'ring/ring-env.sh').write_text('true\n')
            output = root / 'existing'
            output.mkdir()
            sentinel = output / 'stdout.txt'
            sentinel.write_text('keep')
            result = subprocess.run(['bash', str(HERE / 'apps/lammps/run.sh'), 'lj'],
                                    env=dict(os.environ, RING_SHARED=str(root), OUT=str(output)),
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(), 'keep')

    @unittest.skipUnless(shutil.which('cc'), 'C compiler required')
    def test_heat_checked_integer_parser(self):
        source = (HERE / 'examples/heat2d.c').read_text()
        parser = source[source.index('static int parse_integer'):source.index('int main(')]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / 'parse.c'
            test.write_text('#include <stdlib.h>\n#include <stdio.h>\n#include <errno.h>\n#include <limits.h>\n'
                            '#define MPI_COMM_WORLD 0\n#define MPI_Abort(comm, code) exit(code)\n'
                            + parser + '\nint main(int argc, char **argv) { return parse_integer(argv[1], 1, INT_MAX / 8) == 1 ? 0 : 1; }\n')
            binary = root / 'parse'
            subprocess.run(['cc', str(test), '-o', str(binary)], check=True)
            self.assertEqual(subprocess.run([str(binary), '1']).returncode, 0)
            for invalid in ['-1', '0', 'abc', '1x', '999999999999999999999999999']:
                self.assertNotEqual(subprocess.run([str(binary), invalid], capture_output=True).returncode, 0)

    def test_restore_preserves_original_across_repeated_apply(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings"
            target.write_text("original")
            target.chmod(0o600)
            with patch.object(sh, "BACKUP_ROOT", directory + "/backups"):
                apply = sh.put_file("/etc/settings", "first")
                reapply = sh.put_file("/etc/settings", "second")
                restore = sh.restore_file("/etc/settings")
            script = "set -e\nBK=" + directory + "/history\n" + "\n".join([apply, reapply, restore])
            script = script.replace("/etc", directory)
            subprocess.run(["bash", "-c", script], check=True)
            self.assertEqual(target.read_text(), "original")
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)

    def test_restore_removes_created_file_but_refuses_untracked_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "settings"
            with patch.object(sh, "BACKUP_ROOT", directory + "/backups"):
                apply = sh.put_file("/etc/settings", "created")
                restore = sh.restore_file("/etc/settings")
            script = "set -e\nBK=" + directory + "/history\n" + apply + "\n" + restore
            subprocess.run(["bash", "-c", script.replace("/etc", directory)], check=True)
            self.assertFalse(target.exists())
            target.write_text("untracked")
            result = subprocess.run(["bash", "-c", "set -e\n" + restore.replace("/etc", directory)],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(target.read_text(), "untracked")

    def setUp(self):
        self.cl = make_cluster()

    def test_network_verify_reports_missing_mtu(self):
        remote = SimpleNamespace(dry=False, name=lambda node: self.cl.names[node],
                                 run=lambda *args, **kwargs: (255, "unreachable"))
        self.assertFalse(sh.cmd_network_verify(self.cl, remote, SimpleNamespace()))

    def test_storage_verification_rejects_stale_files_and_failed_writes(self):
        class Remote:
            dry = False

            def name(self, node):
                return self_cl.names[node]

            def run(self, node, script, **kwargs):
                if script.startswith("printf %s"):
                    return (1 if node == 2 else 0), ""
                if "check_0=" in script:
                    return 0, "\n".join(f"check_{index}=ok" for index in range(4))
                return 0, ""

        self_cl = self.cl
        self.assertFalse(sh.cmd_storage_verify(self.cl, Remote(), SimpleNamespace()))

    def test_storage_remove_does_not_remove_export_after_client_failure(self):
        calls = []

        def run(node, script, **kwargs):
            calls.append((node, script))
            return (1 if node == 2 else 0), "busy"

        remote = SimpleNamespace(name=lambda node: self.cl.names[node], confirm=lambda _: True, run=run)
        self.assertFalse(sh.cmd_storage_remove(self.cl, remote, SimpleNamespace()))
        self.assertTrue(all(node != 0 for node, _ in calls))
        self.assertIn('findmnt -rn -M', calls[0][1])
        self.assertLess(calls[0][1].index('findmnt -rn -M'), calls[0][1].index('/etc/fstab'))

    def test_rollback_preserves_ring_on_cleanup_failure(self):
        remote = SimpleNamespace(dry=True, yes=False, confirm=lambda _: True)
        args = SimpleNamespace()
        with patch.object(sh, 'cmd_env_remove', return_value=True), \
             patch.object(sh, 'cmd_storage_remove', return_value=False), \
             patch.object(sh, 'cmd_network_remove') as network:
            self.assertFalse(sh.cmd_rollback(self.cl, remote, args))
            network.assert_not_called()

    def test_environment_cleanup_retry_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            self.cl.shared = directory
            ring = Path(directory) / 'ring'
            ring.mkdir()
            environment = ring / 'ring-env.sh'
            environment.write_text('exit 99\n')
            hpcx = Path(self.cl.nvhpc_root()) / 'comm_libs/13.0/hpcx' / f'hpcx-{self.cl.hpcx_version}'
            config = hpcx / 'ompi/etc/openmpi-mca-params.conf'
            config.parent.mkdir(parents=True)
            config.write_text(f'keep\n{sh.MARK_BEGIN}\nmanaged\n{sh.MARK_END}\n')

            def run(node, script, **kwargs):
                if 'found=false' not in script:
                    return 0, ''
                result = subprocess.run(['bash', '-c', script], capture_output=True, text=True,
                                        env=dict(os.environ, PATH='/usr/bin:/bin'))
                return result.returncode, result.stdout + result.stderr

            remote = SimpleNamespace(dry=False, yes=False, name=lambda node: self.cl.names[node],
                                     confirm=lambda _: True, run=run)
            args = SimpleNamespace(system=False)
            with patch.object(sh, 'cmd_storage_remove', side_effect=[False, True]) as storage, \
                 patch.object(sh, 'cmd_limits', return_value=True), \
                 patch.object(sh, 'cmd_tune', return_value=True), \
                 patch.object(sh, 'cmd_network_remove', return_value=True) as network:
                self.assertFalse(sh.cmd_rollback(self.cl, remote, args))
                self.assertFalse(environment.exists())
                network.assert_not_called()
                self.assertTrue(sh.cmd_rollback(self.cl, remote, args))
                self.assertEqual(storage.call_count, 2)
            self.assertEqual(config.read_text(), 'keep\n')
            environment.write_text('keep on failed cleanup\n')
            with patch.object(sh, 'mpi_conf_blocks', return_value=[('/proc/version', '', '')]):
                self.assertFalse(sh.cmd_env_remove(self.cl, remote, args))
            self.assertTrue(environment.exists())
            self.assertTrue(sh.cmd_env_remove(self.cl, remote, args))
            shutil.rmtree(hpcx)
            self.assertTrue(sh.cmd_env_remove(self.cl, remote, args))
            environment.write_text('keep until cleanup can be verified\n')
            self.assertFalse(sh.cmd_env_remove(self.cl, remote, args))
            self.assertTrue(environment.exists())
            remote.run = lambda *args, **kwargs: (1, 'cleanup failed')
            self.assertFalse(sh.cmd_env_remove(self.cl, remote, args))

    def test_ssh_host_key_mismatch_preserves_known_hosts(self):
        self.cl.ssh_key = "~/.ssh/custom_ring_key"
        scripts = []

        class Remote:
            dry = False

            def confirm(self, question):
                return True

            def name(self, node):
                return self_cl.names[node]

            def run(self, node, script, **kwargs):
                if "ssh_host_ed25519_key.pub" in script:
                    return 0, "ssh-ed25519 AAAATEST trusted-host\n"
                if 'ssh-keygen -q -t ed25519' in script:
                    return 0, "ssh-ed25519 AAAAUSER user\n"
                scripts.append(script)
                return 1, "host key mismatch"

        self_cl = self.cl
        self.assertFalse(sh.cmd_ssh_apply(self.cl, Remote(), SimpleNamespace()))
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / '.ssh').mkdir()
            known = home / '.ssh' / 'known_hosts'
            known.write_text('original trust\n')
            scan = home / 'ssh-keyscan'
            scan.write_text('#!/bin/sh\necho "node1 ssh-ed25519 AAAAOTHER"\n')
            scan.chmod(0o755)
            env = dict(os.environ, HOME=tmp, PATH=f"{tmp}:/usr/bin:/bin")
            result = subprocess.run(['bash', '-c', scripts[0]], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(known.read_text(), 'original trust\n')
            self.assertFalse((home / '.ssh' / 'authorized_keys').exists())
            known.write_text('# original trust\n')
            scan.write_text('#!/bin/sh\necho "node1 ssh-ed25519 AAAATEST"\n')
            result = subprocess.run(['bash', '-c', scripts[0]], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = home / '.ssh' / 'config'
            result = subprocess.run(['ssh', '-G', '-F', str(config), 'node3'],
                                    capture_output=True, text=True, check=True)
            self.assertIn('identityfile ~/.ssh/custom_ring_key', result.stdout)
            self.assertIn('identitiesonly yes', result.stdout)

    def test_environment_missing_sdk_is_retryable(self):
        with tempfile.TemporaryDirectory() as directory:
            script = self.cl.render('ring-env.sh').replace(self.cl.shared, directory)
            environment = Path(directory) / 'ring-env.sh'
            environment.write_text(script)
            result = subprocess.run(['bash', '-c', f'. {environment}; result=$?; test "$result" -ne 0 && test -z "${{RING_ENV_LOADED:-}}"'],
                                    capture_output=True)
            self.assertEqual(result.returncode, 0)

    def test_validate_rejects_failed_and_partial_benchmarks(self):
        class Remote:
            dry = False

            def run(self, node, script, **kwargs):
                if 'osu_latency)' in script:
                    return 1, '8 2.5\n'
                if 'osu_bw)' in script:
                    return 0, '4194304 24500\n'
                if any(f'command -v {name}' in script for name in ('osu_allreduce', 'osu_allgather', 'osu_alltoall')):
                    return 0, '8 2.0\n'
                return 0, ''

        results = []
        with patch.object(sh, 'save_validate_report', side_effect=lambda cl, rm, res: results.extend(res.rows) or False):
            sh.cmd_validate(self.cl, Remote(), SimpleNamespace(quick=False))
        pairs = [row for row in results if row['check'].startswith('pair ')]
        collectives = [row for row in results if row['check'] in ('allreduce', 'allgather', 'alltoall')]
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(row['tag'] == 'FAIL' for row in pairs))
        self.assertEqual(len(collectives), 3)
        self.assertTrue(all(row['tag'] == 'FAIL' for row in collectives))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.cl = make_cluster()

    def test_matches_testbed_addresses(self):
        # Ring addresses found on the 2026-11-12 testbed, which used the same plan.
        expect = {
            0: {"enp1s0f0np0": "10.20.0.11", "enP2p1s0f0np0": "10.20.1.11",
                "enp1s0f1np1": "10.20.6.11", "enP2p1s0f1np1": "10.20.7.11"},
            1: {"enp1s0f0np0": "10.20.2.12", "enp1s0f1np1": "10.20.0.12"},
            2: {"enp1s0f0np0": "10.20.4.13", "enp1s0f1np1": "10.20.2.13"},
            3: {"enp1s0f0np0": "10.20.6.14", "enp1s0f1np1": "10.20.4.14", "enP2p1s0f1np1": "10.20.5.14"},
        }
        for p, ifs in expect.items():
            for i, a in ifs.items():
                self.assertEqual(self.cl.addrs(p)[i], a, f"node{p + 1} {i}")

    def test_cables_share_subnets(self):
        for p in range(4):
            for i in sh.NETDEVS:
                q, j = self.cl.expected_peer(p, i)
                a = ipaddress.ip_interface(self.cl.addrs(p)[i] + "/24").network
                b = ipaddress.ip_interface(self.cl.addrs(q)[j] + "/24").network
                self.assertEqual(a, b, f"node{p + 1} {i} and node{q + 1} {j}")

    def test_every_node_reaches_every_address(self):
        owner = {}
        attached = {}
        for p in range(4):
            attached[p] = {}
            for i, a in self.cl.addrs(p).items():
                owner[a] = p
                attached[p][i] = ipaddress.ip_interface(a + "/24").network

        def hop(p, dst):
            d = ipaddress.ip_address(dst)
            for i, net in attached[p].items():
                if d in net:
                    return owner.get(dst), i, None
            for i, routes in self.cl.routes(p).items():
                for dest, via in routes:
                    if d in ipaddress.ip_network(dest):
                        self.assertIn(ipaddress.ip_address(via), attached[p][i], "gateway on the route's interface")
                        return owner[via], i, via
            return None, None, None

        for src in range(4):
            for dst_node in range(4):
                for dst in self.cl.addrs(dst_node).values():
                    p, hops = src, 0
                    while p != dst_node:
                        nxt, _, via = hop(p, dst)
                        self.assertIsNotNone(nxt, f"node{p + 1} has no route to {dst}")
                        if via is None:
                            p = nxt
                        else:
                            p = nxt
                        hops += 1
                        self.assertLessEqual(hops, 2, f"node{src + 1} to {dst} takes more than 2 hops")

    def test_four_routes_per_node(self):
        for p in range(4):
            self.assertEqual(sum(len(r) for r in self.cl.routes(p).values()), 4)

    def test_netplan_and_hosts(self):
        y = self.cl.netplan(0)
        self.assertEqual(y.count("mtu: 9000"), 4)
        self.assertIn("addresses: [10.20.0.11/24]", y)
        self.assertIn("- to: 10.20.4.0/24\n          via: 10.20.6.14", y)
        h = self.cl.hosts_block()
        self.assertIn("10.20.4.13 node3", h)
        self.assertTrue(h.startswith(sh.MARK_BEGIN) and h.strip().endswith(sh.MARK_END))

    def test_hostfile_order(self):
        lines = self.cl.hostfile().splitlines()
        self.assertEqual(lines[:4], ["node1", "node2", "node4", "node3"])
        self.assertEqual(len(lines), 80)
        self.assertEqual(lines[4:8], lines[:4])

    def test_mpi_conf_blocks(self):
        blocks = sh.mpi_conf_blocks(self.cl)
        ucx = [b for p, b, pos in blocks if p.endswith("ucx.conf")]
        self.assertEqual(len(ucx), 2)
        self.assertTrue(all(pos == "first" for p, b, pos in blocks if p.endswith("ucx.conf")))
        self.assertIn("UCX_FENCE_MODE=weak", ucx[0])
        prte = [b for p, b, pos in blocks if "prte" in p][0]
        self.assertIn("prte_default_hostfile = /srv/hpc-shared/ring/hostfile", prte)
        self.assertIn("rmaps_default_mapping_policy = seq", prte)
        self.assertIn("UCX_MEM_BISTRO_GRACE_DURATION=5ms", ucx[0])

    def test_ucc_is_on_with_ring_radix(self):
        blocks = sh.mpi_conf_blocks(self.cl)
        ompi = [b for p, b, pos in blocks if p.endswith("openmpi-mca-params.conf")][0]
        self.assertIn("\ncoll = ^hcoll\n", ompi)
        self.assertIn("coll_ucc_enable = 1", ompi)
        self.assertIn("coll_tuned_reduce_algorithm = 5", ompi)
        # the installed default keeps the HPC-X CL list (basic,hier): no coll_ucc_cls setting line
        self.assertNotRegex(ompi, r"(?m)^coll_ucc_cls")
        ucc = [(p, b, pos) for p, b, pos in blocks if p.endswith("ucc.conf")]
        self.assertEqual(len(ucc), 1)
        self.assertEqual(ucc[0][2], "first")
        self.assertEqual(len([l for l in ucc[0][1].splitlines() if l.endswith("KN_RADIX=2")]), 6)
        self.assertIn("UCC_TL_UCP_TUNE=allgather:@knomial#allgatherv:@knomial#reduce_scatter:@knomial", ucc[0][1])

    def test_ucc_selection_trace(self):
        line = "UCC_COLL INFO  coll_init: Allreduce sum: src={0x1, 1, int32, Host}; CL_BASIC {TL_UCP}, team_id 32768"
        self.assertTrue(sh.ucc_selected(line))
        self.assertTrue(sh.ucc_selected("CL_HIER {TL_SHM, TL_UCP}"))
        self.assertTrue(sh.ucc_selected("CL_BASIC {TL_SHM}"))
        self.assertFalse(sh.ucc_selected(""))
        self.assertFalse(sh.ucc_selected("coll:tuned:allreduce"))

    def test_templates_fully_rendered(self):
        for t in sh.TEMPLATES.iterdir():
            text = self.cl.render(t.name)
            self.assertNotRegex(text, r"@[A-Z_]+@", t.name)


class BundleTests(unittest.TestCase):
    def test_plan_bundle_has_every_persistent_file(self):
        cl = make_cluster()
        with tempfile.TemporaryDirectory() as d:
            sh.write_bundle(cl, Path(d))
            root = Path(d)
            for n in ("node1", "node2", "node3", "node4"):
                for rel in ("etc/netplan/60-spark-ring.yaml", "etc/sysctl.d/90-spark-ring.conf",
                            "etc/systemd/system/spark-ring-forward.service",
                            "etc/security/limits.d/90-spark-hpc-limits.conf", "etc/hosts.append"):
                    self.assertTrue((root / n / rel).exists(), f"{n}/{rel}")
            self.assertTrue((root / "node1/etc/exports.d/hpc-shared.exports").exists())
            self.assertTrue((root / "node3/etc/fstab.append").exists())
            self.assertFalse((root / "node1/etc/fstab.append").exists())
            self.assertEqual(oct((root / "node2/etc/netplan/60-spark-ring.yaml").stat().st_mode & 0o777), "0o600")
            limits = (root / "node1/etc/security/limits.d/90-spark-hpc-limits.conf").read_text()
            self.assertIn("stack      unlimited", limits)
            self.assertIn("memlock    unlimited", limits)
            self.assertTrue((root / "shared/hpcx/ucx/mt/etc/ucx/ucx.conf.prepend").exists())
            self.assertIn("rmaps_default_mapping_policy = seq",
                          (root / "shared/hpcx/ompi/etc/prte-mca-params.conf.append").read_text())
            self.assertTrue((root / "README.txt").exists())


class OutputTests(unittest.TestCase):
    def setUp(self):
        sh.NODE_ORDER = ["node1", "node2", "node3", "node4"]
        sh.JSON_MODE = False

    def test_grid_problems_and_verdict(self):
        r = sh.Results("network verify", verbose=False)
        for n in sh.NODE_ORDER:
            r.add("PASS", "MTU", n, "9000")
            r.add("FAIL" if n == "node3" else "PASS", "diagonal route", n, "no route" if n == "node3" else "ok")
        r.add("PASS", "pair neighbor", "node1-node2", "2.6 us, 24.5 GB/s")
        lines = r.render(color=False)
        text = "\n".join(lines)
        self.assertIn("  Check           node1  node2  node3  node4", text)
        self.assertRegex(text, r"diagonal route\s+PASS\s+PASS\s+FAIL\s+PASS")
        self.assertIn("pair neighbor   node1-node2  PASS", text)
        self.assertIn("FAIL  diagonal route", text)
        self.assertIn("node3  no route", text)
        self.assertIn("Fix: Run 'spark-hpc network apply'", text)
        self.assertEqual(lines[-1], "  1 of 9 checks failed")
        self.assertFalse(any("\033[" in line for line in lines))
        self.assertTrue(all(line == line.rstrip() for line in lines))

    def test_same_detail_is_grouped(self):
        r = sh.Results("x", verbose=False)
        for n in sh.NODE_ORDER:
            r.add("FAIL", "IP forwarding", n, "net.ipv4.ip_forward = 0")
        text = "\n".join(r.render(color=False))
        self.assertIn("node1, node2, node3, node4  net.ipv4.ip_forward = 0", text)

    def test_color_only_when_requested(self):
        r = sh.Results("x", verbose=False)
        r.add("PASS", "MTU", "node1", "9000")
        r.add("PASS", "MTU", "node2", "9000")
        self.assertTrue(any("\033[" in line for line in r.render(color=True)))


class CablingTests(unittest.TestCase):
    def setUp(self):
        self.cl = make_cluster()

    def facts_for(self, physical):
        """physical[p] is the physical position of configured node p."""
        macs = {(p, i): f"02:00:00:00:{p:02x}:{k:02x}" for p in range(4) for k, i in enumerate(sh.NETDEVS)}
        where = {physical[p]: p for p in range(4)}
        facts = {}
        for p in range(4):
            f = {}
            for i in sh.NETDEVS:
                f[f"mac_{i}"] = macs[(p, i)]
                pos = physical[p]
                peer_pos = (pos + 1) % 4 if i in sh.PORT0 else (pos + 3) % 4
                f[f"nbr_{i}"] = macs[(where[peer_pos], sh.PEER_IF[i])]
            facts[p] = f
        return facts

    def test_correct_cabling(self):
        seen = sh.infer_cabling(self.cl, self.facts_for([0, 1, 2, 3]))
        self.assertTrue(all(v == self.cl.expected_peer(*k) for k, v in seen.items()))

    def test_both_functions_of_the_far_port_are_heard(self):
        # Seen on hardware: each interface lists both interfaces of the far port and its own sibling.
        facts = self.facts_for([0, 1, 2, 3])
        sibling = {"enp1s0f0np0": "enP2p1s0f0np0", "enP2p1s0f0np0": "enp1s0f0np0",
                   "enp1s0f1np1": "enP2p1s0f1np1", "enP2p1s0f1np1": "enp1s0f1np1"}
        one = {p: dict(f) for p, f in facts.items()}
        for p in range(4):
            for i in sh.NETDEVS:
                far = sorted([one[p][f"nbr_{i}"], one[p][f"nbr_{sibling[i]}"]])
                facts[p][f"nbr_{i}"] = " ".join(far + [one[p][f"mac_{sibling[i]}"]])
        seen = sh.infer_cabling(self.cl, facts)
        self.assertTrue(all(v == self.cl.expected_peer(*k) for k, v in seen.items()))

    def test_wrong_order_is_detected_and_fixed(self):
        physical = [0, 2, 1, 3]  # configured node2 and node3 are swapped
        seen = sh.infer_cabling(self.cl, self.facts_for(physical))
        self.assertTrue(any(v != self.cl.expected_peer(*k) for k, v in seen.items()))
        self.assertEqual(sh.suggest_order(self.cl, seen), [0, 2, 1, 3])


GNU_SED = subprocess.run(["sed", "--version"], capture_output=True).returncode == 0


class ScriptTests(unittest.TestCase):
    def run_bash(self, script, cwd):
        return subprocess.run(["bash", "-c", script], cwd=cwd, capture_output=True, text=True,
                              env={**os.environ, "BK": str(Path(cwd) / "bk")})

    @unittest.skipUnless(GNU_SED, "the generated scripts target Linux nodes and need GNU sed")
    def test_put_file_and_block_are_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "etc" / "file.conf"
            for _ in range(2):
                r = self.run_bash(sh.put_file(str(target), "a=1\n", mode="600"), d)
                self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(target.read_text(), "a=1\n")
            self.assertEqual(oct(target.stat().st_mode & 0o777), "0o600")
            hosts = Path(d) / "hosts"
            hosts.write_text("127.0.0.1 localhost")
            block = make_cluster().hosts_block()
            for _ in range(2):
                r = self.run_bash(sh.put_block(str(hosts), block), d)
                self.assertEqual(r.returncode, 0, r.stderr)
            text = hosts.read_text()
            self.assertEqual(text.count(sh.MARK_BEGIN), 1)
            self.assertTrue(text.startswith("127.0.0.1 localhost\n"))
            r = self.run_bash(sh.remove_block(str(hosts)), d)
            self.assertEqual(hosts.read_text(), "127.0.0.1 localhost\n")

    @unittest.skipUnless(GNU_SED, "the generated scripts target Linux nodes and need GNU sed")
    def test_put_block_first_keeps_sections_after_ours(self):
        with tempfile.TemporaryDirectory() as d:
            conf = Path(d) / "etc" / "ucx" / "ucx.conf"
            conf.parent.mkdir(parents=True)
            conf.write_text("[Grace Hopper]\nUCX_X=1\n")
            conf.chmod(0o640)
            block = f"{sh.MARK_BEGIN}\nUCX_TLS=rc,tcp\n{sh.MARK_END}\n"
            env = {**os.environ, "UCX": d}
            for _ in range(2):
                r = subprocess.run(["bash", "-c", sh.put_block_first("$UCX/etc/ucx/ucx.conf", block)],
                                   capture_output=True, text=True, env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
            text = conf.read_text()
            self.assertTrue(text.startswith(sh.MARK_BEGIN))
            self.assertEqual(text.count(sh.MARK_BEGIN), 1)
            self.assertTrue(text.endswith("[Grace Hopper]\nUCX_X=1\n"))
            self.assertEqual(oct(conf.stat().st_mode & 0o777), "0o640")
            self.assertTrue((conf.parent / "ucx.conf.before-spark-hpc").exists())
            subprocess.run(["bash", "-c", sh.remove_block("$UCX/etc/ucx/ucx.conf")], env=env, check=True)
            self.assertEqual(conf.read_text(), "[Grace Hopper]\nUCX_X=1\n")

    def test_generated_scripts_parse(self):
        cl = make_cluster()
        for script in (sh.facts_script(cl), sh.CONFLICT_SCAN, sh.MRR_CHECK):
            r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


class ParseTests(unittest.TestCase):
    def test_osu_values(self):
        lat = "# OSU MPI Latency Test v7.5\n# Size          Latency (us)\n8                       2.05\n"
        self.assertEqual(sh.last_value(lat, 8), 2.05)
        coll = "# Size       Avg Latency(us)\n8                      16.20\n1048576              265.00\n"
        self.assertEqual(sh.last_value(coll, 1048576), 265.0)
        self.assertIsNone(sh.last_value("error", 8))

    def test_bad_config_rejected(self):
        with self.assertRaises(SystemExit):
            make_cluster(CONF.replace("/srv/hpc-shared", "/srv"))
        with self.assertRaises(SystemExit):
            make_cluster(CONF.replace("node4", "node3"))


class PersonTests(unittest.TestCase):
    def setUp(self):
        sh.NODE_ORDER = ["node1", "node2", "node3", "node4"]
        sh.JSON_MODE = False
        sh.NEEDS_PERSON = False

    def tearDown(self):
        sh.NEEDS_PERSON = False

    def test_cabling_failure_needs_a_person(self):
        r = sh.Results("check", verbose=False)
        for n in sh.NODE_ORDER:
            r.add("PASS", "ssh", n, "ok")
            r.add("FAIL" if n == "node2" else "PASS", "cabling", n, "port 0 reaches node4 port 1")
        self.assertTrue(r.needs_person())
        self.assertTrue(sh.NEEDS_PERSON)
        text = "\n".join(r.render(color=False))
        self.assertIn("FAIL  cabling (needs a person)", text)
        self.assertTrue(text.endswith("1 of 8 checks failed, 1 of them needs a person"))

    def test_ordinary_failure_does_not(self):
        r = sh.Results("network verify", verbose=False)
        r.add("FAIL", "diagonal route", "node3", "no route")
        r.add("WARN", "NIC hotplug", "node1", "late")
        self.assertFalse(r.needs_person())
        self.assertFalse(sh.NEEDS_PERSON)
        self.assertTrue(r.rows[1]["person"])
        self.assertNotIn("need", r.render(color=False)[-1])

    def test_override(self):
        r = sh.Results("validate", verbose=False)
        r.add("FAIL", "pair neighbor", "node1-node2", "no output", person=False)
        self.assertFalse(r.needs_person())
        r.add("FAIL", "pair neighbor", "node2-node3", "3.3 GB/s")
        self.assertTrue(r.needs_person())


def probe(network=True, limits=True, ssh=4, storage=True, bashrc=True, sudo="yes"):
    yn = lambda b: "yes" if b else "no"
    return {"netplan": yn(network), "hosts": yn(network), "forward": yn(network), "limits": yn(limits),
            "maxreadreq": "no", "ssh_known": str(ssh), "bashrc": yn(bashrc), "sudo_nopass": sudo,
            "storage": yn(storage)}


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.cl = make_cluster()
        sh.NON_INTERACTIVE = False

    def tearDown(self):
        sh.NON_INTERACTIVE = False

    def facts(self, node1_extra=None, **kw):
        f = {p: probe(**kw) for p in range(4)}
        f[0].update(dict(sdk="yes", ring_env="yes", mpi_conf="yes", validate_report="", validate_verdict="",
                         ring_env_mtime="100", validate_mtime="200"))
        f[0].update(node1_extra or {})
        return f

    def states(self, st):
        return {s["step"]: s["state"] for s in st["steps"]}

    def test_scripts_parse(self):
        for text in (CONF, CONF + "storage = existing\n"):
            cl = make_cluster(text)
            for p in range(4):
                r = subprocess.run(["bash", "-n"], input=sh.status_script(cl, p), capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_fresh_cluster(self):
        f = {p: probe(network=False, limits=False, ssh=0, storage=False, bashrc=False) for p in range(4)}
        f[0].update(sdk="no", ring_env="no", mpi_conf="no", validate_report="")
        st = sh.status_from_facts(self.cl, f)
        self.assertEqual(set(self.states(st).values()), {"not done", "not run"})
        self.assertEqual(st["next"], "spark-hpc check, then spark-hpc network apply")

    def test_next_step_in_order(self):
        st = sh.status_from_facts(self.cl, self.facts(ssh=2, storage=False, bashrc=False))
        self.assertEqual(self.states(st)["network"], "done")
        self.assertEqual(self.states(st)["ssh"], "not done")
        self.assertEqual(st["next"], "spark-hpc ssh apply")

    def test_partial_network(self):
        f = self.facts()
        f[2]["netplan"] = "no"
        st = sh.status_from_facts(self.cl, f)
        self.assertEqual(self.states(st)["network"], "partial")
        self.assertEqual(st["next"], "spark-hpc network apply")
        self.assertIs(st["steps"][0]["nodes"]["node3"], False)

    def test_validate_states(self):
        st = sh.status_from_facts(self.cl, self.facts())
        self.assertEqual(self.states(st)["validate"], "not run")
        self.assertEqual(st["next"], "spark-hpc validate")
        st = sh.status_from_facts(self.cl, self.facts(node1_extra=dict(
            validate_report="/srv/hpc-shared/ring/reports/validate-1.txt", validate_verdict="3 of 40 checks failed")))
        self.assertEqual(self.states(st)["validate"], "failed")
        self.assertEqual(st["next"], "spark-hpc validate")
        st = sh.status_from_facts(self.cl, self.facts(node1_extra=dict(
            validate_report="/srv/hpc-shared/ring/reports/validate-2.txt",
            validate_verdict="All 40 checks pass, 2 with warnings")))
        self.assertTrue(all(s["state"] == "done" for s in st["steps"]))
        self.assertTrue(st["next"].startswith("nothing"))

    def test_validate_report_older_than_setup_is_stale(self):
        passed = dict(validate_report="/srv/hpc-shared/ring/reports/validate-3.txt",
                      validate_verdict="All 26 checks pass")
        st = sh.status_from_facts(self.cl, self.facts(node1_extra=dict(passed, validate_mtime="50")))
        self.assertEqual(self.states(st)["validate"], "stale")
        self.assertEqual(st["next"], "spark-hpc validate")
        # after a rollback: ring-env.sh is gone and the earlier steps are undone
        f = {p: probe(network=False, limits=False, storage=False, bashrc=False) for p in range(4)}
        f[0].update(dict(passed, sdk="yes", ring_env="no", mpi_conf="no", validate_mtime="200", ring_env_mtime=""))
        st = sh.status_from_facts(self.cl, f)
        self.assertEqual(self.states(st)["validate"], "stale")
        self.assertEqual(st["next"], "spark-hpc check, then spark-hpc network apply")

    def test_env_needs_hpcx_config_on_node1(self):
        st = sh.status_from_facts(self.cl, self.facts(node1_extra=dict(mpi_conf="no")))
        self.assertEqual(self.states(st)["env"], "partial")
        self.assertEqual(st["next"], "spark-hpc env apply")

    def test_unreachable_node(self):
        f = self.facts()
        del f[3]
        st = sh.status_from_facts(self.cl, f)
        self.assertEqual(st["unreachable"], ["node4"])
        self.assertEqual(self.states(st)["network"], "unknown")
        self.assertIn("ssh-copy-id", st["next"])

    def test_sudo_note_only_when_non_interactive(self):
        f = self.facts(limits=False, sudo="no")
        self.assertEqual(sh.status_from_facts(self.cl, f)["notes"], [])
        sh.NON_INTERACTIVE = True
        notes = sh.status_from_facts(self.cl, f)["notes"]
        self.assertEqual(len(notes), 1)
        self.assertIn("limits still need root", notes[0])


FAKE_SSH = textwrap.dedent("""\
    #!/usr/bin/env python3
    # Stands in for ssh in the command tests. Answers the probes spark-hpc sends with canned output.
    # FAKE_DOWN: address that does not answer. FAKE_NOSUDO: address without passwordless sudo.
    # FAKE_SUDO_FAIL=1: every root script fails.
    import os, sys
    host = next(a for a in sys.argv[1:] if "@" in a).split("@", 1)[1]
    remote = sys.argv[-1]
    if host == os.environ.get("FAKE_DOWN"):
        sys.exit(255)
    nopass = host == os.environ.get("FAKE_NOSUDO")
    if remote.startswith("sudo -S"):
        sys.stdin.read()
        if os.environ.get("FAKE_SUDO_FAIL"):
            print("simulated failure")
            sys.exit(1)
        print("ok")
        sys.exit(0)
    if "netplan=yes" in remote:
        out = ["netplan=yes", "hosts=yes", "forward=yes", "limits=no", "maxreadreq=no", "ssh_known=0",
               "bashrc=no", "storage=no", "sudo_nopass=" + ("no" if nopass else "yes")]
        if host == "192.0.2.11":
            out += ["sdk=no", "ring_env=no", "mpi_conf=no", "validate_report="]
        print("\\n".join(out))
        sys.exit(0)
    if "host=$(hostname)" in remote:
        n = host.rsplit(".", 1)[1]
        print("\\n".join([f"host=spark-{n}", "uid=1000", "gid=1000", "gpu=NVIDIA GB10, 580",
                          "sudo_nopass=" + ("no" if nopass else "yes"), "sdk_present=yes"]))
        sys.exit(0)
    if remote.startswith("bash -c") and "sudo -n true" in remote:
        sys.exit(1 if nopass else 0)
    if "present=yes" in remote:
        print("present=no")
        sys.exit(0)
    if "wget" in remote:
        print("downloading x")
        print("installed")
        sys.exit(0)
    print("ok")
    """)


class CommandTests(unittest.TestCase):
    """Run the tool with a stand-in for ssh. No node is contacted."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "cluster.conf").write_text(CONF)
        fake = d / "fake-ssh"
        fake.write_text(FAKE_SSH)
        fake.chmod(0o755)
        self.env = dict(os.environ, HOME=str(d), SPARK_HPC_SSH=str(fake), NO_COLOR="1",
                        FAKE_NOSUDO="192.0.2.13")
        for k in ("SPARK_HPC_NONINTERACTIVE", "FAKE_DOWN", "FAKE_SUDO_FAIL"):
            self.env.pop(k, None)
        self.conf = str(d / "cluster.conf")

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *args, **extra):
        env = dict(self.env, **extra)
        return subprocess.run(["python3", str(HERE / "spark-hpc"), "-c", self.conf, *args],
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)

    def json_lines(self, r):
        import json
        lines = [line for line in r.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, r.stderr)
        return [json.loads(line) for line in lines]  # every stdout line must be JSON

    def test_status_json(self):
        r = self.run_tool("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        st = self.json_lines(r)[-1]
        self.assertEqual({s["step"]: s["state"] for s in st["steps"]}["network"], "done")
        self.assertEqual(st["next"], "spark-hpc limits apply")
        self.assertEqual(st["sudo"]["node3"], "password")
        self.assertTrue(st["ok"])

    def test_status_text(self):
        r = self.run_tool("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Next: spark-hpc limits apply", r.stdout)
        self.assertRegex(r.stdout, r"network\s+done\s+done\s+done\s+done\s+done")

    def test_confirmation_needs_a_person(self):
        r = self.run_tool("--non-interactive", "limits", "apply", FAKE_NOSUDO="")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("rerun with --yes", r.stderr)

    def test_sudo_password_needs_a_person(self):
        r = self.run_tool("limits", "apply", "--yes", SPARK_HPC_NONINTERACTIVE="1")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("sudo needs a password on node3", r.stderr)

    def test_unreachable_node_is_not_a_sudo_problem(self):
        r = self.run_tool("limits", "apply", "--yes", "--non-interactive", FAKE_DOWN="192.0.2.14")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("cannot reach node4", r.stderr)

    def test_check_unreachable_node_needs_a_person(self):
        r = self.run_tool("check", FAKE_DOWN="192.0.2.14")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("(needs a person)", r.stdout)
        self.assertIn("cannot reach hpcuser@192.0.2.14", r.stdout)
        self.assertNotIn("cannot reach hpcuser@192.0.2.11", r.stdout)

    def test_dry_run_reports_no_results(self):
        r = self.run_tool("limits", "apply", "--dry-run", "--json", "--non-interactive")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = self.json_lines(r)
        self.assertTrue(all(o.get("dry_run") and o["results"] == [] for o in out))

    def test_sdk_install_json_is_pure(self):
        r = self.run_tool("sdk", "install", "--yes", "--json")
        self.json_lines(r)
        self.assertIn("downloading x", r.stderr)

    def test_rollback_reports_failures(self):
        r = self.run_tool("rollback", "--yes", "--json", FAKE_NOSUDO="", FAKE_SUDO_FAIL="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        titles = {o["title"]: o["ok"] for o in self.json_lines(r)}
        self.assertFalse(titles["env remove"])
        self.assertNotIn("network remove", titles)

    def test_rollback_needs_every_node(self):
        r = self.run_tool("rollback", "--yes", FAKE_DOWN="192.0.2.12")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("Nothing was changed", r.stderr)

    def test_bad_config_without_traceback(self):
        Path(self.conf).write_text("[sdk]\nversion = 26\n")
        r = self.run_tool("status")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("Traceback", r.stderr)
        Path(self.conf).write_text(CONF + "[sdk]\nversion = 26\n")
        r = self.run_tool("status")
        self.assertNotIn("Traceback", r.stderr)


class ConflictScanTests(unittest.TestCase):
    def test_mixed_file_is_never_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "netplan").mkdir()
            for i in ("lo", "enP7s7", "enp1s0f0np0", "enp1s0f1np1", "docker0"):
                (d / "net" / i).mkdir(parents=True)
            (d / "netplan" / "50-cloud-init.yaml").write_text(
                "network:\n  ethernets:\n    enP7s7:\n      dhcp4: true\n    enp1s0f0np0:\n      mtu: 9000\n")
            (d / "netplan" / "98-vllm.yaml").write_text("network:\n  ethernets:\n    enp1s0f0np0:\n      mtu: 9000\n")
            (d / "netplan" / "01-nm.yaml").write_text("network:\n  renderer: NetworkManager\n")
            script = sh.CONFLICT_SCAN.replace("/etc/netplan", str(d / "netplan")).replace("/sys/class/net", str(d / "net"))
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout
            self.assertIn("mixed=" + str(d / "netplan" / "50-cloud-init.yaml") + ": enP7s7", out)
            self.assertIn("conflict=" + str(d / "netplan" / "98-vllm.yaml"), out)
            self.assertNotIn("01-nm", out)

if __name__ == "__main__":
    unittest.main()
