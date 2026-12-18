# Build and Run Scientific Applications with NVIDIA HPC SDK

> Multi-node scientific applications with MPI, Kokkos, and mixed-precision LAMMPS

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [Step 1. Connect the cables](#step-1-connect-the-cables)
  - [Step 2. Get the setup tool on node1](#step-2-get-the-setup-tool-on-node1)
  - [Step 3. Check the Sparks and the cabling](#step-3-check-the-sparks-and-the-cabling)
  - [Step 4. Set up the cluster](#step-4-set-up-the-cluster)
  - [Step 5. Review the validation results](#step-5-review-the-validation-results)
  - [Step 6. Run your first program](#step-6-run-your-first-program)
  - [Step 7. Optional practical example: run LAMMPS](#step-7-optional-practical-example-run-lammps)
  - [Step 8. Check that everything survives a restart](#step-8-check-that-everything-survives-a-restart)
  - [Undo the setup](#undo-the-setup)
  - [Next steps](#next-steps)
- [Troubleshooting](#troubleshooting)
  - [Common issues](#common-issues)
  - [Known limitations](#known-limitations)
  - [Get help](#get-help)

---

## Overview

## Basic idea

The DGX Spark HPC Devkit gives scientists and engineers a local platform for developing, testing, and optimizing multi-node GPU scientific applications, including molecular dynamics and materials science simulations. It enables developers to explore optimizations such as FP32 and mixed-precision algorithms before scaling their workloads to datacenter systems.

This playbook guides you through setting up and configuring the devkit, then building and running LAMMPS, a molecular dynamics application, as a practical example. The example uses MPI, Kokkos for performance portability, and demonstrates mixed-precision computation.

A switchless ring needs a few settings that a default installation does not have. The nodes need
routes to reach the one opposite node they are not cabled to, a folder that all four share, and MPI settings
that keep traffic on the cables. This playbook sets all of that up, then checks every node and every
network path.

```text
node1 ---- node2
  |          |
node4 ---- node3
```

Each Spark connects to its two neighbors with QSFP cables. Neighbors talk directly at 200 Gb/s with
RDMA. The two pairs across the square, node1 and node3, and node2 and node4, talk through a neighbor
over TCP, which is slower. The QSFP ring needs no high-speed switch; a separate management network
provides SSH access to the Sparks.

## What you'll accomplish

Run the `spark-hpc` setup tool from the first Spark. It configures the network,
the shared folder, the HPC SDK and MPI on all four Sparks, then tests them. The result is a plain
`mpirun -np 4 ./app` that runs across all four GPUs from any node.

An optional step builds and runs LAMMPS, a widely used molecular dynamics code, on all four GPUs.

## What to know before starting

- How to open a terminal and connect to a Spark over SSH.
- How to edit a file with `nano` or another editor.
- How to edit system files with `sudo`, and basic Linux networking.
- Basic compilation and MPI concepts.

## Supported hardware platforms

| Hardware platform | OS | Memory | Recommended default local settings | Multi-node capable hardware | Cabling |
|---|---|---|---|---|---|
| **DGX Spark (GB10)** | DGX OS 7 | **128 GB unified memory per node** | HPC SDK 26.9, CUDA 13.3, HPC-X 2.50. Use the toolkit defaults in [`cluster.conf.example`](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-hpc-sdk/assets/spark-hpc/cluster.conf.example); `spark-hpc setup` applies the ring networking and MPI settings. | Yes — **four DGX Sparks required** for this workflow. | Four QSFP cables in a direct ring; no high-speed switch required. |

## Prerequisites

This playbook configures the four-node ring network itself; no separate networking playbook is required.

**Hardware requirements**

- Four DGX Sparks with 128 GB unified memory per node and four QSFP cables.
- Ethernet connections to a shared management network, with SSH access from node1 to all four Sparks.
- A keyboard and monitor for any Spark that still needs its first-boot setup.

**Software and access requirements**

- The same user account on all four Sparks, with the same user ID and group ID, and the right to use
  `sudo`. Passwordless `sudo` is not required.
- Internet access.
- At least 70 GB of free disk space on the first Spark for SDK installation.
- The NVIDIA HPC SDK 26.9 (or later) for Linux aarch64, single-CUDA package. The toolkit downloads
  version 26.9 by default.

## Ancillary files

All required assets are available [in this playbook's assets folder](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-hpc-sdk/assets).

- [Download the toolkit](https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/playbook-hpc-sdk/assets/spark-hpc.tar.gz).
- `spark-hpc/` contains the setup tool, example configuration, templates, example programs,
  LAMMPS scripts to download, build, and run, and developer guides.

## Time & risk

- **Estimated time:** 60 MIN, depending on network speed for the 6.9 GB SDK download. Allow extra
  time for the optional LAMMPS build.
- **Risk level:** Medium. Setup changes ring networking, firewall forwarding, user limits, NFS,
  MPI settings, and shell startup files. Node1 exports the shared folder. Management-port settings
  are unchanged.
- **Rollback:** Run `spark-hpc rollback` to undo setup changes. The installed SDK and shared data remain.
- **Last updated:** 11/23/2026 — HPC SDK 26.9 with HPC-X 2.50.

## Instructions

## Instructions: set up the cluster with the spark-hpc tool

You will cable four DGX Sparks into a ring, then run one tool from the first Spark. The tool sets up
the network between the Sparks, a shared folder, the NVIDIA HPC SDK and MPI, and then tests every
Spark and every network path. At the end you run a small simulation across all four GPUs.

The tool asks before every change, keeps a backup of every file it replaces, and can undo the whole
setup.

### Step 1. Connect the cables

Label the Sparks node1 through node4, then follow the **Four-device direct ring** section of
[Cable the Devices](https://build.nvidia.com/spark/connect-multiple-sparks/cable-devices).
Use that section for physical cabling only; this playbook's setup tool configures the network in
Step 4, so do not continue into the other playbook's network configuration steps.

Connect each Spark’s RJ45 Ethernet port to the management switch. Ensure all four Sparks and your
computer are on the same management network. Power on the Sparks. If any QSFP cables were connected
or moved while a Spark was running, restart that Spark before continuing.

Once all four Sparks are cabled and powered on, continue to Step 2 to identify each Spark’s
management IP address and download and configure the setup tool on node1.

### Step 2. Get the setup tool on node1

**First, find the management network address of each Spark.**

Open a terminal on node1, either at its screen or over SSH from your computer. On each Spark, run:

```bash
ip -4 -br addr show enP7s7 | awk -v field=3 '{print $field}' | cut -d/ -f1
```

**Then, put the tool in your home folder on node1 and enter the four addresses, node1 first.**

Download and verify the toolkit on node1. For a fresh setup, the commands below create
`~/spark-hpc`; if that directory already exists, preserve its files and `cluster.conf` before
starting again in a new directory. The download stops rather than overwriting an existing toolkit.

```bash
(
  set -e
  cd "$HOME"
  test ! -e spark-hpc || { echo "$HOME/spark-hpc already exists; preserve it before continuing."; exit 1; }
  curl -fL --retry 3 "https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/playbook-hpc-sdk/assets/spark-hpc.tar.gz" -o spark-hpc.tar.gz
  curl -fL --retry 3 "https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/playbook-hpc-sdk/assets/spark-hpc.tar.gz.sha256" -o spark-hpc.tar.gz.sha256
  sha256sum -c spark-hpc.tar.gz.sha256
  tar -xzf spark-hpc.tar.gz
)
```

After the download succeeds, configure the toolkit:

```bash
cd ~/spark-hpc
cp cluster.conf.example cluster.conf
nano cluster.conf
```

Use fixed management IP addresses for all four Sparks.
In the editor, change the `mgmt =` line to the four addresses in the order node1, node2, node3,
node4, separated by commas. Save with Ctrl+O and exit with Ctrl+X.

**Next, copy node1's SSH public key to all four Sparks.**

Run these commands **on node1** from `~/spark-hpc`, using the shared user account. They create a key
if needed and copy its public key to every address in `cluster.conf`, including node1:

```bash
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
for h in $(sed -n 's/^mgmt *= *//p' cluster.conf | tr ',' ' '); do
  ssh-copy-id -i ~/.ssh/id_ed25519.pub "$h"
done
```

Verify each Spark's host-key fingerprint before accepting it, and enter the account password when
prompted. Copy only the public key. If your key has a passphrase, load it into `ssh-agent` first.

**Then, verify all four connections from that same terminal on node1:**

```bash
for h in $(sed -n 's/^mgmt *= *//p' cluster.conf | tr ',' ' '); do
  printf '\nChecking %s\n' "$h"
  ssh -o BatchMode=yes -o ConnectTimeout=10 -i ~/.ssh/id_ed25519 "$h" hostname
done
```

**Success:** Every address, including node1 itself, prints the expected Spark hostname without
asking for a password. Fix any failed connection before continuing to Step 3.

### Step 3. Check the Sparks and the cabling

**First, run the check.**

```bash
./spark-hpc check
```

This checks that node1 can reach every Spark, that they run the same software,
that all four QSFP cables are connected, and which Spark each cable reaches.

**If any line in the output says `FAIL`, fix it using the table below.**

`WARN` lines, for example a slightly different DGX OS build on one Spark, do not stop the setup. The
most common problems:

| Message | What to do |
|---|---|
| `FAIL ssh` | Repeat the `ssh-copy-id` command in Step 2 for that address. |
| `FAIL QSFP links ... not up` | Reseat or replace the QSFP cable on that port. |
| `FAIL cabling ... expected ...` | Move the cable as the message says, then restart the Sparks whose cables moved. If the tool prints a new `mgmt =` line instead, your cabling is fine and the Sparks are in a different order. Copy that line into `cluster.conf`. |
| `WARN NIC hotplug` | A cable was probably plugged in after that Spark started. Restart it. |
| `FAIL uid and gid` | The user account was created differently on one Spark. Ask your administrator to make the user and group IDs match. |
| `FAIL disk space` | Free up space on node1. |
| `FAIL HPC SDK download` | node1 cannot reach the NVIDIA download site. Check its internet access and any proxy. |

**Success:** `./spark-hpc check` ends with `All ... checks pass`.

### Step 4. Set up the cluster

**First, start the setup inside `tmux`.**

Setup downloads and installs HPC SDK 26.9 with CUDA 13.3 on node1. The download is approximately
6.9 GB; completion time depends on network speed. tmux keeps setup running if your connection drops.
The default stack includes HPC-X 2.50. If you select another HPC SDK release, update the SDK, CUDA,
and HPC-X settings in `cluster.conf` together and rerun validation.

```bash
tmux new -s setup
./spark-hpc setup
```

If SDK 26.9 is already installed at the configured location, setup verifies and reuses it.

**Then, answer each question.**

The tool asks for your password once, repeats the check from Step 3, then asks before each part:

1. **Network.** Sets up the connections between the Sparks and checks them.
2. **Limits.** Removes the stack size limit that crashes many HPC codes, for every user.
3. **SSH.** Lets every Spark log in to every other Spark.
4. **Shared folder.** Shares `/srv/hpc-shared` from node1 with the other Sparks.
5. **HPC SDK.** Downloads and installs the HPC SDK into the shared folder. This is the long part.
6. **Environment.** Configures MPI for the ring and loads the HPC SDK in every new terminal.
7. **Validation.** Runs the tests described in Step 5.

Answer `y` to each question. If a part fails, the tool stops and shows what went wrong. Fix it and
run `./spark-hpc setup` again. Parts that are already done are quick. `./spark-hpc status` shows
which parts are done and the next command at any time.

If your connection drops, log in to node1 again and run `tmux attach -t setup`.

**Success:** The setup prints a validation summary and ends with `Setup finished`. It then asks you
to restart all four Sparks later, after you review the results and run the examples.

### Step 5. Review the validation results

At the end of Step 4, the setup tool automatically runs validation tests and prints a summary like
the example below. Review the results to confirm that the cluster is ready to use.

**First, read the summary.**

| Test | What it shows |
|---|---|
| `OpenACC on the GPU` | The HPC SDK compiler builds GPU code, and it runs on every Spark. |
| `launch 4 ranks`, `MPI hello, 4 ranks` and `MPI hello, 8 ranks` | MPI starts programs on all four Sparks. |
| `rank order from node2` | Programs are placed the same way whichever Spark starts them. |
| `heat2d, 4 ranks` | A small simulation runs across all four GPUs. |
| `pair neighbor` | About 2 to 3 microseconds and about 24 GB/s between cabled Sparks. |
| `pair diagonal` | Slower, a few GB/s, because traffic goes through a neighbor. |
| `allreduce`, `allgather` and `alltoall` | Group operations across all four Sparks. |
| `UCC selected` and `UCC radix` | The collective library is in use, with the settings that keep it on the cables. |
| `transport` and `management port` | MPI uses the fast cables and not the management network. |
| `MPI_Accumulate` | MPI one-sided operations work. |

`WARN` means a result is slower than expected but works. `FAIL` means something does not work. The
full report is saved in `/srv/hpc-shared/ring/reports/`.

**Then, run the tests again at any time:**

```bash
./spark-hpc validate
```

**Success:** Every test shows `PASS`, or `WARN` with an explanation you accept.

### Step 6. Run your first program

**Open a new terminal on node1 so that the new settings load, then run:**

```bash
cd /srv/hpc-shared/examples
mpirun -np 4 ./mpi_hello
mpirun -np 4 ./heat2d
```

The first command prints one line from each Spark. The second runs a heat diffusion simulation on all
four GPUs and prints how fast it ran.

To build and run your own programs, see the getting started guide, `docs/GETTING-STARTED.md` in the
toolkit.

**Success:** `mpi_hello` prints four lines, one from each Spark, and `heat2d` prints its time and
cell updates per second.

### Step 7. Optional practical example: run LAMMPS

This practical example uses the LAMMPS September 30, 2026 release with MPI communication between
nodes, the Kokkos performance portability layer, and mixed-precision computation. The official source
is [lammps/lammps on GitHub](https://github.com/lammps/lammps); this workflow uses the exact release tag
[`stable_30Sep2026_update1`](https://github.com/lammps/lammps/tree/stable_30Sep2026_update1).

**First, build the mixed-precision executable on node1.**

```bash
LAMMPS_TAG=stable_30Sep2026_update1 KOKKOS_PREC=mixed ~/spark-hpc/apps/lammps/build.sh
```

The `build.sh` script downloads LAMMPS from its official GitHub repository if the source is not
already present.

The script supplies these CMake settings; you do not need to enter them separately:

| Build setting | Purpose |
|---|---|
| `CMAKE_BUILD_TYPE=Release` | Build an optimized executable. |
| `BUILD_MPI=yes`, `BUILD_OPENMP=no` | Use MPI ranks across the nodes, without OpenMP threads. |
| `PKG_KOKKOS=yes`, `Kokkos_ENABLE_CUDA=yes`, `Kokkos_ENABLE_SERIAL=yes` | Enable Kokkos CUDA and serial backends. |
| `Kokkos_ARCH_BLACKWELL121=ON` | Target the GB10 GPU architecture. |
| `KOKKOS_PREC=mixed` | Use FP32 calculations with FP64 accumulation of forces, energy, and virial. |
| `PKG_MANYBODY=yes` | Include Tersoff and EAM for the additional examples in the toolkit. |
| `CMAKE_CXX_COMPILER=<source>/lib/kokkos/bin/nvcc_wrapper` | Build CUDA code with Kokkos's compiler wrapper; the script selects GCC and the HPC SDK MPI wrappers. |

**Note:** This example explicitly uses
[KOKKOS mixed precision](https://docs.lammps.org/Build_extras.html#kokkos): FP32 calculations with
FP64 accumulation.

A successful build prints the installed `KOKKOS` and `MANYBODY` packages and a `PASS` line.

**Then, run the same Lennard-Jones workload on one Spark and on four.**

```bash
~/spark-hpc/apps/lammps/run.sh lj 1 1000
~/spark-hpc/apps/lammps/run.sh lj 4 1000
```

Both commands use 8,192,000 atoms, box replication `8 4 8`, and 1,000 timesteps. They change only
the number of MPI ranks, keeping the total problem size fixed:

| Run | MPI ranks | GPU placement | Expected MPI processor grid |
|---|---|---|---|
| One Spark | 1 (`mpirun -np 1`) | One rank on node1, using its GPU | `1 by 1 by 1` |
| Four Sparks | 4 (`mpirun -np 4`) | One rank and one GPU per node, in hostfile order node1, node2, node4, node3 | `2 by 1 by 2` |

The run script enables Kokkos GPU execution with `-k on g 1 -sf kk`. For Lennard-Jones it uses
`neigh full newton off comm device binsize 2.8 gpu/aware on`: halo data is packed on the GPU and
passed to CUDA-aware MPI. The hostfile, UCX transport settings, and UCC ring tuning come from
`spark-hpc setup`; no additional tuning command is required for this example. Use the script defaults
and leave optional overrides such as `COLL`, `SIZE`, `COMM`, and `GPU_AWARE` unset for this comparison.

Each run prints a `Result:` line with its output directory. In that directory:

- `stdout.txt` should report `KOKKOS mode` enabled, the expected MPI processor grid, and a
  `Loop time` line for 1,000 steps with 8,192,000 atoms, followed by a `Performance:` line.
- `procmap.txt` should show one rank on node1 for the single-node run, or four ranks on four
  distinct hosts for the four-node run. Compare the host names with the nodes in `cluster.conf`.
- `metadata.txt` records the command and software details so you can compare equivalent runs.

**Example performance for this workload:**

| Sparks / MPI ranks | Reference Lennard-Jones throughput (million atom-steps/s) | Relative throughput |
|---|---|---|
| 1 / 1 | 175.5 | 1.00x |
| 4 / 4 | 624.0 | Approximately 3.55x |

For a step-by-step walkthrough that explains the output and how to compare runs, see
`~/spark-hpc/docs/RUNNING-AN-APPLICATION.md` in the toolkit.

**Success:** Both runs finish without errors and print `Loop time`, `Performance:`, and `Result:`
with the rank counts shown above.

This example demonstrates building and running mixed-precision LAMMPS across the cluster and
measuring its scaling. When adapting the example to your own LAMMPS simulations, compare relevant
physical results with a validated reference to confirm that mixed precision meets your accuracy
requirements.

### Step 8. Check that everything survives a restart

**Restart all four Sparks. When they are back, run on node1:**

**Note:** Restart node1 last.

```bash
cd ~/spark-hpc
./spark-hpc network verify
./spark-hpc storage verify
./spark-hpc limits verify
./spark-hpc validate
```

Every setting is stored in a file, so nothing needs to be rerun before a job.

**Success:** All four commands pass without running the setup again.

### Undo the setup

```bash
cd ~/spark-hpc
./spark-hpc rollback
```

This removes the MPI settings, the shared folder mounts, the limits file, the optional MaxReadReq
service and the network settings from all four Sparks. The installed HPC SDK, the files in
`/srv/hpc-shared` and the SSH keys stay. If any part fails, the command lists it and exits with an
error. Restart all four Sparks afterwards.

For toolkit-managed system configuration files, rollback restores the original file if one existed
before setup, and removes the file only if the toolkit created it. Original-file records are under
`/var/backups/spark-hpc/originals`. If an older toolkit installation has no ownership record, cleanup
stops rather than deleting that file; inspect the dated backups under `/var/backups/spark-hpc` and
restore the original configuration manually. If shared-storage cleanup fails, the ring is left
running so you can release busy mounts and retry. Restart only after cleanup succeeds.

### Next steps

- Build and run your own MPI and GPU programs with `docs/GETTING-STARTED.md` in the toolkit.
- Follow `docs/RUNNING-AN-APPLICATION.md` for a guided LAMMPS walkthrough with scaling experiments.
- Use the Troubleshooting tab if a check fails or a job misbehaves.

#### Resources

- [NVIDIA HPC SDK documentation](https://docs.nvidia.com/hpc-sdk/)
- [NVIDIA HPC-X](https://developer.nvidia.com/networking/hpc-x)
- [DGX Spark support](https://www.nvidia.com/en-us/support/dgx-spark/)

## Troubleshooting

## Troubleshooting

### Common issues

The **Applies to** column distinguishes the toolkit from the manual configuration reference example listed in the playbook resources.
"Both" applies to both. **Toolkit** fixes use the toolkit on node1; **Reference** fixes
refer to steps in that example, not another playbook tab.

#### Downloads setup and software environment

| Symptom | Applies to | Cause | Fix |
|---|---|---|---|
| Downloading the toolkit archive or checksum fails, including an HTTP 404 error. | Toolkit | The download URL is unavailable, or network/proxy access failed. | Confirm you are using the current playbook's download URLs. Check network/proxy access for connection failures. Report persistent 404 errors with the failed URL. |
| Checksum verification reports spark-hpc.tar.gz: FAILED. | Toolkit | The archive does not match the checksum file, possibly because the files are from different releases or the download is incomplete. | Download a fresh archive and its matching checksum from the same release. Rerun verification and continue after it reports OK. |
| `mpirun: command not found`, or `mpirun` or `prted` is not found on a remote node. | Both | The shell did not load `ring-env.sh`, or the shared folder is not mounted there. | Open a new terminal. Run `ssh node3 'command -v mpirun'` to check a remote node. **Toolkit:** run `./spark-hpc env verify`. **Reference:** fix the `~/.bashrc` line from Step 5 or the mount from Step 3. |
| `UCX_LOG_LEVEL=info` reports `libmlx5.so.1: version MLX5_1.25 not found`, and `ucx_info -d` lists `rc_verbs` but no `rc_mlx5`. | Both | The UCX in HPC-X 2.50 was built against a newer `rdma-core` than DGX OS 7 provides. | Expected. Point-to-point and collectives work over `rc_verbs`. Do not upgrade `rdma-core` or install DOCA-OFED. A source-built UCX is described in the manual configuration reference example. |
| Ranks report different UCX versions or library paths with `UCX_LOG_LEVEL=info`. | Both | The nodes use different MPI or UCX installations, or `ring-env.sh` is not loaded in remote shells. | Check that the `ring-env.sh` line is the first line of `~/.bashrc` on every node, and that `/srv/hpc-shared` is mounted. |
| Sourcing `hpcx-init.sh` fails with `unbound variable`. | Both | The script that loads it uses `set -u`. | Load `ring-env.sh` before `set -u`, or do not use `set -u` in that script. |
| `spark-hpc` stops with `sudo needs a password` or `confirmation needed`, with exit status 3. | Toolkit, with a coding agent | The command ran with `--non-interactive`, so it would not prompt. | Allow passwordless sudo for the setup, or run that step yourself in a terminal. For a confirmation, review the plan the command printed and run it again with `--yes`. |

#### Network and shared storage

| Symptom | Applies to | Cause | Fix |
|---|---|---|---|
| A ping to a neighbor fails although both QSFP interfaces are `UP`. | Both | The cable goes to the wrong port, or an older Netplan file still configures the interface. | **Toolkit:** run `./spark-hpc check`, which names the misplaced cable. **Reference:** compare the cabling with Step 1, then run `sudo grep -l -E 'enp1s0f\|enP2p1s0f' /etc/netplan/*.yaml` and disable every file except `60-spark-ring.yaml`. In a file that also configures the management port, delete only the QSFP entries. |
| `network apply` stops and says a Netplan file configures the QSFP ports together with other interfaces. | Toolkit | The tool never disables a file that also configures the management port or another interface. | Edit that file by hand. Delete only the QSFP interface entries and keep the rest. Run `sudo netplan apply`, then `./spark-hpc network apply` again. |
| Ranks on diagonal nodes hang, or a ping to a diagonal node gets no reply. | Both | A diagonal route, IP forwarding or the FORWARD rule is missing on at least one Spark. Restarting Docker can push its rules ahead of the ring rule. | **Toolkit:** run `./spark-hpc network verify`, then `./spark-hpc network apply` if it fails. **Reference:** on every node, check `ip route`, `sysctl net.ipv4.ip_forward` and `sudo iptables -S FORWARD \| head -3`, then run `sudo systemctl restart spark-ring-forward.service`. |
| After a restart, the QSFP MTU is 1500 or the ring addresses are missing. | Both | Netplan did not apply `60-spark-ring.yaml`, usually because another file configures the same interfaces. | Run `sudo netplan get` to see the merged result. **Toolkit:** run `./spark-hpc network apply`. **Reference:** disable the conflicting file and run `sudo netplan apply`. |
| `/srv/hpc-shared` is empty on a Spark, or a command on it hangs. | Both | node1 or the ring is down. The automount waits for the server. | Start node1 and check the ring. **Toolkit:** run `./spark-hpc storage verify`. **Reference:** run the pings from Step 2, then `ssh node1 systemctl status nfs-kernel-server`. |
| `sudo ./script` fails with `Permission denied` on node2 to node4 for a script in the shared folder. | Reference | NFS root squashing: root on a client cannot read a directory that excludes other users. | Copy the script to a local directory such as `/tmp` first, or keep the shared folder at mode 0755. |

#### MPI and GPU application errors

| Symptom | Applies to | Cause | Fix |
|---|---|---|---|
| A four-rank job hangs, or aborts with `UD endpoint ... unhandled timeout error`, `Endpoint timeout` or `failed to exchange addresses`. | Both | UCX has no ring settings and tried RDMA, or the wrong interface, to a diagonal node. | **Toolkit:** run `./spark-hpc env verify`, then `./spark-hpc env apply` if it fails. **Reference:** check `ucx_info -c \| grep -E 'TLS\|SUBNET'` on every node. If the values are missing, repeat the UCX part of Step 5, at the top of both `ucx.conf` files. |
| MPI aborts with `no active messages transport` or `Destination is unreachable`. | Both | `UCX_TLS` has no `tcp`, or `UCX_NET_DEVICES` has no QSFP network interface, so the diagonal pairs have no path. | Restore the ring settings with `./spark-hpc env apply`, or with the UCX block from Step 5 at the top of both `ucx.conf` files. Never remove `tcp` on the ring. |
| `MPI_Accumulate` or another one-sided atomic aborts with `ucp_atomic_cswap64 failed: -1` after `Work Request Flushed Error`, or with `remote access error`. | Both | A UCX issue on the `rc_verbs` path, triggered by the fence that Open MPI 5 issues. | Check that `ucx_info -c` shows `UCX_FENCE_MODE=weak`, also in `$UCX/mt/etc/ucx/ucx.conf`. **Toolkit:** run `./spark-hpc env verify`. |
| An intermittent assertion in `proto_select.c` at startup. | Both | A known UCX issue with several RDMA devices per node. | Use one PCIe path per port: `UCX_NET_DEVICES=rocep1s0f0:1,rocep1s0f1:1,enp1s0f0np0,enp1s0f1np1`. Large-message bandwidth to neighbors drops by up to half. |
| `There are not enough slots available`, or a mapping error with `--host`. | Both | With the `seq` policy, each rank needs its own host entry. | Leave out `--host` to use the ring hostfile, which allows 80 ranks, or list one entry per rank, for example `--host node1,node2,node1,node2`. |
| `UCP worker does not support MPI_THREAD_MULTIPLE` or `PML UCX could not be selected`. | Both | Open MPI loaded a UCX built without thread support. Open MPI in HPC-X 2.50 loads the multithreaded UCX by itself, so this points to another MPI stack or a changed `LD_LIBRARY_PATH`. | Put `$UCX/mt/lib` first in `LD_LIBRARY_PATH`, or load HPC-X with `hpcx-mt-init.sh`. |
| A program crashes with a segmentation fault at startup or in an OpenMP region. | Both | The default 8 MB stack is too small. | Check that `ulimit -s` shows `unlimited` in a new login. **Toolkit:** run `./spark-hpc limits verify`. **Reference:** see Set the stack size for one run under Optional tuning. |
| GPU-buffer MPI calls fail, or a GPU application reports an error in an MPI call. | Both | `cuda_copy` is missing from `UCX_TLS`. DGX Spark has no GPUDirect RDMA, so UCX stages GPU buffers through host memory. | Keep `cuda_copy` in `UCX_TLS`. If the application can stage buffers through the host itself, try that option. |
| The rank on node1 fails with `Text file busy`, or exits with status 213 and no output, after the program was built on node2, node3 or node4. | Both | A program built on an NFS client can fail to start on node1, which serves the shared folder, for a minute or more. The cause is not known yet. | Build on node1. |

#### Performance profiling and system health

| Symptom | Applies to | Cause | Fix |
|---|---|---|---|
| Cabled neighbors reach only about 3.3 GB/s in MPI, while links report 200 Gb/s and nothing else looks wrong. A raw `ib_write_bw` on one NIC function reaches only about 1,600 MB/s. | Both | A QSFP cable was plugged in or moved while the Spark ran. The NIC came up again after boot, and such a NIC transmits at about one eighth speed. Receive is unaffected. | Restart the Spark with its cables attached. Restart again after any re-cabling. **Toolkit:** `./spark-hpc check` warns about this as `NIC hotplug`. |
| A job is fast when launched from node1 and slower from another node. | Both | Without the `seq` mapping policy, rank 0 goes to the launching node and the diagonal pairs end up exchanging halos. | **Toolkit:** run `./spark-hpc env verify`. **Reference:** check that `$OMPI/etc/prte-mca-params.conf` has `rmaps_default_mapping_policy = seq` and the ring hostfile. |
| Small collectives take hundreds of microseconds. An 8-byte `osu_allreduce` on four nodes should take about 5 us. | Both | The UCC radix settings are missing, sit below a section header in `ucc.conf`, or the launch order is not node1, node2, node4, node3. | **Toolkit:** run `./spark-hpc env verify` and look at "UCC ring settings", then `./spark-hpc env apply` if it fails. **Reference:** check `ucc_info -c \| grep KN_RADIX`. Six values must be 2. Restore the UCC block from Step 5 at the top of `$UCC/share/ucc.conf`. |
| The management port counters rise by gigabytes during an MPI run, or `UCX_PROTO_INFO=y` shows `enP7s7`. | Both | UCX or Open MPI is not limited to the QSFP interfaces, or a node name resolves to a management address. | Check `ucx_info -c \| grep NET_DEVICES` and `/etc/hosts` on every node. **Toolkit:** `./spark-hpc validate` checks this as "management port". |
| One Spark's links reach only about 15.6 GB/s in a bandwidth test, while the others reach about 23 GB/s. | Both | The PCIe Maximum Read Request size of that Spark's NIC is 256 bytes. | **Toolkit:** run `./spark-hpc tune maxreadreq check`, then `./spark-hpc tune maxreadreq apply`. **Reference:** follow Check the PCIe Maximum Read Request size under Optional tuning. |
| A program hangs at its first collective with `TL_UCP ERROR ... Message truncated` while it runs under Nsight Systems. | Both | MPI tracing was on for some ranks only. The MPI tracing part of Nsight Systems makes MPI calls of its own, which the other ranks do not take part in. | Trace MPI on every rank or on none. The toolkit's `nsys-rank` wrapper does this: one profiled rank traces CUDA only, and `-x NSYS_RANK=all` traces CUDA and MPI on every rank. See `docs/PROFILING.md` in the toolkit. |
| One Spark shows a load average in the thousands with no CPU use, and `ps` shows many `mstflint` processes in state `D`. | Both | Seen with `dgx-dashboard` 0.29.2. Its admin service queried the NIC firmware about once a minute, and each query hung. RDMA on that Spark still worked. | A restart clears the stuck processes. Report it through [DGX Spark support](https://www.nvidia.com/en-us/support/dgx-spark/). |
| A job is much slower than expected. | Toolkit | — | Run `./spark-hpc validate` and read every `WARN` line. Then run `./spark-hpc tune maxreadreq check`. |

### Known limitations

- **Diagonal pairs use TCP.** Traffic between node1 and node3, and between node2 and node4, is
  forwarded by a neighbor over TCP. It reaches 3.8 to 4.9 GB/s, with latency from 20 to 700 us that
  varies between runs. RDMA does not work through a forwarding node. Collectives and patterns that
  touch every pair, such as alltoall, are bound by these two paths. Programs that mostly talk to
  neighboring ranks run best.
- **HPC-X 2.50 uses `rc_verbs` on DGX OS 7.** It cannot load the `mlx5` transports and needs
  `UCX_FENCE_MODE=weak` for one-sided MPI, which the setup applies. A future HPC-X built for the
  DGX OS 7 `rdma-core` is expected to remove both limits.
- **UCC depends on the launch order.** The radix 2 settings keep UCC on cabled pairs only with the
  hostfile order node1, node2, node4, node3 and a power-of-two number of ranks. Alltoall crosses the
  diagonals with any setting. For LAMMPS, use one MPI rank per node.
- **No GPUDirect RDMA or GDRCopy on DGX Spark.** MPI with GPU buffers works through host staging.
  NCCL features that need GDRCopy are not available.
- **Four nodes.** A ring suits up to four nodes and codes that mostly talk to neighboring ranks. For
  more than four nodes, or for codes with heavy alltoall or arbitrary point-to-point traffic, use a
  200 GbE Ethernet switch with one QSFP cable from each node. A switch gives RDMA between every pair
  and needs no forwarding or routes.

### Get help

Toolkit logs are in `~/.spark-hpc/logs/` on node1.

With the toolkit, `./spark-hpc validate` runs the full set of tests and saves a report in
`/srv/hpc-shared/ring/reports/`, and `./spark-hpc report` records the versions and the ring state.
Step 10 in the manual configuration reference example records the same information. Include it, and the command that
failed, when you ask for help in the
[DGX Spark Forum](https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10).

#### Resources

- [NVIDIA HPC SDK documentation](https://docs.nvidia.com/hpc-sdk/)
- [NVIDIA HPC-X](https://developer.nvidia.com/networking/hpc-x)
- [DGX Spark Documentation](https://docs.nvidia.com/dgx/dgx-spark)
- [DGX Spark support](https://www.nvidia.com/en-us/support/dgx-spark/)
