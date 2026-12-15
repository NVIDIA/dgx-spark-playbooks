# spark-hpc: HPC SDK on a four-node DGX Spark ring

`spark-hpc` sets up, validates and removes the NVIDIA HPC SDK and its MPI on four DGX Sparks that are
cabled as a ring without a switch. It runs on node1 and configures all four nodes over SSH. After
setup, a plain `mpirun -np 4 ./app` works from any node with no extra options.

Status: draft 0.7.0. On a four-node testbed on November 13, 2026, `rollback` took the
cluster back to its original state, and a one-step `setup` rebuilt it in 6 minutes with the HPC SDK
already installed. After a restart every verify command and `validate` passed. Not yet run on
hardware: a real SDK download, the refusal of a mixed Netplan file, `setup` with a sudo password
prompt, and `env apply --system`. The offline tests pass.

## What it does

| Command | What it changes | Root |
|---|---|---|
| `spark-hpc check` | Nothing. Checks SSH, OS and driver versions, user IDs, QSFP links, the cabling, disk space and the download. | No |
| `spark-hpc status` | Nothing. Shows which setup steps have been applied on which node, the last `validate` verdict and the next command to run. | No |
| `spark-hpc plan [--out DIR]` | Nothing on the nodes. Prints the ring addresses. With `--out`, writes every persistent file for each node and the shared directory, laid out by target path, with install notes. | No |
| `spark-hpc network apply` | Ring addresses, MTU 9000 and diagonal routes in Netplan, IP forwarding, a firewall rule service and `/etc/hosts` names. | Yes |
| `spark-hpc limits apply` | A limits file that sets an unlimited stack and unlimited locked memory for every login, including the SSH sessions that start MPI ranks. | Yes |
| `spark-hpc ssh apply` | SSH keys and known hosts so that every node reaches every other node over the ring. | No |
| `spark-hpc storage apply` | NFS export of the shared directory from node1 and mounts on the other nodes. | Yes |
| `spark-hpc sdk install` | Downloads and installs the HPC SDK into the shared directory. | No |
| `spark-hpc env apply` | Writes the ring MPI settings into the shared HPC-X configuration files, writes `ring-env.sh`, the ring hostfile and the `unlim` and `nsys-rank` helpers, and loads `ring-env.sh` from `~/.bashrc`, or with `--system` from `/etc/bash.bashrc` for every user. | Only with `--system` |
| `spark-hpc validate` | Builds and runs GPU, launch, rank-order, point-to-point, collective, path and one-sided tests. Saves a report. | No |
| `spark-hpc report` | Saves versions and the ring state to the shared directory. | No |
| `spark-hpc tune maxreadreq check\|apply\|remove` | Optional. Sets the NIC PCIe Maximum Read Request size to 512 bytes at every boot. | Yes |
| `spark-hpc setup` | Runs check, network, limits, ssh, storage, sdk, env and validate in order. | Yes |
| `spark-hpc rollback` | Removes everything above except the installed software, the SSH keys and the backups. Stops before changing anything if a node is unreachable. | Yes |

Most commands also take `verify`, and `network`, `limits`, `storage`, `env` and `tune maxreadreq` take
`remove`.

Everything `spark-hpc` sets is written to a file once and survives a reboot: the network and firewall
rule, the limits, the NFS mount, the MPI defaults and the launch order. Nothing needs to be rerun before
a job. `spark-hpc plan --out DIR` writes the same files for anyone who prefers to install them another
way. Run
`spark-hpc COMMAND --help` for details.

`apps/lammps/` builds, runs and benchmarks LAMMPS on the finished cluster.
[RUNNING-AN-APPLICATION.md](docs/RUNNING-AN-APPLICATION.md) walks through it step by step, and
[GETTING-STARTED.md](docs/GETTING-STARTED.md) covers your own codes.

## Requirements

- Four DGX Sparks with DGX OS 7, cabled as a ring: each node's QSFP port 0 to the next node's port 1.
  Connect the cables before the nodes start, or restart them after cabling. A NIC that comes up when a
  cable is plugged into a running Spark transmits at about one eighth of its normal rate until the
  next restart. `spark-hpc check` warns when the NIC appeared late, and `spark-hpc validate` fails
  neighbor pairs below 15 GB/s.
- The management port of every node on a management network, reachable from node1.
- The same user name, user ID and group ID on all four nodes, with the right to use `sudo`. The same
  sudo password on all four nodes, or passwordless sudo.
- Passwordless SSH from node1 to the four management addresses, node1 included.
- At least 70 GB free on node1 during SDK installation (a conservative preflight requirement),
  and internet access from node1. The default single-CUDA download is approximately 6.9 GB.
- Python 3, which DGX OS includes. No other packages.

## Quick start

On node1, first download and checksum-verify the toolkit using Step 2 of the HPC Devkit playbook's
Instructions tab. After extracting it into `~/spark-hpc`:

```bash
cd ~/spark-hpc
cp cluster.conf.example cluster.conf
nano cluster.conf                      # set the four management addresses in ring order
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
for h in $(sed -n 's/^mgmt *= *//p' cluster.conf | tr ',' ' '); do ssh-copy-id "$h"; done
./spark-hpc check
tmux new -s setup
./spark-hpc setup
```

`setup` asks once for the sudo password and asks for confirmation before each step. When it
finishes, open a new shell on any node and run:

```bash
cd /srv/hpc-shared/examples
mpirun -np 4 ./mpi_hello
```

## How the MPI settings are applied

The ring needs a few UCX and Open MPI settings that a default `mpirun` does not have. Without them, a
four-rank job hangs or aborts with `UD endpoint ... unhandled timeout error` on a diagonal pair.
`spark-hpc env apply` writes them into the configuration files of the shared HPC-X installation, so
they apply to every user and every node:

| File | Settings |
|---|---|
| `<hpcx>/ompi/etc/openmpi-mca-params.conf` | `pml = ucx`, `coll = ^hcoll`, UCC on at priority 100, five tuned collective settings for anything UCC does not take |
| `<hpcx>/ompi/etc/prte-mca-params.conf` | `prte_default_hostfile` pointing at the ring hostfile, `rmaps_default_mapping_policy = seq` |
| `<hpcx>/ucx/etc/ucx/ucx.conf` and `<hpcx>/ucx/mt/etc/ucx/ucx.conf` | `UCX_TLS`, `UCX_IB_ROCE_LOCAL_SUBNET`, `UCX_NET_DEVICES`, `UCX_FENCE_MODE`, `UCX_MEM_BISTRO_GRACE_DURATION=5ms` |
| `<hpcx>/ucc/share/ucc.conf` | Radix 2 for the six knomial radix settings and `UCC_TL_UCP_TUNE`, at the top of the file. HPC-X's own UCC layer list `basic,hier` stays |

Four details found on the testbed:

- Open MPI in HPC-X loads the multithreaded UCX from `<hpcx>/ucx/mt/lib`, which reads its own
  `ucx.conf`. Both files get the settings.
- `ucx.conf` ships with CPU-specific sections. Lines after a `[section]` header apply only to matching
  CPUs, so the ring settings go at the top of the file.
- With the default mapping policy, `mpirun` places the first rank on the node it runs on. Launched
  from node2, that put both diagonal pairs on the halo faces of a 2 x 2 grid and cut LAMMPS throughput
  by a third. The `seq` policy follows the hostfile from any node. The hostfile repeats the order
  node1, node2, node4, node3 twenty times, so up to 80 ranks are placed round-robin.
- UCC with its default radix of 4 sends to all three other nodes in one step, diagonals included, and
  small collectives were 50 to 160 times slower than tuned Open MPI on average. Radix 2 pairs cabled neighbors
  in the launch order. With it, an 8-byte allreduce took 5.3 us against 9.5 us without UCC.

Each block sits between `# >>> spark-hpc >>>` and `# <<< spark-hpc <<<` markers, and the original
files are kept with the suffix `.before-spark-hpc`. `ucx_info -c` and `ucc_info -c` show the UCX and UCC values in effect.

## Output

Each command prints a grid with one row per check and one column per node, then every warning and
failure with a suggested fix, then a one-line verdict:

```text
network verify
  Check           node1  node2  node3  node4
  9000-byte ping  PASS   PASS   PASS   PASS
  diagonal route  PASS   PASS   FAIL   PASS
  MTU             PASS   PASS   PASS   PASS

  FAIL  diagonal route
        node3  no route, expected via 10.20.2.12 dev enp1s0f1np1
        Fix: Run 'spark-hpc network apply'. A route dropped by a neighbor restart returns with its link.

  1 of 12 checks failed
```

- Results colored green, yellow and red on a terminal. Color is off when the output goes to a file or
  a pipe, or when `NO_COLOR` is set.
- `setup` prints a header for each step and how long it took. Long steps print short progress lines.
- `--verbose` adds informational details such as versions, and the output of each remote script.
- `--json` writes each result set as one JSON object per line on standard output, with all other
  messages on standard error. Use it to script the checks or feed a dashboard.
- Exit status: 0 when every check passes, 1 when a check fails, 2 for a command line error, and 3
  when a person has to act before `spark-hpc` can continue. Status 3 covers cabling, a restart, the
  user account, SSH or sudo access, disk space, internet access, and a question that needs an
  answer. Those problems are marked `(needs a person)` in the output and `"person": true` in JSON.
- `--non-interactive`, or `SPARK_HPC_NONINTERACTIVE=1`, never prompts. A command that would ask a
  question stops with status 3 unless `--yes` is given, and so does a root step when sudo needs a
  password. Use it from scripts and agents.
- `--dry-run` result sets carry `"dry_run": true` and no results, because nothing ran.

## Safety

- Every command that changes a node prints what it will do and asks first. `--yes` skips the
  questions.
- `--dry-run` prints the exact script each node would run, without running anything.
- The sudo password is read once with no echo and passed to `sudo -S` on standard input. It is never
  written to disk, logged, or put on a command line. With passwordless sudo on all four nodes there is
  no prompt. Without a terminal, or with `--non-interactive`, `spark-hpc` does not prompt and stops
  with status 3 instead.
- `network apply` never disables a Netplan file that also configures another interface, such as the
  management port. It stops and asks for the file to be split. It also stops at the first node that
  fails, or that cannot be reached after the change.
- Root steps run from scripts sent over SSH, never from the shared directory. With NFS root squashing,
  root on a client node cannot read the share.
- Files that `spark-hpc` replaces are backed up under `/var/backups/spark-hpc/` on each node.
  Netplan files it disables are renamed with the suffix `.spark-hpc-disabled` and restored by
  `network remove`.
- Every remote script and its output are logged under `~/.spark-hpc/logs/` on node1.
- It never installs DOCA-OFED, MLNX_OFED or a different `rdma-core`, which DGX OS 7 does not support.

## Configuration

`cluster.conf` uses INI syntax. Only `mgmt` is required.

| Key | Default | Meaning |
|---|---|---|
| `mgmt` | none | Management addresses of node1 to node4 in ring order |
| `names` | `node1, node2, node3, node4` | Ring names written to `/etc/hosts` |
| `user` | current user | Login user on all four nodes |
| `ring_prefix` | `10.20` | First two octets of the private /16 for the ring |
| `shared` | `/srv/hpc-shared` | Shared directory for the SDK, environment and examples |
| `storage` | `nfs` | `nfs` to export from node1, `existing` to use a directory that is already shared |
| `mgmt_if` | `enP7s7` | Management port, used to check that MPI stays off it |
| `ssh_key` | `~/.ssh/id_ed25519` | Key used between the nodes |
| `[sdk] version`, `hpcx` | `26.9`, `2.50` | HPC SDK release and its bundled HPC-X |
| `[sdk] cuda` | `13.3` | CUDA version in the single-CUDA installer; 26.9 packages CUDA 13.3. Match this to the SDK release when overriding versions. |
| `[sdk] url` | NVIDIA single-CUDA package URL | Optional explicit download URL; takes precedence over the generated URL. |
| `[validate] osu_version` | `7.5` | OSU Micro-Benchmarks release used by `validate` |

## Ring layout

Cable k joins node k port 0 to node k+1 port 1. It carries two /24 subnets, one per PCIe function of
the port, so a ring uses eight subnets. Node n has host address 10 + n on every subnet it touches.
Each node routes the two subnets it is not attached to through a neighbor, which reaches the
diagonal node. `spark-hpc plan` prints the full table. The testbed used the same plan, and its
diagonal traffic took two hops through a neighbor with a path MTU of 9000.

## Files

```text
spark-hpc                 the tool
cluster.conf.example      configuration template
templates/                files installed on the nodes, with @NAME@ placeholders
examples/                 saxpy.c, mpi_hello.c, heat2d.c and a Makefile, used by validate
apps/lammps/              build.sh, run.sh, bench.sh and in.tersoff for LAMMPS with KOKKOS on the GB10
docs/GETTING-STARTED.md   building and running codes on the finished cluster
docs/PROFILING.md         profiling MPI programs on the ring with Nsight Systems
docs/RUNNING-AN-APPLICATION.md   step-by-step LAMMPS walkthrough: build, run, read and compare results
tests/                    offline tests: python3 -m unittest discover -s tests -v
```

## Validated on the testbed

On four Sparks with DGX OS 7.2.3 and 7.5.0, HPC SDK 26.9 and HPC-X 2.50, first by hand and then with
`spark-hpc`:

- `spark-hpc network apply`, `limits apply`, `storage apply`, `ssh apply` and `env apply`, then every
  verify command and `validate`: all checks pass. After a restart of all four nodes, the routes, the
  NFS mount over the ring, the limits and the MPI settings came back with no manual step and every
  check passed again. After a restart of node2 alone, node1 and node3 got their routes back and the
  neighbor pairs stayed at 24.5 GB/s.
- `validate` after the restarts: neighbors 2.1 to 3.2 us and 24.5 GB/s, diagonals 267 to 510 us and
  4.5 to 4.7 GB/s, 8-byte allreduce 5.4 to 5.5 us, UCC selected as `CL_HIER {TL_UCP}` with all six radix
  values at 2, and no MPI traffic on the management port.
- On November 13, `sdk verify`, `report`, `tune maxreadreq check`, and `sdk install` on the installed
  SDK also passed. Every command in `GETTING-STARTED.md` and `RUNNING-AN-APPLICATION.md` was run as
  written, except the weak-scaling runs, and the fixes from that run are in
  this version.
- Fresh run with 0.7.0 on November 13: `tune maxreadreq apply`, then `rollback` in 29 s, which left
  the original Netplan file, no ring routes or names, no shared mount on node2 to node4 and the
  default stack limit. Then a one-step `setup` with passwordless sudo and `--yes --non-interactive`
  in 5 min 53 s, all eight steps passing. After a restart: `status` all done, `network verify` 20 of
  20, `storage verify` 7 of 7, `limits verify` 8 of 8, `env verify` 28 of 28, `validate` 26 of 26.
  Neighbors 2.1 to 2.8 us and 24.5 GB/s, diagonals 396 and 530 us and 4.5 and 4.9 GB/s, 8-byte
  allreduce 5.2 us. `bench.sh`: Lennard-Jones 624.3 and Tersoff 594.2 Matom-step/s on four nodes.
- The original multi-CUDA HPC SDK installed as a user into a shared directory in about 4 minutes and took 32 GB. These historical measurements are not single-CUDA package measurements. `nvc++`
  detects the GB10. HPC-X is at `comm_libs/13.3/hpcx/hpcx-2.50` and has no OSU binaries.
- The configuration-file approach above: a plain `mpirun` from a fresh login on node2 gave the
  intended rank order and full LAMMPS performance.
- The UCC and start-up settings: 8-byte allreduce 5.3 us, 1 MB reduce 113 us, LAMMPS level with the
  runs without UCC, `MPI_Init` 0.3 to 0.7 s shorter with the 5 ms setting. With HPC-X's `basic,hier` layer
  list, UCC used shared memory within a node at 64 ranks, and LAMMPS was level with `basic`.
- OSU by hand after every node was restarted with its cables attached, and on November 13: neighbors
  2.1 to 3.2 us and 24.5 GB/s, diagonals 240 to 690 us and 3.8 to 4.9 GB/s over two days.
- LAMMPS with KOKKOS, mixed precision, one GPU rank per node, mean of five runs: 624 Matom-step/s for
  Lennard-Jones and 591 for Tersoff on four nodes, 3.55 and 3.58 times one node. GPU-aware MPI was
  the fastest option. A synchronous timing breakdown put communication at 13 and 9 percent of each
  step on four nodes.

## Open items before the first release

- Run a real SDK download on hardware. The testbed already had the HPC SDK installed.
- Run the refusal of a mixed Netplan file, `setup` with a sudo password prompt and
  `env apply --system` on hardware.
- After `rollback` on the testbed, IP forwarding stayed on and locked memory stayed unlimited.
  Neither comes from `spark-hpc`. DGX OS ships its own limits file, `99-nv-spark-limits.conf`, and
  what turns on forwarding has not been looked up.
- Run a setup driven by a coding agent from start to finish.
- Run the whole setup on a second cluster, from a fresh DGX OS install.
- Validate the limits file inside an MPI rank. `limits verify` passed in a new SSH login.
- Confirm that the late-NIC warning in `spark-hpc check` matches the hotplug cases. It uses the creation
  time of the first QSFP interface in sysfs.
- Diagonal latency was 240 to 690 us on the testbed over two days and 19 to 480 us on the first
  cluster. Not yet examined.
- Choose the public download location for this toolkit.
