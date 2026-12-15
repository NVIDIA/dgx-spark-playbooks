# Manual configuration reference example

This reference uses a fixed example IP-address plan. For setup on your cluster, use the toolkit
and your own `cluster.conf`; do not copy these addresses without checking for network conflicts.

To generate these files for **your own address plan**, edit `cluster.conf` in the toolkit folder
and run:

```bash
./spark-hpc plan --out ./cluster-plan
```

Here `./cluster-plan` is the output directory (`DIR` in `spark-hpc plan --out DIR`). The command
writes the same per-node configuration files using your selected ring prefix, node names, and
shared path. It generates files for inspection; it does not apply them to the cluster.

This path sets up the same cluster as the Instructions tab, one command at a time. Use it to learn
what each setting does, to adapt the setup to your site, or to install the files with your own
configuration management. Every file printed here is the same one the `spark-hpc` toolkit installs.

Every step says where to run each command. "On node1" means in a shell on node1. "On every node"
means once on each of the four nodes. Until Step 2 is complete, reach the other nodes from node1 with
`ssh -t <user>@<management address>`.

Every setting in this guide is written to a file once and survives a reboot: the network, the
firewall rule, the limits, the shared storage mount, the MPI defaults and the launch order. Nothing
needs to be rerun before each job. The `spark-hpc` toolkit installs the same files, and
`spark-hpc plan --out DIR` writes all of them for your four nodes into a folder, laid out by target
path, for anyone who prefers to install them by hand or with their own configuration management.

## Step 1. Cable the cluster and confirm the software baseline

### Cable the ring

Each QSFP port appears in Linux as two network interfaces and two RDMA devices, one for each PCIe path
to the NIC. The names are the same on every Spark.

| QSFP port | Network interfaces | RDMA devices |
|---|---|---|
| Port 0 | `enp1s0f0np0`, `enP2p1s0f0np0` | `rocep1s0f0`, `roceP2p1s0f0` |
| Port 1 | `enp1s0f1np1`, `enP2p1s0f1np1` | `rocep1s0f1`, `roceP2p1s0f1` |

Cable port 0 of each node to port 1 of the next node in the ring:

| Cable | From | To |
|---|---|---|
| 1 | node1 port 0 | node2 port 1 |
| 2 | node2 port 0 | node3 port 1 |
| 3 | node3 port 0 | node4 port 1 |
| 4 | node4 port 0 | node1 port 1 |

The addresses in Step 2 depend on this pattern. Label each Spark with its node number.

Connect the management port of every node to the management switch. Complete the first-boot setup on
any node that needs it.

### Restart with the cables attached

Connect all QSFP cables before the Sparks start, or restart every node after cabling. DGX Spark
removes and re-adds the ConnectX-7 when a QSFP cable is unplugged or plugged in while it runs. A NIC
that comes up this way transmits at about one eighth of its normal rate until the next restart. The
links still report 200 Gb/s and nothing else looks wrong. On the testbed this capped every node at
about 1.6 GB/s per NIC function, and MPI between neighbors at 3.3 GB/s instead of 24.5 GB/s.

Restart a node again whenever one of its cables has been moved. Step 9 includes a bandwidth test that
detects this state.

### Create the user account

Use the same user name, numeric user ID and numeric group ID on all four nodes. NFS in Step 3 relies on
matching IDs. On every node:

```bash
id
```

**Success:** the `uid=` and `gid=` values are identical on all four nodes. If they differ, align them
before you continue. Do not work around a mismatch with world-writable permissions.

### Record the management addresses

On every node:

```bash
hostname
ip -br -4 addr show enP7s7
```

Record each node's management address. This guide uses them only until the ring is configured.

### Set up SSH from node1

On node1, create a key if you do not have one, and copy it to all four nodes over the management
network. Replace `MGMT1` to `MGMT4` with the management addresses.

```bash
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
for h in MGMT1 MGMT2 MGMT3 MGMT4; do ssh-copy-id -i ~/.ssh/id_ed25519.pub "$h"; done
```

**Success:** `ssh MGMT2 hostname` prints node2's host name without asking for a password.

### Check the software baseline

On node1, collect the baseline from all four nodes:

```bash
for h in MGMT1 MGMT2 MGMT3 MGMT4; do
  ssh "$h" 'echo "== $(hostname)"
    grep -E "^DGX_SWBUILD_VERSION" /etc/dgx-release
    uname -r
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    dpkg-query -W -f "rdma-core \${Version}\n" rdma-core
    ip -br link | grep -E "^en(p1s0f|P2p1s0f)"'
done
```

Expected output on each node:

- A DGX OS 7 build, for example `DGX_SWBUILD_VERSION="7.2.3"`.
- GPU `NVIDIA GB10` with a 580-series driver.
- `rdma-core 50.0-2` or another 50.0 build.
- Four QSFP interfaces in state `UP`. An interface in state `DOWN` means its cable is missing or not
  seated.

Record the output. Step 10 asks for it again.

## Step 2. Configure the ring network

This step gives every QSFP interface a fixed address, sets MTU 9000, and adds routes so that each node
reaches its diagonal partner through a neighbor. Every setting is written to a file, so it survives a
reboot.

### Addressing plan

Each cable carries two /24 subnets, one per PCIe path. Cable k, counting from 0 for the cable that
leaves node1 port 0, uses `10.20.2k.0/24` and `10.20.2k+1.0/24`. Node n uses host address `10 + n` on
every subnet it touches.

| Node | Port 0 `enp1s0f0np0` | Port 0 `enP2p1s0f0np0` | Port 1 `enp1s0f1np1` | Port 1 `enP2p1s0f1np1` |
|---|---|---|---|---|
| node1 | 10.20.0.11/24 | 10.20.1.11/24 | 10.20.6.11/24 | 10.20.7.11/24 |
| node2 | 10.20.2.12/24 | 10.20.3.12/24 | 10.20.0.12/24 | 10.20.1.12/24 |
| node3 | 10.20.4.13/24 | 10.20.5.13/24 | 10.20.2.13/24 | 10.20.3.13/24 |
| node4 | 10.20.6.14/24 | 10.20.7.14/24 | 10.20.4.14/24 | 10.20.5.14/24 |

If `10.20.0.0/16` is already used on your site network, choose another private /16 and change the
first two numbers of every address, route and rule in this guide.

### Move aside existing configuration for the QSFP interfaces

Another playbook or tool may already configure these interfaces. On every node, list Netplan files
that mention them:

```bash
sudo grep -l -E 'enp1s0f|enP2p1s0f' /etc/netplan/*.yaml
```

Open each file it prints. If the file configures only QSFP interfaces, rename it so that Netplan
ignores it, for example:

```bash
sudo mv /etc/netplan/40-cx7.yaml /etc/netplan/40-cx7.yaml.disabled
```

Do not change the file that configures the management port. If one file configures both the
management port and QSFP interfaces, do not rename it. First back it up outside the `.yaml` files
read by Netplan. For example, run this backup step before editing `50-cloud-init.yaml`:

```bash
sudo bash -c '
set -e
source=/etc/netplan/50-cloud-init.yaml
backup=/etc/netplan/50-cloud-init.yaml.before-spark-hpc
if [ -e "$backup" ] || [ -L "$backup" ]; then
    echo "STOP: backup already exists: $backup. Reconcile it before continuing." >&2
    exit 1
fi
umask 077
(set -C; cat -- "$source" > "$backup")
cp --attributes-only --preserve=all -- "$source" "$backup"
cmp -- "$source" "$backup"
printf "Backup recorded: %s -> %s\n" "$source" "$backup"
'
```

If this step fails, stop: do not edit the original file. Do not overwrite an existing backup;
review and reconcile it first. Only after a fresh backup succeeds, record its printed path for
rollback, then delete only the QSFP interface entries from the original file and keep the rest.

### Write the Netplan file

On each node, create `/etc/netplan/60-spark-ring.yaml` with the content for that node. Use
`sudoedit /etc/netplan/60-spark-ring.yaml` and paste the block.

**node1**, `/etc/netplan/60-spark-ring.yaml`:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      mtu: 9000
      addresses: [10.20.0.11/24]
      routes:
        - to: 10.20.2.0/24
          via: 10.20.0.12
    enP2p1s0f0np0:
      mtu: 9000
      addresses: [10.20.1.11/24]
      routes:
        - to: 10.20.3.0/24
          via: 10.20.1.12
    enp1s0f1np1:
      mtu: 9000
      addresses: [10.20.6.11/24]
      routes:
        - to: 10.20.4.0/24
          via: 10.20.6.14
    enP2p1s0f1np1:
      mtu: 9000
      addresses: [10.20.7.11/24]
      routes:
        - to: 10.20.5.0/24
          via: 10.20.7.14
```

**node2**, `/etc/netplan/60-spark-ring.yaml`:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      mtu: 9000
      addresses: [10.20.2.12/24]
      routes:
        - to: 10.20.4.0/24
          via: 10.20.2.13
    enP2p1s0f0np0:
      mtu: 9000
      addresses: [10.20.3.12/24]
      routes:
        - to: 10.20.5.0/24
          via: 10.20.3.13
    enp1s0f1np1:
      mtu: 9000
      addresses: [10.20.0.12/24]
      routes:
        - to: 10.20.6.0/24
          via: 10.20.0.11
    enP2p1s0f1np1:
      mtu: 9000
      addresses: [10.20.1.12/24]
      routes:
        - to: 10.20.7.0/24
          via: 10.20.1.11
```

**node3**, `/etc/netplan/60-spark-ring.yaml`:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      mtu: 9000
      addresses: [10.20.4.13/24]
      routes:
        - to: 10.20.6.0/24
          via: 10.20.4.14
    enP2p1s0f0np0:
      mtu: 9000
      addresses: [10.20.5.13/24]
      routes:
        - to: 10.20.7.0/24
          via: 10.20.5.14
    enp1s0f1np1:
      mtu: 9000
      addresses: [10.20.2.13/24]
      routes:
        - to: 10.20.0.0/24
          via: 10.20.2.12
    enP2p1s0f1np1:
      mtu: 9000
      addresses: [10.20.3.13/24]
      routes:
        - to: 10.20.1.0/24
          via: 10.20.3.12
```

**node4**, `/etc/netplan/60-spark-ring.yaml`:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      mtu: 9000
      addresses: [10.20.6.14/24]
      routes:
        - to: 10.20.0.0/24
          via: 10.20.6.11
    enP2p1s0f0np0:
      mtu: 9000
      addresses: [10.20.7.14/24]
      routes:
        - to: 10.20.1.0/24
          via: 10.20.7.11
    enp1s0f1np1:
      mtu: 9000
      addresses: [10.20.4.14/24]
      routes:
        - to: 10.20.2.0/24
          via: 10.20.4.13
    enP2p1s0f1np1:
      mtu: 9000
      addresses: [10.20.5.14/24]
      routes:
        - to: 10.20.3.0/24
          via: 10.20.5.13
```

On every node, protect the file and apply it:

```bash
sudo chmod 600 /etc/netplan/60-spark-ring.yaml
sudo netplan generate
sudo netplan apply
```

Netplan changes only the four QSFP interfaces. The management connection stays up.

### Enable forwarding

On every node, create `/etc/sysctl.d/90-spark-ring.conf`:

```ini
net.ipv4.ip_forward = 1
net.ipv4.conf.all.rp_filter = 2
net.ipv4.conf.default.rp_filter = 2
```

Apply it:

```bash
sudo sysctl --system
```

`ip_forward` lets each node pass diagonal traffic between its two ports. Loose reverse-path filtering,
value 2, keeps the kernel from dropping that forwarded traffic.

### Allow forwarded ring traffic through the firewall

Docker on DGX OS sets the firewall's FORWARD policy to DROP, so routes alone are not enough. On every
node, create `/etc/systemd/system/spark-ring-forward.service`:

```ini
[Unit]
Description=Accept forwarded traffic between DGX Spark ring subnets
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'iptables -C FORWARD -s 10.20.0.0/16 -d 10.20.0.0/16 -j ACCEPT 2>/dev/null || iptables -I FORWARD 1 -s 10.20.0.0/16 -d 10.20.0.0/16 -j ACCEPT'
ExecStop=/bin/sh -c 'iptables -D FORWARD -s 10.20.0.0/16 -d 10.20.0.0/16 -j ACCEPT 2>/dev/null || true'

[Install]
WantedBy=multi-user.target
```

Enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now spark-ring-forward.service
sudo iptables -S FORWARD | head -3
```

**Success:** the output includes `-A FORWARD -s 10.20.0.0/16 -d 10.20.0.0/16 -j ACCEPT`.

The service starts after Docker so that Docker's own rules do not end up ahead of it. If Docker is
restarted later, run `sudo systemctl restart spark-ring-forward.service`.

### Name the nodes on the ring

On every node, add the ring names to `/etc/hosts`. Each name points at the node's first port 0
address.

```bash
sudo tee -a /etc/hosts >/dev/null <<'EOF'
# DGX Spark ring
10.20.0.11 node1
10.20.2.12 node2
10.20.4.13 node3
10.20.6.14 node4
EOF
```

If `node1` to `node4` already mean something on your network, choose other names and use them
throughout this guide.

### Verify the ring

On every node, ping every other node with a full 9000-byte frame:

```bash
for n in node1 node2 node3 node4; do
  printf '%s: ' "$n"
  ping -c 2 -W 2 -M do -s 8972 "$n" >/dev/null && echo ok || echo FAIL
done
```

**Success:** `ok` for all four names on all four nodes. The two diagonal names travel through a neighbor.

Check that diagonal traffic uses the ring and not the management port. On node1:

```bash
ip route get 10.20.4.13
```

**Success:** the route goes `via 10.20.6.14 dev enp1s0f1np1`. A route through `enP7s7` or the default
gateway means the routes are missing.

Check the RDMA devices on every node:

```bash
for d in rocep1s0f0 rocep1s0f1 roceP2p1s0f0 roceP2p1s0f1; do
  ibv_devinfo -d "$d" | grep -E 'state:|active_mtu:' | tr -s ' ' | paste -sd ' ' | sed "s/^/$d: /"
done
```

**Success:** each device reports `PORT_ACTIVE` and `active_mtu: 4096`.

If a neighbor ping fails while the link is `UP`, the cable probably goes to the wrong port. Compare the
cabling with the table in Step 1.

### Reboot test

Reboot all four nodes, wait for them to return, and repeat the ping and route checks. Every check must
pass without rerunning any command from this step.

Then restart only node2 and repeat the route check on node1 and node3 once node2 is back. The kernel
removes a static route when the link it uses goes down. With routes added at runtime, node1 and node3
each lost two of their four routes when node2 restarted. With the Netplan routes from this step, they
came back by themselves when node2 returned.

### Set up SSH over the ring

MPI starts processes over SSH, and Open MPI can start them from any node, so every node must reach
every other node by its ring name without a password. First record the ED25519 host-key fingerprint
of each node through its already verified management connection:

```bash
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

On each node, scan each ring name separately and compare the scanned key's fingerprint with the
fingerprint recorded for that node. For example, for node1:

```bash
ssh-keyscan -T 5 -t ed25519 node1 > ~/.ssh/spark-hpc-node1.pub
ssh-keygen -lf ~/.ssh/spark-hpc-node1.pub
```

Only after the fingerprints match, add the scanned key to that node's `~/.ssh/known_hosts`.
Repeat for all four ring names on all four nodes. Investigate any mismatch before changing existing
trusted keys. Then use `ssh-copy-id` from each node to authorize its **public** key on every node.
Do not copy private keys between nodes. Verify each node can authenticate to all four ring names
without a password before starting MPI.

Test every pair from node1:

```bash
for a in node1 node2 node3 node4; do
  for b in node1 node2 node3 node4; do
    printf '%s -> %s: ' "$a" "$b"
    ssh -o BatchMode=yes "$a" ssh -o BatchMode=yes "$b" hostname
  done
done
```

**Success:** sixteen lines, each ending in the correct host name, with no password prompt.

## Step 3. Configure shared storage

node1 exports `/srv/hpc-shared` over NFS, and node2 to node4 mount it at the same path. The HPC SDK,
the environment file and all examples live there, so every node sees the same files. The traffic uses
the ring because the clients mount `node1`, which resolves to a ring address.

Use this setup only on a trusted private cluster. NFS traffic is not encrypted, and node1 must stay up
for the other nodes to reach their software.

If shared storage already exists, for example a directory mounted at the same path on all four nodes,
you can keep it. Run the verification at the end of this step, and use its path wherever this guide
says `/srv/hpc-shared`. Storage mounted over the management network works, but loads more slowly.

### Configure the server on node1

```bash
sudo apt update && sudo apt install -y nfs-kernel-server
sudo install -d -m 0755 -o "$(id -u)" -g "$(id -g)" /srv/hpc-shared
sudo mkdir -p /etc/exports.d
echo '/srv/hpc-shared 10.20.0.0/16(rw,sync,no_subtree_check,root_squash)' | sudo tee /etc/exports.d/hpc-shared.exports
sudo systemctl enable --now nfs-kernel-server
sudo exportfs -rav
```

**Success:** `exportfs` prints `exporting 10.20.0.0/16:/srv/hpc-shared` and no errors.

The export allows only ring addresses, so nothing on the management network can mount it. If a host
firewall is active on node1, allow NFS from the ring with `sudo ufw allow from 10.20.0.0/16 to any port
nfs`. `sudo ufw status` shows whether it is active.

### Configure the clients on node2, node3 and node4

On each client:

```bash
sudo apt update && sudo apt install -y nfs-common
sudo mkdir -p /srv/hpc-shared
sudo cp -an /etc/fstab /etc/fstab.before-hpc-shared
echo 'node1:/srv/hpc-shared /srv/hpc-shared nfs4 vers=4.2,proto=tcp,hard,_netdev,nofail,x-systemd.automount,x-systemd.mount-timeout=30 0 0' | sudo tee -a /etc/fstab
sudo systemctl daemon-reload
sudo systemctl restart remote-fs.target
ls /srv/hpc-shared
findmnt -t nfs4 /srv/hpc-shared
```

Keep `/srv/hpc-shared` empty on the clients before mounting, because a mount hides whatever is below
it. The `x-systemd.automount` option mounts the share on first access, so a client boots normally
even when node1 is down.

**Success:** `findmnt` shows `node1:/srv/hpc-shared` with type `nfs4`. After a restart the path also has
an `autofs` entry underneath, which is why the command asks for the `nfs4` one.

Check that the mount uses the ring:

```bash
grep ' /srv/hpc-shared nfs' /proc/mounts
```

**Success:** the mount options include `addr=10.20.` followed by node1's ring address. An address on the
management network means `node1` resolved to the wrong address. Check `/etc/hosts`.

### Verify shared access

On node1:

```bash
for n in node1 node2 node3 node4; do ssh "$n" 'hostname > /srv/hpc-shared/.check-$(hostname)'; done
for n in node1 node2 node3 node4; do ssh "$n" 'echo "== $(hostname)"; cat /srv/hpc-shared/.check-*'; done
rm -f /srv/hpc-shared/.check-*
```

**Success:** every node prints the same four host names, and no command asks for `sudo`.

`root_squash` is intentional. Install software as the user who owns `/srv/hpc-shared`, not as root.
Do not use `no_root_squash`. Because of it, root on node2 to node4 cannot read files in the shared
directory if its permissions exclude other users, and a script stored there fails with
`Permission denied` under `sudo`. Keep the directory mode at 0755, and run every `sudo` command in
this guide by typing it or from a local copy.

After a reboot of all four nodes, run the same check again.

## Step 4. Install the HPC SDK

Run on node1 as the user who owns `/srv/hpc-shared`. Do not use `sudo`.

```bash
mkdir -p /srv/hpc-shared/downloads
cd /srv/hpc-shared/downloads
wget -c https://developer.download.nvidia.com/hpc-sdk/26.9/nvhpc_2026_269_Linux_aarch64_cuda_13.3.tar.gz
tar xpzf nvhpc_2026_269_Linux_aarch64_cuda_13.3.tar.gz
NVHPC_SILENT=true \
NVHPC_INSTALL_DIR=/srv/hpc-shared/nvidia/hpc_sdk \
NVHPC_INSTALL_TYPE=single \
  ./nvhpc_2026_269_Linux_aarch64_cuda_13.3/install
```

The single-CUDA package contains CUDA 13.3 and is approximately 6.9 GB. `wget -c` resumes an
interrupted download. Allow 70 GB of free space as a conservative installation budget. Historical
download/install timings in this reference used the larger multi-CUDA package, not this package.

The installer places everything under `/srv/hpc-shared/nvidia/hpc_sdk/Linux_aarch64/26.9`. The four
nodes run the same OS and compilers, so one installation serves all of them.

Check the installation:

```bash
ls /srv/hpc-shared/nvidia/hpc_sdk/Linux_aarch64/26.9/compilers/bin/nvc
ls -d /srv/hpc-shared/nvidia/hpc_sdk/Linux_aarch64/26.9/comm_libs/*/hpcx/hpcx-2.50
```

**Success:** both commands print a path. The second one ends in `comm_libs/13.3/hpcx/hpcx-2.50`. Then
remove the download and the unpacked installer to free the space:

```bash
rm -rf /srv/hpc-shared/downloads/nvhpc_2026_269_Linux_aarch64_cuda_13.3*
```

The HPC SDK 26.9 includes:

- Compilers: `nvc`, `nvc++`, `nvfortran` and `nvcc`.
- MPI: HPC-X 2.50, with Open MPI 5.0.10rc2, UCX 1.21.0 and UCC.
- Profilers: Nsight Systems and Nsight Compute.
- CUDA math and communication libraries.

This HPC-X does not include prebuilt OSU Micro-Benchmarks. Step 9 builds them.

The full list of components and versions is in the release notes:
<https://docs.nvidia.com/hpc-sdk/release-notes/index.html>. The installation guide is at
<https://docs.nvidia.com/hpc-sdk/installation-guide/index.html>.

Two known limits of HPC-X 2.50 on DGX OS 7:

- Its UCX was built against a newer `rdma-core` than DGX OS 7 provides, so UCX cannot load its `mlx5`
  transports and uses the generic `rc_verbs` transport instead. Measured neighbor bandwidth and latency
  are the same as with HPC-X 2.26, which has the same limit. No action is needed.
- An issue in this UCX version breaks MPI one-sided atomic operations such as `MPI_Accumulate`. The
  setting `UCX_FENCE_MODE=weak` in Step 5 works around it.

Do not install DOCA-OFED, MLNX_OFED or a newer `rdma-core` to fix either limit. The supported alternatives are under
Alternative MPI and UCX configurations, at the end of this tab.

## Step 5. Configure MPI for the ring and the environment on every node

The ring needs a few UCX and Open MPI settings that a default `mpirun` does not have. Without them, a
four-rank job hangs or aborts with `UD endpoint ... unhandled timeout error` when a diagonal pair
connects. This step writes the settings into the configuration files of the shared HPC-X
installation. Every user on every node then gets them with a plain `mpirun`, and no `-x` or `--mca`
options are needed.

This step also creates an environment file that puts the HPC SDK on the `PATH` in every shell, and a
hostfile that fixes the order in which ranks are placed.

### Create the environment file

On node1:

```bash
mkdir -p /srv/hpc-shared/ring/bin
```

Create `/srv/hpc-shared/ring/ring-env.sh`:

```bash
# ring-env.sh: HPC SDK compilers and HPC-X MPI for a four-node DGX Spark ring.
# Load it in every shell, local or remote: . /srv/hpc-shared/ring/ring-env.sh
# hpcx-init.sh fails under "set -u", so do not load this file from a script that uses it.

if [ -z "${RING_ENV_LOADED:-}" ]; then

export RING_SHARED=/srv/hpc-shared
export NVHPC_ROOT="${RING_SHARED}/nvidia/hpc_sdk/Linux_aarch64/26.9"

# HPC SDK compilers and tools: nvc, nvc++, nvfortran, nvcc
if [ -d "${NVHPC_ROOT}/compilers/bin" ]; then
    export PATH="${NVHPC_ROOT}/compilers/bin:${PATH}"
    export MANPATH="${NVHPC_ROOT}/compilers/man:${MANPATH:-}"
fi

# HPC-X 2.50 from the HPC SDK: Open MPI 5, UCX and UCC
HPCX_HOME=$(ls -d "${NVHPC_ROOT}"/comm_libs/*/hpcx/hpcx-2.50 2>/dev/null | sort -V | tail -n 1)
export HPCX_HOME
if [ -n "${HPCX_HOME}" ]; then
    . "${HPCX_HOME}/hpcx-init.sh"
    hpcx_load
fi

# The hostfile lists the nodes in the launch order node1, node2, node4, node3.
export RING_HOSTFILE="${RING_SHARED}/ring/hostfile"
export PATH="${RING_SHARED}/ring/bin:${PATH}"

export RING_ENV_LOADED=1
fi
```

### Create the hostfile

Create `/srv/hpc-shared/ring/hostfile` with the four nodes in the order node1, node2, node4, node3,
repeated twenty times:

```bash
for i in $(seq 20); do printf '%s\n' node1 node2 node4 node3; done > /srv/hpc-shared/ring/hostfile
```

The order is deliberate. Many collective algorithms exchange data between ranks 0 and 1, 2 and 3,
then 0 and 2, 1 and 3, and a 2 x 2 process grid exchanges halos between the same pairs. In this order
all four of those pairs are cabled neighbors. In plain ring order, two of them would be diagonal
pairs.

Open MPI will place ranks line by line from this file. The repetition lets `mpirun -np 8` or
`-np 16` place ranks round-robin across the nodes, up to 80 ranks.

### Write the MPI settings into HPC-X

Load the environment and find the Open MPI, UCX and UCC installation directories. On node1:

```bash
. /srv/hpc-shared/ring/ring-env.sh
OMPI=$(dirname "$(dirname "$(command -v mpirun)")")
UCX=$(dirname "$(dirname "$(command -v ucx_info)")")
UCC=$(dirname "$(dirname "$(command -v ucc_info)")")
echo "$OMPI" "$UCX" "$UCC"
```

Expected: three directories under `.../comm_libs/13.3/hpcx/hpcx-2.50/`, ending in `ompi5` or `ompi`,
`ucx` and `ucc`.

Keep copies of the original files:

```bash
for f in "$OMPI/etc/openmpi-mca-params.conf" "$OMPI/etc/prte-mca-params.conf" \
         "$UCX/etc/ucx/ucx.conf" "$UCX/mt/etc/ucx/ucx.conf" "$UCC/share/ucc.conf"; do
  [ -f "$f.before-ring" ] || { if [ -f "$f" ]; then cp -p "$f" "$f.before-ring"; else touch "$f.before-ring"; fi; }
done
```

The copies are made only once, so repeating this step keeps the original files. Run each `cat >>`
command below only once. To redo them, restore the `.before-ring` copies first.

Add the Open MPI settings at the end of `$OMPI/etc/openmpi-mca-params.conf`. Settings later in the
file win over the ones HPC-X ships.

```bash
cat >> "$OMPI/etc/openmpi-mca-params.conf" <<'EOF'
# DGX Spark ring: UCX for point-to-point, UCC for collectives, no HCOLL.
# The tuned algorithms serve any collective that UCC does not take.
pml = ucx
coll = ^hcoll
coll_ucc_enable = 1
coll_ucc_priority = 100
coll_tuned_use_dynamic_rules = 1
coll_tuned_barrier_algorithm = 3
coll_tuned_bcast_algorithm = 6
coll_tuned_reduce_algorithm = 5
coll_tuned_reduce_scatter_algorithm = 2
EOF
```

Add two settings to `$OMPI/etc/prte-mca-params.conf`, which may not exist yet, so that the process
launcher uses the ring hostfile and places ranks in its order:

```bash
cat >> "$OMPI/etc/prte-mca-params.conf" <<'EOF'
# DGX Spark ring: place ranks line by line from the ring hostfile, from any launching node.
prte_default_hostfile = /srv/hpc-shared/ring/hostfile
rmaps_default_mapping_policy = seq
EOF
```

With the default mapping policy, `mpirun` places rank 0 on the node it runs on. On the testbed,
launching from node2 gave the order node2, node1, node4, node3, which put both diagonal pairs on halo
faces and cut LAMMPS throughput from 554 to 382 million atom-steps per second, in runs taken before
the NIC restarts described in Step 1. The `seq` policy
follows the hostfile from any node.

Add the UCX settings at the top of both UCX configuration files. Open MPI in HPC-X loads the
multithreaded UCX from `$UCX/mt/lib`, which reads `$UCX/mt/etc/ucx/ucx.conf`, so both files need
them. The shipped files contain CPU-specific sections, and any line after a `[section]` header applies
only to matching CPUs, so the settings must come first.

```bash
cat > /tmp/ring-ucx.conf <<'EOF'
# DGX Spark ring: RDMA to the two cabled neighbors, TCP to the two diagonal nodes.
UCX_TLS=rc,tcp,self,sm,cuda_copy
UCX_IB_ROCE_LOCAL_SUBNET=y
UCX_NET_DEVICES=rocep1s0f0:1,rocep1s0f1:1,roceP2p1s0f0:1,roceP2p1s0f1:1,enp1s0f0np0,enp1s0f1np1,enP2p1s0f0np0,enP2p1s0f1np1
UCX_FENCE_MODE=weak
UCX_MEM_BISTRO_GRACE_DURATION=5ms
EOF
for f in "$UCX/etc/ucx/ucx.conf" "$UCX/mt/etc/ucx/ucx.conf"; do
  cat /tmp/ring-ucx.conf "$f.before-ring" > "$f"
done
rm /tmp/ring-ucx.conf
```

Add the UCC settings at the top of `$UCC/share/ucc.conf`. This file also has sections, so the same
rule applies:

```bash
cat > /tmp/ring-ucc.conf <<'EOF'
# DGX Spark ring: radix 2 keeps knomial partners on cabled pairs in the order node1, node2, node4, node3.
UCC_TL_UCP_KN_RADIX=2
UCC_TL_UCP_ALLREDUCE_KN_RADIX=2
UCC_TL_UCP_ALLREDUCE_SRA_KN_RADIX=2
UCC_TL_UCP_ALLGATHER_KN_RADIX=2
UCC_TL_UCP_BCAST_SAG_KN_RADIX=2
UCC_TL_UCP_REDUCE_SRG_KN_RADIX=2
UCC_TL_UCP_TUNE=allgather:@knomial#allgatherv:@knomial#reduce_scatter:@knomial
EOF
cat /tmp/ring-ucc.conf "$UCC/share/ucc.conf.before-ring" > "$UCC/share/ucc.conf"
rm /tmp/ring-ucc.conf
```

**Success:** `ucc_info -c | grep KN_RADIX` shows `2` for all six radix settings.

What the settings do:

- `UCX_TLS` lists the transports UCX may use. `rc` is RDMA to the neighbors. `tcp` carries the
  diagonal pairs and must stay in the list. `cuda_copy` lets MPI send GPU buffers.
- `UCX_IB_ROCE_LOCAL_SUBNET=y` limits RDMA to peers on a shared subnet, which are the cabled neighbors.
  Without it, UCX tries RDMA to the diagonal nodes once the routes from Step 2 exist, and connection
  setup fails.
- `UCX_NET_DEVICES` lists the four RDMA devices and the four QSFP interfaces. It keeps MPI off the
  management port.
- `UCX_FENCE_MODE=weak` works around the one-sided issue described in Step 4. It changes nothing for
  programs that do not use MPI one-sided communication.
- `UCX_MEM_BISTRO_GRACE_DURATION=5ms` shortens a wait that UCX adds for each memory hook at start-up.
  With the UCX 1.21.0 default of 50 ms, `MPI_Init` took 1.4 s for four ranks on four nodes. With 5 ms
  it took 0.7 s. Both figures are without UCC. Run speed is unchanged.
- HCOLL is off because it ignores the UCX device settings and tries paths that do not exist on the
  ring.
- UCC handles the collectives. Its default knomial radix of 4 makes every node talk to all three
  others in one step, diagonals included, and small barrier, broadcast and reduction calls were 50 to
  160 times slower than the tuned Open MPI collectives on average. Radix 2 matches the launch order, so each step
  pairs cabled neighbors. With these settings on the testbed, an 8-byte allreduce took 5.3 us against
  9.5 us, a 1 MB reduce took 113 us against 2600 us, barrier and small broadcast were level, and
  broadcast and reduce at 64 KB were slower, 28 us against 17 to 20 us. LAMMPS throughput was level.
  Setting only `UCC_TL_UCP_KN_RADIX` is not enough, because the five other radix settings have their
  own defaults.
- UCC adds about 1.3 s to `MPI_Init` at four ranks with the 5 ms setting, and 2.8 to 4.0 s at 64 to
  80 ranks.
- HPC-X's `ucc.conf` lists two UCC layers, `basic,hier`, and this playbook keeps that default. With
  several ranks per node the hierarchical layer combines them through shared memory before crossing
  the ring: at 64 ranks UCC selected `CL_HIER {TL_SHM, TL_UCP}`. At 4 and 64 ranks, small allreduce,
  barrier and 1 MB reduce times were level with `--mca coll_ucc_cls basic` or within a few
  microseconds of it, and LAMMPS throughput was level. To run without UCC, use `mpirun --mca coll ^hcoll,ucc`.

These files belong to the shared HPC SDK installation, so the settings apply to every user of it. A
user who needs different values can still override them with `-x` or `--mca` on the `mpirun` command
line, or in `~/.openmpi/mca-params.conf`.

### Load the environment in every shell

Remote shells started by SSH read `~/.bashrc` but stop at Ubuntu's interactive check near its top.
Put the line at the very top of the file. On node1:

```bash
for n in node1 node2 node3 node4; do
  ssh "$n" "sed -i '1i [ -f /srv/hpc-shared/ring/ring-env.sh ] && . /srv/hpc-shared/ring/ring-env.sh' ~/.bashrc"
done
```

To set this up for every user instead of one, add the same line at the top of `/etc/bash.bashrc` on
every node with `sudo`.

### Set the default limits

Many HPC codes, especially Fortran codes and codes with OpenMP, keep large arrays on the stack and
crash with the default 8 MB stack. RDMA also needs to lock the memory it registers. On every node,
create `/etc/security/limits.d/90-spark-hpc-limits.conf`:

```text
# Resource limits for MPI jobs on the DGX Spark ring.
*    soft    stack      unlimited
*    hard    stack      unlimited
*    soft    memlock    unlimited
*    hard    memlock    unlimited
```

The file applies to every login session, including the SSH sessions that start remote MPI ranks, so
no wrapper or `~/.bashrc` change is needed. It takes effect at the next login. Check it from node1:

```bash
for n in node1 node2 node3 node4; do ssh "$n" 'echo "$(hostname): stack $(ulimit -s), memlock $(ulimit -l)"'; done
```

**Success:** `stack unlimited, memlock unlimited` on every node.

### Verify the environment

On node1:

```bash
for n in node1 node2 node3 node4; do
  ssh "$n" 'echo "== $(hostname)"; command -v nvc mpirun
    mpirun --version | head -1; ucx_info -v | grep -m1 version
    ucx_info -d | grep -E "Transport: (rc_verbs|rc_mlx5|tcp|cuda_copy)" | sort -u
    ucx_info -c | grep -E "^UCX_(TLS|RC_VERBS_ROCE_LOCAL_SUBNET|FENCE_MODE|MEM_BISTRO_GRACE_DURATION)="
    ucc_info -c | grep -c -E "^UCC_TL_UCP_(|ALLREDUCE_|ALLREDUCE_SRA_|ALLGATHER_|BCAST_SAG_|REDUCE_SRG_)KN_RADIX=2$"'
done
```

Success on all four nodes:

- `nvc` and `mpirun` resolve to paths under `/srv/hpc-shared`.
- Open MPI `5.0.10rc2` and UCX `1.21.0`.
- Transports `rc_verbs`, `tcp` and `cuda_copy`. No `rc_mlx5` is expected with HPC-X 2.50 on
  DGX OS 7.
- `UCX_TLS=rc,tcp,self,sm,cuda_copy`, `UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y`, `UCX_FENCE_MODE=weak` and
  `UCX_MEM_BISTRO_GRACE_DURATION=5000.00us`, read from the configuration file. `ucx_info -c` prints the
  subnet setting once per transport, so it appears as `UCX_RC_VERBS_ROCE_LOCAL_SUBNET`, not under the
  `UCX_IB_` name used in `ucx.conf`.
- The UCC count is `6`, one for each radix setting.

`mpicc`, `mpicxx` and `mpifort` use the HPC SDK compilers `nvc`, `nvc++` and `nvfortran`. To build
with GCC instead, set `OMPI_CC=gcc` and `OMPI_CXX=g++`. DGX OS does not include `gfortran`.

## Step 6. Validate compilation and GPU execution

Build a small OpenACC program with the HPC SDK C compiler and run it on every node's GPU.

On node1, create `/srv/hpc-shared/examples/saxpy.c`:

```bash
mkdir -p /srv/hpc-shared/examples
cd /srv/hpc-shared/examples
```

```c
/* saxpy.c: y = 3x + y on the GPU with OpenACC, checked on the CPU. */
#include <math.h>
#include <openacc.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    const int n = 1 << 24;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

#pragma acc parallel loop copyin(x[0:n]) copy(y[0:n])
    for (int i = 0; i < n; i++)
        y[i] = 3.0f * x[i] + y[i];

    int errors = 0;
    for (int i = 0; i < n; i++)
        if (fabsf(y[i] - 5.0f) > 1e-6f)
            errors++;

    printf("GPUs visible: %d, errors: %d, %s\n",
           acc_get_num_devices(acc_device_nvidia), errors, errors ? "FAIL" : "PASS");
    free(x);
    free(y);
    return errors != 0;
}
```

Compile it:

```bash
nvc -acc -Minfo=accel -o saxpy saxpy.c
```

Expected: the compiler reports `Generating NVIDIA GPU code` for the loop.

Run it on every node, with kernel launch reporting turned on:

```bash
for n in node1 node2 node3 node4; do
  ssh "$n" 'echo "== $(hostname)"; cd /srv/hpc-shared/examples && NVCOMPILER_ACC_NOTIFY=1 ./saxpy'
done
```

**Success:** each node prints at least one `launch CUDA kernel` line, then `GPUs visible: 1, errors: 0, PASS`.

## Step 7. Review the MPI launch profile

Step 5 already holds every MPI setting. This step explains what a plain `mpirun` now does, for
readers who want to adapt the profile or use an MPI installation without those configuration files.

With the configuration files from Step 5, `mpirun -np 4 ./app` is equivalent to:

```bash
mpirun -np 4 --hostfile /srv/hpc-shared/ring/hostfile --map-by seq \
  --mca pml ucx \
  --mca coll ^hcoll \
  --mca coll_ucc_enable 1 --mca coll_ucc_priority 100 \
  --mca coll_tuned_use_dynamic_rules 1 \
  --mca coll_tuned_barrier_algorithm 3 \
  --mca coll_tuned_bcast_algorithm 6 \
  --mca coll_tuned_reduce_algorithm 5 \
  --mca coll_tuned_reduce_scatter_algorithm 2 \
  -x UCX_TLS=rc,tcp,self,sm,cuda_copy \
  -x UCX_IB_ROCE_LOCAL_SUBNET=y \
  -x UCX_NET_DEVICES=rocep1s0f0:1,rocep1s0f1:1,roceP2p1s0f0:1,roceP2p1s0f1:1,enp1s0f0np0,enp1s0f1np1,enP2p1s0f0np0,enP2p1s0f1np1 \
  -x UCX_FENCE_MODE=weak \
  -x UCX_MEM_BISTRO_GRACE_DURATION=5ms \
  -x UCC_TL_UCP_KN_RADIX=2 -x UCC_TL_UCP_ALLREDUCE_KN_RADIX=2 \
  -x UCC_TL_UCP_ALLREDUCE_SRA_KN_RADIX=2 -x UCC_TL_UCP_ALLGATHER_KN_RADIX=2 \
  -x UCC_TL_UCP_BCAST_SAG_KN_RADIX=2 -x UCC_TL_UCP_REDUCE_SRG_KN_RADIX=2 \
  -x "UCC_TL_UCP_TUNE=allgather:@knomial#allgatherv:@knomial#reduce_scatter:@knomial" \
  ./app
```

Required and optional settings:

| Setting | Category | Effect if removed |
|---|---|---|
| `UCX_IB_ROCE_LOCAL_SUBNET=y` and `UCX_NET_DEVICES` | Required | A four-rank job hangs, or aborts with `UD endpoint ... unhandled timeout error` or `Endpoint timeout`, when a diagonal pair connects. |
| `tcp` in `UCX_TLS` | Required | Diagonal pairs have no transport and MPI aborts with "Destination is unreachable". |
| `coll ^hcoll` | Required | HCOLL ignores the device list and can hang on the ring. |
| `UCX_FENCE_MODE=weak` | Required for one-sided MPI | `MPI_Accumulate` and similar calls abort. Other programs are unaffected. |
| Hostfile order node1, node2, node4, node3 with `--map-by seq` | Performance | Small collectives can be 20 times slower. Launched from a node other than node1 without `seq`, LAMMPS lost about a third of its throughput. |
| The six `UCC_TL_UCP_*KN_RADIX=2` settings and `UCC_TL_UCP_TUNE` | Performance | With the UCC defaults, small barrier, broadcast and reduction calls are 50 to 160 times slower on average. |
| `coll_tuned` settings | Performance | Collectives that UCC does not take fall back to untuned algorithms that cross the diagonals. |
| `UCX_MEM_BISTRO_GRACE_DURATION=5ms` | Start-up time | `MPI_Init` takes 0.3 to 0.7 s longer. Run speed is unaffected. |
| `--mca btl_tcp_if_include` and `--prtemca prte_if_include` with the QSFP interface names | Optional, untested | Keep Open MPI's own TCP traffic and process launch on the ring. Not needed for the runs above, because the hostfile names resolve to ring addresses. |

Common variations:

- More ranks per node: `mpirun -np 16 ./app` places four ranks on each node round-robin, following
  the hostfile. For consecutive ranks on the same node, write a hostfile with each node repeated and
  pass it with `--hostfile`.
- Specific nodes: `mpirun -np 2 --host node1,node3 ./app`. With the `seq` policy, list one host entry
  per rank.
- Plain ring order for codes that only talk to ring neighbors in a 1D chain: write a hostfile in the
  order node1, node2, node3, node4 and pass it with `--hostfile`.
- Programs that need a large stack: see Optional tuning, at the end of this tab.

**Success:** You know which settings are required on the ring, and `mpirun -np 4 ./app` needs no
extra options.

## Step 8. Validate four-node MPI launch

First, launch a non-MPI command on all four nodes. On node1:

```bash
mpirun -np 4 hostname
```

**Success:** four different host names. The lines can arrive in any order.

Then build and run a small MPI program. It checks process placement, the node-local communicator that
first failed on this ring, and one collective. Create `/srv/hpc-shared/examples/mpi_hello.c`:

```c
/* mpi_hello.c: rank placement, node-local communicator and one allreduce. */
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    int rank, size, local_rank, local_size, sum = 0;
    char host[256];
    MPI_Comm local;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    gethostname(host, sizeof host);

    printf("rank %d of %d on %s, local rank %d of %d, allreduce %s\n", rank, size, host,
           local_rank, local_size, sum == size * (size - 1) / 2 ? "PASS" : "FAIL");

    MPI_Comm_free(&local);
    MPI_Finalize();
    return 0;
}
```

Build and run it with one and with two ranks per node:

```bash
cd /srv/hpc-shared/examples
mpicc -o mpi_hello mpi_hello.c
mpirun -np 4 ./mpi_hello | sort -n -k2
mpirun -np 8 ./mpi_hello | sort -n -k2
ssh node2 'cd /srv/hpc-shared/examples && mpirun -np 4 ./mpi_hello' | sort -n -k2
```

**Success:**

- With `-np 4`: four lines on four different hosts, each `local rank 0 of 1`, each `PASS`.
- With `-np 8`: eight lines, two per host, local ranks 0 and 1 `of 2`, each `PASS`.
- Launched from node2: the same rank-to-host mapping as from node1, with rank 0 on node1.
- Both runs finish within a few seconds. A hang of 30 seconds or more points to a diagonal problem.
  See the Troubleshooting tab.

## Step 9. Validate MPI communication and network paths

### Build the OSU Micro-Benchmarks

On node1:

```bash
cd /srv/hpc-shared/downloads
OSU_VERSION=7.5
wget https://mvapich.cse.ohio-state.edu/download/mvapich/osu-micro-benchmarks-${OSU_VERSION}.tar.gz
tar xzf osu-micro-benchmarks-${OSU_VERSION}.tar.gz
cd osu-micro-benchmarks-${OSU_VERSION}
./configure CC=mpicc CXX=mpicxx --prefix=/srv/hpc-shared/osu
make -j 16 && make install
osu() { find /srv/hpc-shared/osu/libexec -name "$1" -type f | head -1; }
osu osu_latency
```

The last command prints the path of `osu_latency`. The `osu` function finds a benchmark by name.
Remote ranks do not share your shell's `PATH`, so the commands below pass each benchmark to `mpirun`
by its full path. Define the function again in any new shell.

Check <https://mvapich.cse.ohio-state.edu/benchmarks/> for the current version. If the build fails
with the HPC SDK compiler, rerun `configure` with `OMPI_CC=gcc OMPI_CXX=g++` set.

### Test all six node pairs

```bash
for pair in node1,node2 node2,node3 node3,node4 node4,node1 node1,node3 node2,node4; do
  echo "== ${pair}"
  mpirun -np 2 --host "${pair}" "$(osu osu_latency)" -m 8:8 | tail -1
  mpirun -np 2 --host "${pair}" "$(osu osu_bw)" -m 4194304:4194304 | tail -1
done
```

Expected results:

| Pair | Path | Latency, small message | Bandwidth, 4 MB |
|---|---|---|---|
| node1-node2, node2-node3, node3-node4, node4-node1 | RDMA | 2 to 3 us | about 24.5 GB/s |
| node1-node3, node2-node4 | TCP through a neighbor | 20 to 700 us, varies between runs and clusters | 3.8 to 4.9 GB/s |

Both clusters measured the same neighbor values. Diagonal latency was 19 to 480 us on the first cluster
and 240 to 690 us on the testbed over two days. Why it differs has not been examined.

A neighbor pair at about 3.3 GB/s means that at least one of its NICs came up after a cable was plugged
into a running node. Restart the nodes with all cables attached, as described in Step 1. To check one
NIC directly, run a raw RDMA write test between two neighbors. Run this from node1. It tests node2
sending to node3, because RDMA does not cross a forwarding node:

```bash
ssh node3 'ib_write_bw -R -d rocep1s0f1 -s 1048576 -D 5' &
sleep 2
ssh node2 'ib_write_bw -R -d rocep1s0f0 -s 1048576 -D 5 10.20.2.13'
wait
```

About 13,000 MB/s on one NIC function is healthy. About 1,600 MB/s is the degraded state.

**Success:** every pair completes. Neighbor pairs are within about 10 percent of the values above.
Diagonal pairs fall in the listed range.

### Test collectives on four nodes

```bash
mpirun -np 4 "$(osu osu_allreduce)" -m 8:1048576
mpirun -np 4 "$(osu osu_allgather)" -m 8:1048576
mpirun -np 4 "$(osu osu_alltoall)" -m 8:1048576
```

Expected average latency, from the testbed with the settings of Step 5:

| Collective | 8 bytes | 1 MB |
|---|---|---|
| allreduce | about 5 us | about 127 us |
| allgather | about 5 us | about 158 us |
| alltoall | 130 to 850 us | 2.4 to 3.3 ms |

Check that UCC ran the collective and that the radix settings are in effect:

```bash
mpirun -np 4 -x UCC_COLL_TRACE=info "$(osu osu_allreduce)" -m 8:8 -i 2 -x 0 2>&1 | grep -o 'CL_[A-Z]* {[A-Z_, ]*}' | sort -u
ucc_info -c | grep -c -E '^UCC_TL_UCP_(|ALLREDUCE_|ALLREDUCE_SRA_|ALLGATHER_|BCAST_SAG_|REDUCE_SRG_)KN_RADIX=2$'
```

**Success:** the first command prints `CL_HIER {TL_UCP}`. With more than one rank per node it prints
`CL_HIER {TL_SHM, TL_UCP}`. The second command prints 6. An 8-byte allreduce of several hundred
microseconds means the radix lines are missing from `ucc.conf` or sit below a section header.

Alltoall always crosses the diagonal pairs, so the TCP path bounds it.

### Confirm the transport on each path

Ask UCX to print the transport it selects, for one neighbor pair and one diagonal pair:

```bash
for pair in node1,node2 node1,node3; do
  echo "== ${pair}"
  mpirun -np 2 --host "${pair}" -x UCX_PROTO_INFO=y "$(osu osu_latency)" -m 8:8 2>&1 \
    | grep -oE '(rc_verbs|tcp)/[A-Za-z0-9:_]+' | sort -u
done
```

**Success:** the neighbor pair shows `rc_verbs` on a `roce` device. The diagonal pair shows `tcp` on a QSFP
interface such as `enp1s0f0np0`. No line names `enP7s7`.

### Confirm that MPI traffic stays off the management port

Measure the bytes sent through the management port of all four nodes while a diagonal test moves
several gigabytes:

```bash
mgmt_tx() {
  for n in node1 node2 node3 node4; do ssh "$n" cat /sys/class/net/enP7s7/statistics/tx_bytes; done \
    | awk '{s += $1} END {print s}'
}
before=$(mgmt_tx)
mpirun -np 2 --host node1,node3 "$(osu osu_bw)" -m 4194304:4194304 >/dev/null
after=$(mgmt_tx)
echo "management port bytes sent during the test: $((after - before))"
```

**Success:** under 50 MB. Background administration traffic is expected. Gigabytes mean MPI used
the management port. Check `UCX_NET_DEVICES` and the routes from Step 2.

### Test one-sided operations

```bash
for pair in node1,node2 node1,node3; do
  echo "== ${pair}"
  mpirun -np 2 --host "${pair}" "$(osu osu_acc_latency)" -m 8:8 | tail -1
done
```

**Success:** both runs complete. Expect about 30 us on the neighbor pair and several milliseconds on the
diagonal pair. An abort with `ucp_atomic_cswap64 failed` means `UCX_FENCE_MODE=weak` did not reach the
ranks.

### Optional: test GPU buffers

Build a CUDA-enabled copy of the benchmarks:

```bash
cd /srv/hpc-shared/downloads/osu-micro-benchmarks-${OSU_VERSION}
make distclean
./configure CC=mpicc CXX=mpicxx --enable-cuda --with-cuda=/usr/local/cuda --prefix=/srv/hpc-shared/osu-cuda
make -j 16 && make install
OSU_CUDA_BW=$(find /srv/hpc-shared/osu-cuda/libexec -name osu_bw -type f)
mpirun -np 2 --host node1,node2 "${OSU_CUDA_BW}" -d cuda -m 4194304:4194304 D D | tail -1
mpirun -np 2 --host node1,node3 "${OSU_CUDA_BW}" -d cuda -m 4194304:4194304 D D | tail -1
```

**Success:** both runs complete. DGX Spark does not support GPUDirect RDMA, so UCX stages GPU buffers
through host memory and bandwidth is lower than with host buffers. Expected values are to be recorded
during validation.

## Step 10. Record the working configuration

Save the versions and results of this installation so that problems can be compared against a known
state later. On node1:

```bash
{
  date
  for n in node1 node2 node3 node4; do
    ssh "$n" 'echo "== $(hostname)"
      grep -E "^DGX_SWBUILD_VERSION" /etc/dgx-release; uname -r
      nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
      dpkg-query -W -f "rdma-core \${Version}\n" rdma-core
      mpirun --version | head -1; ucx_info -v | grep -m1 version
      ip -br -4 addr | grep -E "^en(p1s0f|P2p1s0f)"
      sudo -n iptables -S FORWARD 2>/dev/null | grep 10.20 || echo "FORWARD rule: check with sudo"'
  done
} | tee /srv/hpc-shared/ring/validation-$(date +%Y%m%d).txt
```

Append the output of Steps 8 and 9 to the same file. A complete validation has:

| Check | Step | Pass criterion |
|---|---|---|
| Baseline | 1 | Same DGX OS major version, driver and `rdma-core` on all nodes |
| Ring | 2 | 9000-byte pings to all nodes, diagonal routes through a neighbor, all checks pass after a reboot |
| SSH | 2 | All 16 node pairs without a password |
| Storage | 3 | All nodes read and write `/srv/hpc-shared` over the ring |
| Environment | 5 | Same `nvc`, `mpirun` and UCX on all nodes |
| Limits | 5 | Stack and locked memory unlimited in a new SSH login on every node |
| GPU | 6 | `PASS` on all nodes |
| Launch | 8 | Four and eight ranks, correct placement, `PASS` |
| Pairs | 9 | All six pairs complete within the expected ranges |
| Collectives | 9 | Within the expected ranges |
| Paths | 9 | `rc_verbs` to neighbors, `tcp` to diagonals, no MPI traffic on `enP7s7` |
| One-sided | 9 | `osu_acc_latency` completes on a neighbor and a diagonal pair |

**Success:** Every check in the table passes, and the record is saved in `/srv/hpc-shared/ring/`.

## Step 11. Optional: run LAMMPS

LAMMPS is a widely used open-source molecular dynamics code, developed at Sandia National Laboratories
and by contributors around the world. Its KOKKOS package runs on the GB10 GPU in mixed precision, and
it runs on the ring without changes. The build uses GCC
with `nvcc` for the GPU code and the HPC SDK MPI.

### Build LAMMPS

On node1, with the environment from Step 5 loaded. On the testbed the build took about 6 minutes with
16 jobs, after the source was downloaded.

The build uses the LAMMPS release of September 30, 2026, `stable_30Sep2026_update1`. Use this
release or a later one. `Kokkos_ARCH_BLACKWELL121`, which builds for the GB10, is not available in
older releases, and their build stops with an error.

```bash
export OMPI_CC=gcc OMPI_CXX=g++
export PATH=/usr/local/cuda/bin:${PATH}
SRC=/srv/hpc-shared/lammps/src
INSTALL=/srv/hpc-shared/lammps/kokkos-mixed
git clone --depth 1 --branch stable_30Sep2026_update1 https://github.com/lammps/lammps "${SRC}"
cmake -S "${SRC}/cmake" -B "${INSTALL}-build" \
  -D CMAKE_INSTALL_PREFIX="${INSTALL}" -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_MPI=yes -D BUILD_OPENMP=no -D BUILD_SHARED_LIBS=OFF \
  -D PKG_KOKKOS=yes -D PKG_MANYBODY=yes \
  -D Kokkos_ENABLE_CUDA=yes -D Kokkos_ENABLE_SERIAL=yes -D Kokkos_ARCH_BLACKWELL121=ON \
  -D KOKKOS_PREC=mixed -D CMAKE_NO_SYSTEM_FROM_IMPORTED=ON \
  -D CMAKE_CXX_COMPILER="${SRC}/lib/kokkos/bin/nvcc_wrapper" \
  -D MPI_C_COMPILER="$(command -v mpicc)" -D MPI_CXX_COMPILER="$(command -v mpicxx)"
cmake --build "${INSTALL}-build" -j 16 --target install
"${INSTALL}/bin/lmp" -h | grep -A 2 '^Installed packages'
```

**Success:** the installed packages include `KOKKOS` and `MANYBODY`. `KOKKOS_PREC` is fixed at build time.
`single` performed the same as `mixed` for these inputs in earlier tests by the LAMMPS developers.
`PKG_MANYBODY` adds the Tersoff and EAM potentials, and Lennard-Jones needs no extra package. These
three are the only potentials tested here. Other workflows need other packages, added the same way
with `-D PKG_NAME=yes`. SNAP, for example, is in `PKG_ML-SNAP`, which has not been tested here.

### Run the benchmarks

The Lennard-Jones benchmark ships with LAMMPS as `bench/in.lj`. At this release it ends with a fixed
`run 100`, so make the step count a variable:

```bash
mkdir -p /srv/hpc-shared/results/lj && cd /srv/hpc-shared/results/lj
sed 's/^run[[:space:]]\+100$/run ${iterations}/' /srv/hpc-shared/lammps/src/bench/in.lj > in.lj
mpirun -np 4 /srv/hpc-shared/lammps/kokkos-mixed/bin/lmp -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 1000 -in in.lj
```

The box of 8 x 4 x 8 unit blocks holds about 8.2 million atoms. The figure of merit is the
`Matom-step/s` value on the `Performance:` line. Use `-np 1` for a single-node reference, and
`-var iterations 10` for a quick smoke test.

The Tersoff benchmark for bulk silicon uses the input `in.tersoff` from the `spark-hpc` toolkit, a
subset of the runs in the LAMMPS example `examples/tersoff/in.tersoff`, and the potential file
`potentials/Si.tersoff` from the LAMMPS source:

```bash
mkdir -p /srv/hpc-shared/results/tersoff && cd /srv/hpc-shared/results/tersoff
cp ~/spark-hpc/apps/lammps/in.tersoff /srv/hpc-shared/lammps/src/potentials/Si.tersoff .
mpirun -np 4 /srv/hpc-shared/lammps/kokkos-mixed/bin/lmp -k on g 1 -sf kk \
  -pk kokkos neigh half newton on comm device binsize 4.2 gpu/aware on \
  -var x 8 -var y 4 -var z 4 -var iterations 1000 -in in.tersoff
```

`-k on g 1` tells Kokkos that each node has one GPU, which matches one DGX Spark. With one rank per
node, each rank uses its node's GPU. Do not raise the number to put more work on the GPU. A Spark has
only one GPU, and `-k on g 2` fails. With four ranks LAMMPS chose a 2 x 1 x 2 processor grid
for both inputs. With the launch order from Step 5, every pair of face neighbors in that grid is a
cabled pair, so no halo traffic crosses a diagonal. Add `processors * * * file procmap.txt` at the
top of an input to record the rank map.

### Results on the testbed

Measured on 2026-11-12 after all four nodes were restarted with their cables attached. Each case is
the mean of five runs of 1000 steps after one warm-up run, in million atom-steps per second. The spread
between repeats was 0.01 to 0.35 percent, and the GPUs did not throttle: the lowest SM clock sample was
4 percent under the mean and the peak temperature was 75 C.

| Case | Lennard-Jones | Tersoff |
|---|---|---|
| 1 node | 175.5 | 165.0 |
| 2 nodes | 333.1 | 317.8 |
| 4 nodes, `comm device gpu/aware on` | 624.0 | 591.3 |
| 4 nodes, `comm host gpu/aware off` | 413.8 | 381.7 |
| 4 nodes, `comm device gpu/aware off` | 318.1 | 293.5 |

- Speedup over one node: Lennard-Jones 1.90 on two nodes and 3.55 on four, Tersoff 1.93 and 3.58.
- Passing GPU buffers to MPI was the fastest option by far: 1.5 times faster than packing on the host
  and 2.0 times faster than packing on the GPU with host buffers for MPI.
  If MPI ever reports errors with GPU buffers, set `gpu/aware off`, and then also `comm host`.
- Launched from node2 without the `seq` placement, Lennard-Jones dropped by about a third, because both
  diagonal pairs carried halo traffic. That run was taken before the NIC restart described in Step 1, so
  compare it with the 554 measured from node1 at the same time.

### Where the time goes

LAMMPS prints a timing breakdown at the end of each run, but with the GPU running asynchronously the
`Comm` row also absorbs time spent waiting for GPU kernels and is meaningless. For a real breakdown, run
a short profile with synchronous kernel launches:

```bash
cd /srv/hpc-shared/results/lj
mpirun -np 4 -x CUDA_LAUNCH_BLOCKING=1 /srv/hpc-shared/lammps/kokkos-mixed/bin/lmp -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 100 -in in.lj
```

Seconds per 100 steps on the testbed, from such runs:

| Section | LJ, 1 node | LJ, 4 nodes | Tersoff, 1 node | Tersoff, 4 nodes |
|---|---|---|---|---|
| Pair | 1.968 | 0.501 | 3.818 | 0.958 |
| Neigh | 2.187 | 0.616 | 0.796 | 0.207 |
| Comm | 0.055 | 0.184 | 0.051 | 0.130 |
| Modify, Output and Other | 0.399 | 0.116 | 0.573 | 0.138 |
| Comm share of the loop | 1.2 % | 13.0 % | 1.0 % | 9.1 % |

Pair forces divide by 3.9 to 4.0 on four GPUs and neighbor lists by 3.5 to 3.8. The growth in communication
time accounts for most of the gap between the measured speedup and 4.0. Without
`CUDA_LAUNCH_BLOCKING=1`, the same four-node run reported `Comm` at 52 to 55 percent.

An Nsight Systems trace of the same runs showed GPU kernel time on rank 0 falling from 5486 ms on one
node to 1362 ms on four, a ratio of 4.03. With `gpu/aware on`, UCX copied about 2.4 GB from device to
host and 2.4 GB back in about 1500 copies each, which took about 43 ms in each direction per rank. Staging
GPU buffers through host memory is therefore cheap on the GB10. The toolkit's `nsys-rank` wrapper
records such traces for one rank or all of them.

The `spark-hpc` toolkit wraps these steps in `apps/lammps/build.sh` and `apps/lammps/run.sh`. Its
`docs/RUNNING-AN-APPLICATION.md` is a step-by-step walkthrough for users, covering how to check the
rank map, read the performance and timing output, and run scaling experiments.

## Optional tuning

### Check the PCIe Maximum Read Request size

On the first cluster, one node's NIC used a Maximum Read Request size of 256 bytes while the others
used 512. Raising it to 512 increased that node's aggregate bidirectional RDMA bandwidth from about
173 to 224 Gb/s.

On every node, check the four ConnectX-7 functions:

```bash
for dev in 0000:01:00.0 0000:01:00.1 0002:01:00.0 0002:01:00.1; do printf '%s: ' "$dev"; sudo lspci -s "$dev" -vv | grep -o 'MaxReadReq [0-9]* bytes'; done
```

Confirm with `lspci | grep -i connectx` that these addresses are the ConnectX-7 functions on your
system. If every function reports 512 bytes, no change is needed.

For a function that reports 256 bytes, set 512 bytes and check it:

```bash
sudo setpci -s 0000:01:00.0 CAP_EXP+8.w=2000:7000
sudo lspci -s 0000:01:00.0 -vv | grep -o 'MaxReadReq [0-9]* bytes'
```

The masked write changes only the Maximum Read Request field. To restore 256 bytes, write
`CAP_EXP+8.w=1000:7000`.

`setpci` changes do not survive a reboot. To apply the setting at every boot, create
`/etc/systemd/system/cx7-maxreadreq.service` on each node that needs it:

```ini
[Unit]
Description=Set ConnectX-7 PCIe MaxReadReq to 512 bytes

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/setpci -s 0000:01:00.0 CAP_EXP+8.w=2000:7000
ExecStart=/usr/bin/setpci -s 0000:01:00.1 CAP_EXP+8.w=2000:7000
ExecStart=/usr/bin/setpci -s 0002:01:00.0 CAP_EXP+8.w=2000:7000
ExecStart=/usr/bin/setpci -s 0002:01:00.1 CAP_EXP+8.w=2000:7000

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now cx7-maxreadreq.service
```

Reboot and run the check again. The service does not run when the NIC driver is reloaded without a
reboot. In that case, run `sudo systemctl restart cx7-maxreadreq.service`.

### Set the stack size for one run

Step 5 already sets an unlimited stack for every login. If a system keeps a lower limit, for example
because the limits file was not installed, a small wrapper on the shared storage sets it for one run.
Create `/srv/hpc-shared/ring/bin/unlim`:

```bash
#!/bin/sh
ulimit -s unlimited 2>/dev/null
exec "$@"
```

```bash
chmod +x /srv/hpc-shared/ring/bin/unlim
mpirun -np 4 unlim ./app
```

OpenMP threads other than the main thread take their stack size from `OMP_STACKSIZE`, not from the
limit. Pass it to the ranks when needed, for example `mpirun -np 4 -x OMP_STACKSIZE=512M ./app`.

## Alternative MPI and UCX configurations

The default stack is HPC SDK 26.9 with its bundled HPC-X 2.50. These options exist for users who need
the `mlx5` transports or an older Open MPI.

### UCX built on the Spark, with the bundled Open MPI

A UCX built against the Spark's own `rdma-core` loads the `mlx5` transports, and the one-sided test
passes without `UCX_FENCE_MODE=weak`. UCX 1.16.0 through 1.23.2 and the current
development branch were validated this way on the first cluster with a one-sided reproducer. The full test suites have not yet been run with this
combination.

On node1, as the user who owns `/srv/hpc-shared`:

```bash
cd /srv/hpc-shared/downloads
git clone --depth 1 --branch v1.23.2 https://github.com/openucx/ucx.git ucx-1.23.2
cd ucx-1.23.2
./autogen.sh
./contrib/configure-release --prefix=/srv/hpc-shared/ucx-1.23.2 \
  --with-verbs --with-rc --with-dc --with-ud --with-cuda=/usr/local/cuda
make -j 16 && make install
/srv/hpc-shared/ucx-1.23.2/bin/ucx_info -d | grep -E 'Transport: rc_mlx5' | head -1
```

The packages it needs, `gcc`, `make`, `autoconf`, `automake`, `libtool`, `libibverbs-dev`,
`librdmacm-dev` and `libnuma-dev`, are part of DGX OS 7.

The HPC SDK environment puts the HPC-X UCX first in `LD_LIBRARY_PATH`, and that setting reaches every
rank, so the new UCX must be selected inside each rank. Create `/srv/hpc-shared/ring/bin/ucx-run`:

```bash
#!/bin/sh
export LD_LIBRARY_PATH=/srv/hpc-shared/ucx-1.23.2/lib:${LD_LIBRARY_PATH}
exec "$@"
```

```bash
chmod +x /srv/hpc-shared/ring/bin/ucx-run
mpirun -np 4 -x UCX_LOG_LEVEL=info ucx-run ./mpi_hello 2>&1 | grep -m4 'UCX  INFO.*version'
```

**Success:** every rank reports UCX 1.23.2. UCX reads `ucx.conf` relative to its own installation, so
copy the ring settings from Step 5 to the top of `/srv/hpc-shared/ucx-1.23.2/etc/ucx/ucx.conf`
as well. The tested runs with a source-built UCX used
`UCX_TLS=rc_v,tcp,self,sm`. Whether the default `UCX_TLS` from Step 5 performs as well with
this UCX is to validate.

### HPC-X 2.26 with Open MPI 4.1

HPC-X 2.26 for aarch64, Ubuntu 24.04, the inbox RDMA stack and CUDA 13 passed every suite on the
first cluster without `UCX_FENCE_MODE=weak`, because Open MPI 4.1 does not issue the fence that
triggers the UCX issue. Its UCX also uses `rc_verbs` only. Download
`hpcx-v2.26-gcc-inbox-ubuntu24.04-cuda13-aarch64` from <https://developer.nvidia.com/networking/hpc-x>,
then in `ring-env.sh` set `HPCX_HOME` to its directory and load `hpcx-init-ompi.sh`. The MPI settings
of Step 5 live in the bundled HPC-X, so repeat them in this installation. Open MPI 4.1 has no
`prte-mca-params.conf` and needs different launch settings, which are to validate.

Differences from the default stack:

- Open MPI 4.1 is being phased out in future HPC-X releases and lacks two recent one-sided fixes.
- Use `--mca oob_tcp_if_include` in place of `--prtemca prte_if_include` in `mpirun`.
- Rebuild every application and benchmark against it. Binaries built against Open MPI 5 fail with
  `symbol lookup error`.

### Open MPI built from source

Open MPI 5.0.10rc2 and the development branch were validated on the first cluster, built against a source-built UCX with
`--with-ucx=<UCX prefix> --without-hcoll` and internal PMIx, PRRTE, hwloc and libevent. Open MPI does
not link `rdma-core` itself, so the UCX build is what matters on a Spark.

## Undo the setup

Undo the changes in reverse order. These steps undo the manual setup in this guide, which keeps
backups with the suffix `.before-ring`. A cluster set up with the `spark-hpc` toolkit is undone with
`spark-hpc rollback` instead. Unmount the shared storage before taking the ring down, because a
hard NFS mount waits while its server is unreachable.

On node1, restore the HPC-X configuration files saved in Step 5:

```bash
. /srv/hpc-shared/ring/ring-env.sh
OMPI=$(dirname "$(dirname "$(command -v mpirun)")")
UCX=$(dirname "$(dirname "$(command -v ucx_info)")")
UCC=$(dirname "$(dirname "$(command -v ucc_info)")")
for f in "$OMPI/etc/openmpi-mca-params.conf" "$OMPI/etc/prte-mca-params.conf" \
         "$UCX/etc/ucx/ucx.conf" "$UCX/mt/etc/ucx/ucx.conf" "$UCC/share/ucc.conf"; do
  [ -f "$f.before-ring" ] && mv "$f.before-ring" "$f"
done
```

On every node, remove the environment line from `~/.bashrc`:

```bash
sed -i '\#/srv/hpc-shared/ring/ring-env.sh#d' ~/.bashrc
```

On node2, node3 and node4, remove the NFS mount:

```bash
sudo systemctl stop 'srv-hpc\x2dshared.automount' 'srv-hpc\x2dshared.mount'
sudo sed -i '\#^node1:/srv/hpc-shared #d' /etc/fstab
sudo systemctl daemon-reload
```

On node1, remove the export:

```bash
sudo rm /etc/exports.d/hpc-shared.exports
sudo exportfs -rav
```

`/srv/hpc-shared` and its contents stay on node1. Delete them only if nothing else uses them.

On every node, remove the ring configuration:

```bash
sudo sed -i '/^# DGX Spark ring$/,+4d' /etc/hosts
sudo systemctl disable --now spark-ring-forward.service
sudo rm /etc/systemd/system/spark-ring-forward.service
sudo rm /etc/sysctl.d/90-spark-ring.conf
sudo rm /etc/security/limits.d/90-spark-hpc-limits.conf
sudo rm /etc/netplan/60-spark-ring.yaml
sudo systemctl daemon-reload
```

If you disabled other Netplan files in Step 2, rename them back to `.yaml`. Restore each mixed-file
backup made in Step 2 to its original path, after reviewing any changes made since the backup; for
example, `sudo cp -a /etc/netplan/50-cloud-init.yaml.before-spark-hpc /etc/netplan/50-cloud-init.yaml`.
If you installed the
MaxReadReq service, run `sudo systemctl disable --now cx7-maxreadreq.service` and remove its file.
Then reboot every node to clear the ring addresses, routes and kernel settings.

On the test cluster, IP forwarding stayed on and locked memory stayed unlimited after the undo.
Neither comes from this playbook. DGX OS ships its own limits file, `99-nv-spark-limits.conf`, and
something else on the system keeps forwarding on.

## Next steps

- Build and run your own programs with `docs/GETTING-STARTED.md` in the `spark-hpc` toolkit.
- Follow `docs/RUNNING-AN-APPLICATION.md` in the toolkit for a guided LAMMPS walkthrough.
- Use the Troubleshooting tab if a check fails.

### Resources

- [NVIDIA HPC SDK documentation](https://docs.nvidia.com/hpc-sdk/)
- [NVIDIA HPC SDK installation guide](https://docs.nvidia.com/hpc-sdk/installation-guide/index.html)
- [NVIDIA HPC-X](https://developer.nvidia.com/networking/hpc-x)
- [Connect Multiple DGX Sparks for Distributed Workloads](https://build.nvidia.com/spark/connect-multiple-sparks)
- [Set Up NCCL for Multi-Node GPU Communication](https://build.nvidia.com/spark/nccl)
- [DGX OS 7 release notes](https://docs.nvidia.com/dgx/dgx-os-7-user-guide/release_notes.html)
- [OSU Micro-Benchmarks](https://mvapich.cse.ohio-state.edu/benchmarks/)
- [DGX Spark support](https://www.nvidia.com/en-us/support/dgx-spark/)
