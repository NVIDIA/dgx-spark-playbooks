# Getting started on your DGX Spark cluster

This guide is for anyone who builds and runs programs on a four-node DGX Spark cluster that was set
up with `spark-hpc`. It covers the environment, building MPI and GPU programs, launching them,
writing programs that run well on the ring, and running LAMMPS.

Status: draft. Every command in this guide was run from node2 on a four-node testbed on
2026-11-13, and 13 of 16 steps passed as written. The three failures had two causes, and both are now
handled: build on node1, as section 3 says, and profile with `NSYS_RANK=all`, as section 8 says.

## 1. Your environment

Every shell on every node loads `/srv/hpc-shared/ring/ring-env.sh`. It provides:

| Tool | Purpose |
|---|---|
| `nvc`, `nvc++`, `nvfortran` | HPC SDK C, C++ and Fortran compilers with OpenACC, OpenMP and standard parallelism for the GPU |
| `nvcc` | CUDA compiler |
| `mpicc`, `mpicxx`, `mpifort` | MPI compiler wrappers around the HPC SDK compilers |
| `mpirun` | Open MPI 5 launcher from HPC-X, already configured for the ring |
| `unlim` | Runs a command with an unlimited stack size, for systems where the default limit was not raised |
| `nsys-rank` | Profiles one MPI rank, or all of them, with Nsight Systems |

Check that everything is there:

```bash
command -v nvc mpicc mpirun
mpirun --version | head -1
```

If a command is missing, open a new terminal. If it is still missing, ask whoever set up the cluster
to run `spark-hpc env verify`.

By default the environment is set up for the account that ran `spark-hpc`. For other accounts, the
administrator runs `spark-hpc env apply --system` and creates a folder for each user in
`/srv/hpc-shared`. Every account needs the same user ID and group ID on all four nodes.

The ring settings for MPI live in the configuration files of the shared HPC-X installation, not in
your environment. You do not need any `-x` or `--mca` options for the network. `ucx_info -c` shows
the UCX settings in effect.

## 2. Where to put your work

Work in the shared folder, for example `/srv/hpc-shared/$USER`. MPI starts your program on all four
nodes, and each node must see the same program and input files at the same path. Your home
directory is not shared between the nodes.

```bash
mkdir -p "${RING_SHARED:?Load ring-env.sh first}/${USER}" && cd "${RING_SHARED}/${USER}"
cp -r "${RING_SHARED}/examples" .
cd examples
```

## 3. Build programs

### MPI programs

```bash
mpicc   -O2 -o app app.c
mpicxx  -O2 -o app app.cpp
mpifort -O2 -o app app.f90
```

The wrappers use the HPC SDK compilers. To build a C or C++ program with GCC instead, set
`OMPI_CC=gcc` and `OMPI_CXX=g++`. DGX OS does not include a GCC Fortran compiler.

Build on node1. A program built on node2, node3 or node4 can fail to start on node1 for a minute or
more, with `Text file busy` or with exit status 213 and no output. node1 serves the shared folder.
The cause is not known yet.

### GPU programs

Each Spark has one GB10 GPU. Its CPU and GPU share the same memory. The HPC SDK compilers detect the
GB10 and build for it by default.

| Model | Compile | Notes |
|---|---|---|
| OpenACC | `nvc -acc -Minfo=accel` | `-Minfo=accel` reports which loops run on the GPU. |
| OpenMP offload | `nvc -mp=gpu -Minfo=mp` | |
| C++ standard parallelism | `nvc++ -stdpar=gpu` | Parallel algorithms such as `std::for_each` with `std::execution::par_unseq` run on the GPU. |
| Fortran `do concurrent` | `nvfortran -stdpar=gpu` | |
| CUDA | `nvcc -arch=sm_121` | GB10 is compute capability 12.1. |

Combine them with MPI by using the MPI wrapper, for example `mpicc -acc`.

The GB10 is much faster at FP32 than at FP64. Use single or mixed precision where your algorithm
allows it.

Set `NVCOMPILER_ACC_NOTIFY=1` when you run an OpenACC program to see each GPU kernel launch. It is a
quick way to confirm that the GPU does the work.

## 4. Run programs

### The basics

```bash
mpirun -np 4 ./app
```

This starts one rank on each node, in the order node1, node2, node4, node3, from whichever node you
launch it. One rank per node is the natural layout for GPU programs, because each node has one GPU.
`mpirun -np 2` uses node1 and node2, which are cabled neighbors.

Ranks are placed line by line from the ring hostfile, `$RING_HOSTFILE`, which repeats the four nodes
in that order. Useful variations:

| Goal | Command |
|---|---|
| Specific nodes | `mpirun -np 2 --host node1,node3 ./app`. List one entry per rank, for example `--host node1,node2,node1,node2` for four ranks. |
| Several ranks per node, spread round-robin | `mpirun -np 16 ./app` |
| Several ranks per node, consecutive ranks together | Write your own hostfile with each node repeated, then `mpirun --hostfile myhosts -np 16 ./app`. See below. |
| OpenMP threads in each rank | `mpirun -np 4 -x OMP_NUM_THREADS=20 --bind-to none ./app` |
| Larger stacks for OpenMP threads | `mpirun -np 4 -x OMP_STACKSIZE=512M ./app`. The main stack is already unlimited. |
| Any other environment variable | `mpirun -np 4 -x NAME=value ./app` |

A hostfile for four consecutive ranks per node:

```bash
for n in node1 node2 node4 node3; do for i in 1 2 3 4; do echo "$n"; done; done > myhosts
mpirun --hostfile myhosts -np 16 ./app
```

Open MPI binds each rank to CPU cores. With one or two ranks per node, a threaded program can end up
on a single core. Add `--bind-to none` for threaded programs and check with `top` that all cores are
busy.

### Run in the background

For long runs, use `tmux` or `nohup` so the job survives a dropped connection:

```bash
nohup mpirun -np 4 ./app > run.log 2>&1 &
```

## 5. Write programs that suit the ring

Every node has a direct 200 Gb/s cable to two neighbors. The two pairs across the ring, node1 and
node3, and node2 and node4, communicate through a neighbor over TCP.

| Path | Latency | Bandwidth |
|---|---|---|
| Cabled neighbors | 2 to 3 us | about 24.5 GB/s |
| Diagonal pairs | 20 to 700 us, variable | 3.8 to 4.9 GB/s |

If cabled neighbors reach only about 3 GB/s, a QSFP cable was plugged in while a node was running, and
that node's network card is in a slow state. Restarting the nodes with the cables attached fixes it.

Programs run best when most of their messages go to neighbors:

- **Use a 2 x 2 process grid.** Create it with `MPI_Dims_create` and `MPI_Cart_create` with
  `reorder` set to 0. With the launch order node1, node2, node4, node3, every pair of face neighbors
  in the grid is a cabled pair. `heat2d.c` in the examples does exactly this, and LAMMPS chooses a
  grid with the same property on its own.
- **Small collectives are fast.** UCC runs the collectives with settings that keep every step on a
  cabled pair. An 8-byte `MPI_Allreduce` across four nodes takes about 5 us and a barrier about 5 us.
  To compare a run without UCC, add `--mca coll ^hcoll,ucc` to `mpirun`.
- **Avoid all-to-all patterns where you can.** `MPI_Alltoall`, global transposes and 3D FFTs always
  cross the diagonals. A 1 MB `MPI_Alltoall` takes 2.4 to 3.3 ms.
- **Overlap communication with computation.** Start halo exchanges with `MPI_Isend` and `MPI_Irecv`,
  compute the interior, then wait.

### GPU data and MPI

Pass GPU memory directly to MPI calls. DGX Spark does not support GPUDirect RDMA, so MPI copies GPU
data through host memory behind the scenes, but this was still the fastest option in testing. With
LAMMPS on four nodes, GPU buffers passed to MPI gave 624 million atom-steps per second, against 414
with buffers packed on the host and 318 with GPU-side packing but host buffers for MPI. The staging
copies inside MPI took about 43 ms in each direction per rank over the whole run.

The `heat2d` example builds both ways, so you can compare on your own code pattern:

```bash
make heat2d heat2d_host
mpirun -np 4 ./heat2d 4096 1000
mpirun -np 4 ./heat2d_host 4096 1000
```

`heat2d` passes GPU buffers to MPI through `#pragma acc host_data use_device`. `heat2d_host` copies
the halos to the host with `#pragma acc update self` first.

## 6. Walk through the heat2d example

`heat2d` solves 2D heat diffusion in FP32. Each rank owns a square block of the grid and exchanges one
row or column of cells with each of its neighbors every step.

```bash
cd "${RING_SHARED:?Load ring-env.sh first}/${USER}/examples"
make heat2d
mpirun -np 1 ./heat2d 4096 1000
mpirun -np 4 ./heat2d 4096 1000
```

The output shows the process grid, where each rank runs, the run time and the throughput in cell
updates per second:

```text
process grid 2 x 2, local block 4096 x 4096, 1000 steps
  rank 0 at (0,0) on spark-a
  rank 1 at (0,1) on spark-b
  rank 2 at (1,0) on spark-d
  rank 3 at (1,1) on spark-c
time ... s, ... G cell updates/s, heat sum ...
```

Each rank keeps the same block size, so four ranks solve a grid four times larger. If the ring works
well, the four-rank run takes about as long as the one-rank run and reports about four times the
throughput.

## 7. Run LAMMPS

LAMMPS is a widely used open-source molecular dynamics code. Its KOKKOS package runs on the GB10 in mixed
precision, and it needs no changes for the ring. The scripts are in `apps/lammps/` in the `spark-hpc`
toolkit on node1. This section is a summary. `RUNNING-AN-APPLICATION.md` in the same folder walks
through the build and runs step by step and explains how to read the results.

Build it once. On the testbed the build took about 6 minutes with 16 jobs, plus the time to clone
the source:

```bash
~/spark-hpc/apps/lammps/build.sh
```

This clones the September 30, 2026 release, `stable_30Sep2026_update1`, into
`/srv/hpc-shared/lammps/src` and installs `lmp` into `/srv/hpc-shared/lammps/kokkos-mixed/bin`. It
builds with GCC and `nvcc`, using the HPC SDK MPI.

Run the two standard benchmarks, each with about 8.2 million atoms:

```bash
~/spark-hpc/apps/lammps/run.sh lj 1
~/spark-hpc/apps/lammps/run.sh lj 4
~/spark-hpc/apps/lammps/run.sh tersoff 4
```

Each run prints the LAMMPS performance line, the processor grid and the rank map, and saves its input,
output and metadata under `/srv/hpc-shared/results/`. The number to compare is million atom-steps per
second, which grows with the number of GPUs when scaling is good.

Results on the testbed, mean of five runs of 1000 steps:

| Benchmark | 1 node | 2 nodes | 4 nodes | Speedup on 4 nodes |
|---|---|---|---|---|
| Lennard-Jones | 175.5 | 333.1 | 624.0 | 3.55 |
| Tersoff | 165.0 | 317.8 | 591.3 | 3.58 |

The command underneath is a plain `mpirun` with the KOKKOS options. `run.sh` runs it in a results
folder that holds the prepared `in.lj`, as described in `RUNNING-AN-APPLICATION.md`:

```bash
mpirun -np 4 "${RING_SHARED:?Load ring-env.sh first}/lammps/kokkos-mixed/bin/lmp" -k on g 1 -sf kk -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 1000 -in in.lj
```

`-k on g 1` means one GPU per node, which matches one DGX Spark. A Spark has only one GPU, so
`-k on g 2` fails. If MPI misbehaves with GPU buffers, set `GPU_AWARE=off` for
`run.sh`, and then also `COMM=host`. Both are slower.

## 8. Profile a run

Nsight Systems is part of the HPC SDK. The `nsys-rank` wrapper starts it for the ranks you choose and
runs the other ranks unchanged. Set `NSYS_RANK=all` to record every rank:

```bash
mpirun -np 4 -x NSYS_RANK=all nsys-rank ./heat2d 4096 200
```

It traces CUDA and MPI and writes one report per rank, `nsys-rank0.nsys-rep` to
`nsys-rank3.nsys-rep`. Without `NSYS_RANK` the wrapper profiles rank 0 alone and traces CUDA only. MPI
tracing must be on for every rank or for none. With MPI tracing on a single rank, heat2d hangs in its
first barrier with a UCC `Message truncated` error, because the tracing part of Nsight Systems makes
an MPI call that the other ranks do not take part in. Open the reports in the Nsight Systems GUI on
your computer. Keep profiled runs short, a few hundred steps at most.

`PROFILING.md` in the same folder has the full guidance: the commands, what the reports contain, the
measured cost, and how to clean up after a profiled run that was stopped.

For a program that also prints its own timing breakdown, such as LAMMPS, set `CUDA_LAUNCH_BLOCKING=1`
for a profiling run with `-x CUDA_LAUNCH_BLOCKING=1`. Without it, GPU kernels run asynchronously and
time spent waiting for them shows up in whichever section happens to wait, usually communication.

## 9. When something goes wrong

| Symptom | First thing to try |
|---|---|
| The job hangs at start, or aborts with `UD endpoint ... unhandled timeout error` | The ring settings are missing. Run `spark-hpc env verify` and `spark-hpc network verify` on node1. |
| A job is fast from node1 but slow from another node | The launch order changed. Check `mpirun -np 4 hostname` from that node, and run `spark-hpc env verify`. |
| `command not found` on a remote node | The program is not in the shared folder, or the path is relative to a folder that only exists on node1. |
| Segmentation fault at start | Check that `ulimit -s` shows `unlimited` in a new login. If not, run through `unlim`, for example `mpirun -np 4 unlim ./app`, and ask for `spark-hpc limits verify`. |
| Very slow communication | `spark-hpc validate`. If cabled neighbors reach only about 3 GB/s, restart the nodes with the cables attached. Then check that your heavy traffic goes to neighbors. |
| MPI errors about one-sided operations | `ucx_info -c \| grep FENCE` must show `UCX_FENCE_MODE=weak`. Run `spark-hpc env verify`. |
| `not enough slots` or a mapping error with `--host` | List one host entry per rank, or leave out `--host` to use the ring hostfile. |
| `Text file busy`, or exit status 213 with no output, right after you build a program | Build on node1. A program built on node2, node3 or node4 can fail to start on node1 for a minute or more. The cause is not known yet. |
| A profiled run hangs with a UCC `Message truncated` error | MPI tracing was on for some ranks only. Profile every rank with `-x NSYS_RANK=all`, as in section 8. See `PROFILING.md`. |

`spark-hpc validate` runs the full set of tests and saves a report in
`/srv/hpc-shared/ring/reports/`. Include that report and your command when you ask for help.
