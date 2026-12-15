# Running an application: LAMMPS on four DGX Sparks

This walkthrough takes a real application from source to a four-node run on the DGX Spark ring. It
uses LAMMPS, a widely used molecular dynamics code, and its standard Lennard-Jones and Tersoff
benchmarks. Along the way it shows how to check that a run uses the GPUs and the ring correctly, how
to read the results, and how to tell whether the cluster scales.

Status: draft. The commands and results match what ran on the four-node testbed on 2026-11-12, after
every node was restarted with its cables attached. On 2026-11-13 every command was run again from
node2, and 17 of 18 steps passed. The one failure was the package list printed by `build.sh`, which
is fixed in this version. The weak-scaling runs in Step 8 have not been run there yet.

## What you need

- A cluster set up with `spark-hpc setup`, with `spark-hpc validate` passing. In particular, the
  neighbor pairs must reach about 24 GB/s. If they reach only about 3 GB/s, a QSFP cable was plugged in
  while a node was running. Restart all four nodes with the cables attached before you measure.
- The `spark-hpc` toolkit on node1, in `~/spark-hpc`.
- About 10 minutes for the build, including the download of the source, and 15 minutes for the runs.
  On the testbed the build itself took 6 minutes with 16 jobs.

Run every command on node1 in a normal terminal. The environment from `ring-env.sh` is already loaded.

## Step 1: Build LAMMPS

```bash
~/spark-hpc/apps/lammps/build.sh
```

The script clones the LAMMPS release `stable_30Sep2026_update1` into `/srv/hpc-shared/lammps/src` and
builds it into `/srv/hpc-shared/lammps/kokkos-mixed`. Everything lands in the shared folder, so all
four nodes can run it.

The build uses the LAMMPS release of September 30, 2026, `stable_30Sep2026_update1`. Use this
release or a later one. `Kokkos_ARCH_BLACKWELL121`, which builds for the GB10, is not available in
older releases, and their build stops with an error.

The build uses these choices:

| Setting | Why |
|---|---|
| `PKG_KOKKOS` with `Kokkos_ENABLE_CUDA` and `Kokkos_ARCH_BLACKWELL121` | Runs the simulation on the GB10 GPU. |
| `KOKKOS_PREC=mixed` | Uses FP32 for most of the force computation and FP64 where accuracy needs it. The GB10 is much faster at FP32. |
| `PKG_MANYBODY` | Adds the Tersoff potential used in Step 7, and EAM. Lennard-Jones needs no extra package. These three are the only potentials tested here. |
| `nvcc_wrapper` with GCC, and `OMPI_CC=gcc` | Kokkos builds its CUDA code this way. MPI comes from the HPC SDK. |

When it finishes, the script prints the installed packages and a `PASS` line. Check that the list
includes `KOKKOS` and `MANYBODY`:

```text
Installed packages: KOKKOS MANYBODY
PASS: /srv/hpc-shared/lammps/kokkos-mixed/bin/lmp
```

## Step 2: Prepare a run directory

Each run gets its own directory in the shared folder, because every rank writes and reads from the
same path. The `run.sh` script in the toolkit does this for you, but the steps are simple enough to do
by hand once:

```bash
mkdir -p /srv/hpc-shared/$USER/lj && cd /srv/hpc-shared/$USER/lj
{ echo "processors * * * file procmap.txt"
  sed 's/^run[[:space:]]\+100$/run ${iterations}/' /srv/hpc-shared/lammps/src/bench/in.lj; } > in.lj
LMP=/srv/hpc-shared/lammps/kokkos-mixed/bin/lmp
```

Two small changes to the stock `bench/in.lj` input:

- The first line asks LAMMPS to write `procmap.txt`, which shows which grid position each rank got and
  which node it ran on. Step 5 uses it.
- The input ends with a fixed `run 100`. The `sed` command turns the step count into a variable, so
  you can set it from the command line.

## Step 3: Smoke test on one node

Run 10 steps on one GPU to check that everything works:

```bash
mpirun -np 1 $LMP -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 10 -in in.lj
```

What the options mean:

| Option | Meaning |
|---|---|
| `-k on g 1` | Turn on Kokkos with one GPU per node, which matches one DGX Spark. Each rank uses the GPU of its node. A Spark has only one GPU, so `-k on g 2` fails. |
| `-sf kk` | Use the Kokkos version of every style that has one, so the work runs on the GPU. |
| `-pk kokkos ...` | Kokkos settings tuned for this benchmark. `comm device` packs halo data on the GPU, and `gpu/aware on` hands GPU buffers straight to MPI. |
| `-var x 8 -var y 4 -var z 8` | Replicate the base box 8 x 4 x 8 times, which gives 8,192,000 atoms. |
| `-var iterations 10` | Number of time steps. |

Look for these lines in the output:

```text
KOKKOS mode with Kokkos version 5.2.1 is enabled
  1 by 1 by 1 MPI processor grid
Created 8192000 atoms
Loop time of 0.50699 on 1 procs for 10 steps with 8192000 atoms
```

If the first line is missing, LAMMPS is running on the CPU. Check the `-k on g 1 -sf kk` options and
that the build included `KOKKOS`.

## Step 4: Measure one node

Ten steps are too few to measure, because the start of a run is not typical. Run 1000 steps:

```bash
mpirun -np 1 $LMP -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 1000 -in in.lj | tee lj-1n.log
grep -E "^Loop time|^Performance" lj-1n.log
```

On the testbed:

```text
Loop time of 46.6628 on 1 procs for 1000 steps with 8192000 atoms
Performance: ... 21.430 timesteps/s, 175.557 Matom-step/s
```

The figure to compare is the last value on the `Performance` line: million atom-steps per second,
which is atoms times steps divided by the loop time. Higher is better, and it should grow with the
number of GPUs.

## Step 5: Run on four nodes

Change `-np 1` to `-np 4`. Nothing else changes:

```bash
mpirun -np 4 $LMP -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 1000 -in in.lj | tee lj-4n.log
grep -E "^Loop time|^Performance|processor grid" lj-4n.log
cat procmap.txt
```

On the testbed:

```text
  2 by 1 by 2 MPI processor grid
Loop time of 13.0859 on 4 procs for 1000 steps with 8192000 atoms
Performance: ... 76.418 timesteps/s, 626.017 Matom-step/s
```

and in `procmap.txt`, after the header:

```text
0 0 0: 1 1 1: spark-a
1 1 1: 1 1 2: spark-b
2 2 2: 2 1 1: spark-d
3 3 3: 2 1 2: spark-c
```

Each line gives a rank, its position in the processor grid, and the host name of the node it ran
on. Here spark-a to spark-d stand for the host names of node1 to node4. LAMMPS split the
box 2 x 1 x 2, so each rank exchanges halos with two neighbors. With the launch order node1, node2,
node4, node3 that the cluster configuration sets, both of those neighbors are cabled pairs:
node1 with node2 and node4, node3 with node2 and node4. No halo traffic crosses a diagonal.

The same is true when you launch from node2, node3 or node4, because the cluster places ranks from
its hostfile rather than starting on the launching node. On the testbed, launching from node2 without
that setting moved both diagonal pairs onto halo faces and cut the result by about a third, from 554 to
382 Matom-step/s in runs taken before the nodes were restarted.

## Step 6: Read the results

**Speedup and efficiency.** Four nodes gave 624 Matom-step/s against 175.5 on one node, a speedup of
3.55. Parallel efficiency is the speedup divided by the number of nodes: 3.55 / 4 = 89 percent. The
rest is time spent exchanging halos between the GPUs.

**Where the time goes.** At the end of the output, LAMMPS prints an `MPI task timing breakdown` table
with rows such as `Pair`, `Neigh`, `Comm` and `Modify`. On a GPU this table is misleading by default:
kernels run asynchronously, so the `Comm` row also absorbs time spent waiting for the GPU. The
four-node run above reports `Comm` at about 55 percent. For a real breakdown, run 100 steps with
synchronous kernel launches:

```bash
mpirun -np 4 -x CUDA_LAUNCH_BLOCKING=1 $LMP -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 100 -in in.lj | sed -n '/MPI task timing breakdown/,/^$/p'
```

This run is slower overall, so use it only for the breakdown. On the testbed, in seconds per 100
steps:

| Section | LJ, 1 node | LJ, 4 nodes | Tersoff, 1 node | Tersoff, 4 nodes |
|---|---|---|---|---|
| Pair | 1.968 | 0.501 | 3.818 | 0.958 |
| Neigh | 2.187 | 0.616 | 0.796 | 0.207 |
| Comm | 0.055 | 0.184 | 0.051 | 0.130 |
| Modify, Output and Other | 0.399 | 0.116 | 0.573 | 0.138 |
| Comm share of the loop | 1.2 % | 13.0 % | 1.0 % | 9.1 % |

Pair forces divide by 3.9 to 4.0 and neighbor lists by 3.5 to 3.8. Communication grows from about
1 percent to 9 to 13 percent of each step, which accounts for most of the gap between 3.55 and 4.

**Run-to-run variation.** Five repeats of each case on the testbed varied by only 0.01 to 0.35
percent, so a single 1000-step run is already a good estimate. For numbers you plan to publish, use
`bench.sh` from the toolkit. It does one warm-up run and five measured runs, samples every GPU's clock,
temperature and power once per second, and writes a summary:

```bash
~/spark-hpc/apps/lammps/bench.sh lj 4
```

On the testbed the GPUs did not throttle: the lowest clock sample was 4 percent under the mean, and the
peak temperature was 75 C.

## Step 7: Compare the communication options

LAMMPS can move halo data in three ways. Each case is one option change on the Step 5 command:

| `-pk kokkos` options | What happens | LJ, 4 nodes | Tersoff, 4 nodes |
|---|---|---|---|
| `comm device gpu/aware on` | Pack halos on the GPU and pass GPU buffers to MPI | 624 | 591 |
| `comm host gpu/aware off` | Pack halos on the CPU and pass host buffers to MPI | 414 | 382 |
| `comm device gpu/aware off` | Pack on the GPU, copy to the host, then pass host buffers to MPI | 318 | 294 |

DGX Spark has no GPUDirect RDMA, so MPI stages GPU buffers through host memory internally. Even so,
letting MPI do that was 1.5 times faster than packing on the CPU and 2.0 times faster than the third
option. An Nsight Systems trace shows why: over 100 steps, UCX copied about 2.4 GB each way between
GPU and host memory in about 1500 copies, which took about 43 ms in each direction per rank. Keep
`comm device gpu/aware on` unless MPI reports errors with GPU buffers, and then try the other two rows
in order.

### Tersoff

The Tersoff potential for silicon is a many-body potential with two communication phases per step,
one for coordinates and one for forces, so it stresses the network more than Lennard-Jones. Its
input is `in.tersoff` in the toolkit, a subset of the runs in the LAMMPS example
`examples/tersoff/in.tersoff`. It needs the potential file from the LAMMPS source:

```bash
mkdir -p /srv/hpc-shared/$USER/tersoff && cd /srv/hpc-shared/$USER/tersoff
{ echo "processors * * * file procmap.txt"; cat ~/spark-hpc/apps/lammps/in.tersoff; } > in.tersoff
cp /srv/hpc-shared/lammps/src/potentials/Si.tersoff .
mpirun -np 4 $LMP -k on g 1 -sf kk \
  -pk kokkos neigh half newton on comm device binsize 4.2 gpu/aware on \
  -var x 8 -var y 4 -var z 4 -var iterations 1000 -in in.tersoff | grep -E "^Loop time|^Performance"
```

The box of 8 x 4 x 4 also holds about 8.2 million atoms, and LAMMPS again chooses a 2 x 1 x 2 grid.
On the testbed it reached 165 Matom-step/s on one node and 591 on four, a speedup of 3.58.

### The same runs with one command

`run.sh` in the toolkit does Steps 2 to 7 in one call, saves the input, output, rank map and versions
in a new directory under `/srv/hpc-shared/results/`, and prints the result:

```bash
~/spark-hpc/apps/lammps/run.sh lj 1
~/spark-hpc/apps/lammps/run.sh lj 4
GPU_AWARE=off COMM=host ~/spark-hpc/apps/lammps/run.sh lj 4
~/spark-hpc/apps/lammps/run.sh tersoff 4
COLL=off ~/spark-hpc/apps/lammps/run.sh lj 4
```

`COLL=off` runs without UCC and uses the tuned Open MPI collectives. `COLL=basic` keeps UCC and
skips its hierarchical layer, which suits one rank per node. Leave `COLL` unset for the installed
default. On the testbed all three gave the same LAMMPS throughput within one percent.

## Step 8: Scaling experiments

**Strong scaling** keeps the problem size fixed and adds nodes. Two nodes use node1 and node2, a cabled
pair:

```bash
for n in 1 2 4; do ~/spark-hpc/apps/lammps/run.sh lj $n; done
```

Perfect strong scaling doubles the result with each doubling of nodes. On the testbed, with 8.2 million
atoms:

| Nodes | Lennard-Jones | Speedup | Tersoff | Speedup |
|---|---|---|---|---|
| 1 | 175.5 | 1.00 | 165.0 | 1.00 |
| 2 | 333.1 | 1.90 | 317.8 | 1.93 |
| 4 | 624.0 | 3.55 | 591.3 | 3.58 |

**Weak scaling** grows the problem with the number of nodes, so each GPU keeps the same number of
atoms. This has not been run on the testbed yet. Doubling `x` doubles the atoms:

```bash
SIZE="8 4 8"  ~/spark-hpc/apps/lammps/run.sh lj 1
SIZE="16 4 8" ~/spark-hpc/apps/lammps/run.sh lj 2
SIZE="16 4 16" ~/spark-hpc/apps/lammps/run.sh lj 4
```

Perfect weak scaling keeps the loop time constant and multiplies the result by the number of nodes.
The largest case has about 33 million atoms, which fits easily in the 128 GB each Spark shares between
its CPU and GPU.

Check `procmap.txt` for every run. A grid that places a diagonal pair on a halo face, such as a
4 x 1 x 1 slab in launch order, makes the diagonal TCP path part of every step.

## Step 9: Profile with Nsight Systems

Nsight Systems records a timeline of GPU kernels, memory copies and MPI calls. The toolkit's
`nsys-rank` wrapper, installed in `/srv/hpc-shared/ring/bin`, starts it for the ranks you choose and
runs the others unchanged. `PROFILING.md` in this folder is the full guide. Profile 100 steps, not
1000, to keep the reports small:

```bash
cd /srv/hpc-shared/$USER/lj
mpirun -np 4 -x NSYS_RANK=all nsys-rank $LMP -k on g 1 -sf kk \
  -pk kokkos neigh full newton off comm device binsize 2.8 gpu/aware on \
  -var x 8 -var y 4 -var z 8 -var iterations 100 -in in.lj
```

This traces CUDA and MPI on every rank and writes one report per rank, `nsys-rank0.nsys-rep` to
`nsys-rank3.nsys-rep`. Without `-x NSYS_RANK=all` the wrapper profiles rank 0 alone and traces CUDA
only, because MPI tracing must be on for every rank or for none. With `run.sh`, set
`LMP_WRAP=nsys-rank` and `MPIRUN_EXTRA="-x NSYS_RANK=all"`.

Open the reports in the Nsight Systems GUI on your computer, or print summaries on the node:

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,mpi_event_sum nsys-rank0.nsys-rep
```

The summaries cover the whole process, including setup, so `MPI_Init` and the first neighbor-list build
can dominate a short run. Use the timeline to look at the steps themselves. CPU sampling is off because
DGX OS does not allow it for ordinary users.

On the testbed, GPU kernel time on rank 0 fell from 5486 ms on one node to 1362 ms on four, a ratio of
4.03, and the four ranks were within 3 percent of each other.

## Using your own input

- Add `-k on g 1 -sf kk` to run every style that has a Kokkos version on the GPU. Styles with a
  Kokkos version are marked `kk` in the LAMMPS documentation. Others run on the CPU, which is much
  slower.
- Start from the `-pk kokkos` options above. `neigh full newton off` suits simple pair potentials
  like Lennard-Jones, and `neigh half newton on` suits many-body potentials like Tersoff.
- Use one rank per node. Each Spark has one GPU, and more ranks would share it.
- Add packages your input needs by adding `-D PKG_NAME=yes` to `build.sh` and rebuilding. Only
  Lennard-Jones, Tersoff and EAM have been tested here. For SNAP potentials the package is `ML-SNAP`.
- Keep the box shape in mind. LAMMPS picks the processor grid from the box dimensions. Add
  `processors 2 1 2` or `processors 2 2 1` to your input to choose a 2 x 2 grid yourself.

## Troubleshooting

| Symptom | What to try |
|---|---|
| No `KOKKOS mode ... is enabled` line | Check `-k on g 1 -sf kk`, and that `lmp -h` lists `KOKKOS`. |
| `ERROR: Unrecognized ... style` | The input needs a package the build does not include. Add it to `build.sh` and rebuild. |
| `Cannot open file Si.tersoff` | Copy the potential file into the run directory, as in Step 7. |
| The four-node run hangs or aborts with `UD endpoint ... unhandled timeout error` | The ring MPI settings are missing. Run `spark-hpc env verify` on node1. |
| Four nodes are much less than three and a half times one node | Run `spark-hpc validate`. If neighbor pairs reach only about 3 GB/s, restart all four nodes with the cables attached. Then check `procmap.txt` for the grid and nodes, and compare a synchronous timing breakdown as in Step 6. |
| MPI errors that mention CUDA or GPU memory | Try `gpu/aware off`, then `comm host gpu/aware off`, as in Step 7. |

## Results on the testbed

Measured on 2026-11-12 after every node was restarted with its cables attached. Mean of five runs of
1000 steps after one warm-up run, 8.2 million atoms, mixed precision, HPC SDK 26.9 with HPC-X 2.50,
LAMMPS `stable_30Sep2026_update1`, million atom-steps per second.

| Case | Lennard-Jones | Tersoff |
|---|---|---|
| 1 node | 175.5 | 165.0 |
| 2 nodes | 333.1 | 317.8 |
| 4 nodes, `comm device gpu/aware on` | 624.0 | 591.3 |
| 4 nodes, `comm host gpu/aware off` | 413.8 | 381.7 |
| 4 nodes, `comm device gpu/aware off` | 318.1 | 293.5 |
