# Profiling MPI programs with Nsight Systems

This guide covers what is specific to a four-node DGX Spark ring. It assumes the cluster was set up
with `spark-hpc` and that you have run a program as described in `GETTING-STARTED.md`. Everything here
was measured on the testbed with HPC SDK 26.9, HPC-X 2.50 and Nsight Systems 2025.3.

## 1. What you get

Nsight Systems records a timeline of GPU kernels, GPU memory copies and MPI calls for a process. On the
ring you profile through the `nsys-rank` wrapper, which `spark-hpc env apply` installs in
`/srv/hpc-shared/ring/bin`. The wrapper starts the profiler for the ranks you choose, on the node where
each of those ranks runs. It starts the other ranks unchanged.

## 2. Commands

| Goal | Command |
|---|---|
| GPU and MPI activity of every rank | `mpirun -np 4 -x NSYS_RANK=all nsys-rank ./app` |
| GPU activity of rank 0 | `mpirun -np 4 nsys-rank ./app` |
| GPU activity of another rank | `mpirun -np 4 -x NSYS_RANK=2 nsys-rank ./app` |
| Choose the report name | Add `-x NSYS_OUT=/srv/hpc-shared/$USER/run1` |
| Pass extra profiler options | Add `-x NSYS_ARGS="..."` |

With `NSYS_RANK=all` the wrapper writes one report per rank, `nsys-rank0.nsys-rep` to
`nsys-rank3.nsys-rep`, in the working directory. With one rank it writes `nsys-rank<N>.nsys-rep`.

Try it with the halo example:

```bash
cd /srv/hpc-shared/$USER/examples
mpirun -np 4 -x NSYS_RANK=all nsys-rank ./heat2d 4096 200
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,mpi_event_sum nsys-rank0.nsys-rep
```

Success: four `.nsys-rep` files, and three tables that list GPU kernels, memory copies and MPI calls.

## 3. Trace MPI on every rank or on none

This is the one rule that causes a hang when it is broken.

The MPI tracing part of Nsight Systems makes MPI calls of its own. On the testbed a profiled rank
issued an `MPI_Bcast` on a communicator that the program had just created with `MPI_Cart_create`. Ranks
that run without the profiler do not take part in that broadcast. The next collective of the program on
that communicator then fails on the other ranks and the job hangs with these messages:

```text
TL_UCP ERROR tag 1; dest 0; team_id 32771; errmsg Message truncated
UCC  ERROR failure in task 0x..., Unhandled error
TL_UCP ERROR failure in recv completion Message truncated
```

Measured with four ranks of `heat2d`:

| Ranks profiled | Trace | Result |
|---|---|---|
| None | None | 115 of 115 runs pass |
| All four | CUDA and MPI | 16 of 16 pass |
| One rank | CUDA and MPI | 0 of more than 35 pass |
| One rank | MPI only | 0 of 3 pass |
| One rank | CUDA only | 6 of 6 pass |

The wrapper follows the rule for you. With one rank it traces CUDA only. With `NSYS_RANK=all` it traces
CUDA and MPI. `NSYS_TRACE` overrides the choice. Do not set `NSYS_TRACE` to a value that includes `mpi`
unless `NSYS_RANK=all` is also set.

Whether a program is affected depends on what it does. LAMMPS ran correctly with MPI tracing on rank 0
alone, because it runs no collective on the communicator involved. Do not rely on that for other
programs. If you call `nsys` yourself, the same rule applies to `--trace=mpi`.

## 4. CPU sampling is not available

DGX OS sets `kernel.perf_event_paranoid` to 4, so an ordinary user cannot sample the CPU. If you ask for
sampling, the profiler prints two warnings and carries on without it:

```text
WARNING: CPU IP/backtrace sampling not supported, disabling.
WARNING: CPU context switch tracing not supported, disabling.
```

The wrapper passes `--sample=none --cpuctxsw=none`, so the warnings do not appear. The reports contain
GPU and MPI activity and no CPU call stacks. Changing the kernel setting needs root and has not been
tested.

## 5. Put the wrapper after the mpirun options

`nsys profile mpirun -np 4 ./app` profiles the launcher on the node where you typed the command. It does
not profile the ranks on the other nodes. Put `nsys-rank` after the `mpirun` options and before the
program, as in the table in section 2.

## 6. Keep profiled runs short, and run them in the shared folder

A few hundred steps are enough. Each rank writes its report from its own node, so the working directory
must be in the shared folder. Otherwise the reports of the other ranks land on their local disks.

Measured sizes and costs:

| Run | Report size per rank | Added wall time | Time-stepping loop |
|---|---|---|---|
| `heat2d 4096 200`, 4 ranks, rank 0 profiled | 0.4 MB | 1.0 s on 5.9 s | Not measured |
| `heat2d 4096 200`, 4 ranks, all profiled | 0.4 MB | 1.6 s on 5.9 s | Not measured |
| `heat2d 2048 200`, 8 ranks, all profiled | 2.3 to 3.2 MB | Not measured | Not measured |
| LAMMPS LJ, 8.19 M atoms, 100 steps, rank 0 profiled | 1.4 MB | 2.2 s on 7.1 s | 1.396 s against 1.398 s |
| LAMMPS LJ, 8.19 M atoms, 100 steps, all profiled | 1.4 to 1.6 MB | 2.6 s on 7.1 s | 1.404 s against 1.398 s |

The added time is start-up and report writing. The time-stepping loop was within 0.5 percent of the
run without the profiler.

## 7. Read the totals with start-up in mind

A report covers the whole process, including `MPI_Init` and `MPI_Finalize`. In a 200-step `heat2d` run
the MPI table of rank 0 showed `MPI_Init` at 2.9 s and `MPI_Finalize` at 0.7 s. Together they were 97
percent of the MPI time. Compare the calls inside the time-stepping loop, not the totals.

## 8. GPU buffers passed to MPI appear as memory copies

DGX Spark has no GPUDirect RDMA. When a program hands a GPU buffer to MPI, UCX copies it through host
memory. The memory table shows that as `CUDA memcpy Host-to-Device` and `Device-to-Host` rows. This is
expected. In the four-node LAMMPS runs these copies took about 43 ms in each direction per rank, over
the whole process.

## 9. Clean up after a run that was stopped

A profiled run that hangs, or that you stop with Ctrl-C or `timeout`, leaves `nsys` agent processes on
the node of each profiled rank. On the testbed 26 were found on node1 after a series of failed runs.
Inspect your processes on each node and identify only agents belonging to the stopped run:

```bash
for n in node1 node2 node3 node4; do
  echo "$n"
  ssh "$n" 'ps -u "$USER" -o pid,ppid,etime,args | grep "[n]sys"'
done
```

After verifying the process IDs and their ownership on the relevant node, terminate only those
confirmed leftover agents, for example `ssh node1 'kill PID'` with `PID` replaced by the verified ID.
Do not terminate profilers belonging to another run.

Also check for a stale launcher with `pgrep -x prterun` on the node you launched from.

## 10. Two copies of Nsight Systems are installed

| Copy | Version | Location |
|---|---|---|
| HPC SDK 26.9 | 2025.3.1 | Under `$NVHPC_ROOT/profilers` |
| DGX OS CUDA toolkit | 2025.3.2 | `/usr/local/cuda/bin/nsys` |

Which one the command `nsys` runs depends on the order of `PATH` in your shell. Ranks started by
`mpirun` used the HPC SDK copy. `nsys stats` from either copy read the reports. Open reports in a GUI of
the same version or a newer one.

## 11. Look at the results

On a node, print the tables:

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,mpi_event_sum nsys-rank0.nsys-rep
```

`cuda_gpu_kern_sum` lists GPU kernels by time. `cuda_gpu_mem_time_sum` lists memory copies.
`mpi_event_sum` lists MPI calls, and it is empty for a report taken with CUDA tracing only. The first
`nsys stats` call on a report writes a `.sqlite` file next to it.

For the timeline, copy the `.nsys-rep` files to your computer and open them in the Nsight Systems GUI.

## 12. When the profiler is the wrong tool

- **Time per phase inside LAMMPS:** GPU kernels run asynchronously, so the LAMMPS timing table charges
  GPU work to whichever phase waits for it. Run 100 steps with `-x CUDA_LAUNCH_BLOCKING=1` to get a
  correct table. That run is slower and is not a performance measurement.
- **Throughput numbers:** take them from runs without the profiler, with one warm-up and several
  repeats, as `apps/lammps/bench.sh` does.
- **Counters inside one GPU kernel:** that is Nsight Compute. Its command `ncu` is installed in
  `/usr/local/cuda/bin`. It has not been tried on this system.

## 13. When something goes wrong

| Symptom | Cause | What to do |
|---|---|---|
| The job hangs with `Message truncated` errors from `TL_UCP` and `UCC` | MPI tracing on some ranks only | Use `-x NSYS_RANK=all`, or trace CUDA only on a single rank |
| `option '--trace' cannot be specified more than once` | `--trace` was passed in `NSYS_ARGS` | Use `NSYS_TRACE` |
| Warnings about CPU sampling | DGX OS does not allow it for ordinary users | Nothing. Keep `--sample=none --cpuctxsw=none` |
| One report although `NSYS_RANK=all` was set | The variable did not reach the ranks | Pass it with `-x NSYS_RANK=all` on the `mpirun` line |
| Reports are missing for ranks on other nodes | The working directory is not in the shared folder | Run from `/srv/hpc-shared/$USER`, or set `NSYS_OUT` to a shared path |
| `mpi_event_sum` prints no MPI rows | The report was taken with CUDA tracing only | Profile with `-x NSYS_RANK=all` |
| Later runs misbehave after a stopped profile | Leftover `nsys` agents or a stale launcher | Clean up as in section 9 |

## 14. Not yet tested

- More than eight ranks under the profiler.
- Raising the kernel setting to allow CPU sampling.
- Nsight Compute.
- Profiler versions other than 2025.3.1 and 2025.3.2.
