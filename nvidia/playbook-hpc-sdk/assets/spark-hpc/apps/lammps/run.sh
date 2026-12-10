#!/usr/bin/env bash
# run.sh: run a LAMMPS benchmark on 1, 2 or 4 Sparks, one GPU rank per node.
#
# Usage: run.sh lj|tersoff [NODES=4] [STEPS=1000]
# Env:   LMP        LAMMPS binary (default from build.sh)
#        SRC        LAMMPS source tree, for bench/in.lj and potentials/Si.tersoff
#        GPU_AWARE  on (default) or off: pass GPU buffers to MPI, or copy them to the host first
#        COMM       device (default) or host: where LAMMPS packs its halo buffers
#        SIZE       box replication "x y z" (default 8 4 8 for lj, 8 4 4 for tersoff: about 8.2 M atoms)
#        COLL       unset (default): UCC collectives with the ring tuning, as installed.
#                   off: no UCC, tuned Open MPI collectives. basic: UCC without the hierarchical
#                   layer, for one rank per node. Use it to compare runs with and without UCC.
#        OUT        result directory (default $RING_SHARED/results/<time>-<bench>-<nodes>n)
#        MPIRUN_EXTRA  extra mpirun options, for example "-x CUDA_LAUNCH_BLOCKING=1"
#        LMP_WRAP   command placed before lmp, for example "nsys-rank" to profile with Nsight Systems
#
# mpirun needs no options: the ring settings, UCC and the launch order node1, node2, node4, node3 come
# from the HPC-X configuration that spark-hpc env apply wrote. With 4 ranks LAMMPS picks a 2 x 1 x 2
# grid for both inputs, and every pair of face neighbors is a cabled pair.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
. "${RING_SHARED:-/srv/hpc-shared}/ring/ring-env.sh"
bench=${1:?usage: run.sh lj|tersoff [NODES] [STEPS]}
nodes=${2:-4}
steps=${3:-1000}
LMP=${LMP:-${RING_SHARED}/lammps/kokkos-mixed/bin/lmp}
SRC=${SRC:-${RING_SHARED}/lammps/src}
GPU_AWARE=${GPU_AWARE:-on}
COMM=${COMM:-device}

run=${OUT:-${RING_SHARED}/results/$(date +%Y%m%d-%H%M%S)-${bench}-${nodes}n}
mkdir -p "$(dirname "${run}")"
mkdir "${run}" || { echo "Result directory already exists or cannot be created: ${run}" >&2; exit 1; }
cd "${run}"
case "${bench}" in
lj)
    read -r x y z <<<"${SIZE:-8 4 8}"
    # bench/in.lj ends in a fixed "run 100": make the step count a variable and record the rank map
    grep -q '^run[[:space:]]\+100$' "${SRC}/bench/in.lj" || { echo "unexpected ${SRC}/bench/in.lj: no 'run 100' line" >&2; exit 2; }
    { echo "processors * * * file procmap.txt"; sed 's/^run[[:space:]]\+100$/run ${iterations}/' "${SRC}/bench/in.lj"; } > in.lj
    pk="neigh full newton off comm ${COMM} binsize 2.8 gpu/aware ${GPU_AWARE}"
    ;;
tersoff)
    read -r x y z <<<"${SIZE:-8 4 4}"
    cp "${SRC}/potentials/Si.tersoff" .
    { echo "processors * * * file procmap.txt"; cat "${HERE}/in.tersoff"; } > in.tersoff
    pk="neigh half newton on comm ${COMM} binsize 4.2 gpu/aware ${GPU_AWARE}"
    ;;
*) echo "unknown benchmark ${bench}" >&2; exit 2 ;;
esac

case "${COLL:-}" in
"") coll=() ;;
off) coll=(--mca coll "^hcoll,ucc") ;;
basic) coll=(--mca coll_ucc_cls basic) ;;
*) echo "COLL must be unset, off or basic" >&2; exit 2 ;;
esac

# shellcheck disable=SC2206,SC2086
cmd=(mpirun -np "${nodes}" "${coll[@]}" ${MPIRUN_EXTRA:-} ${LMP_WRAP:-} "${LMP}" -k on g 1 -sf kk -pk kokkos ${pk}
    -var x "${x}" -var y "${y}" -var z "${z}" -var iterations "${steps}" -in "in.${bench}" -log log.lammps)
{
    echo "date: $(date -u +%FT%TZ)"; echo "launched from: $(hostname)"; echo "ranks: ${nodes}"
    echo "lammps: $(git -C "${SRC}" describe --tags --always 2>/dev/null) ${LMP}"
    echo "mpi: $(mpirun --version | head -1), UCX $(ucx_info -v | grep -m1 -o '[0-9]\+\.[0-9]\+\.[0-9]\+')"
    echo "collectives: ${COLL:-ucc}"
    echo "command: ${cmd[*]}"
} > metadata.txt
"${cmd[@]}" > stdout.txt 2>&1 || { tail -30 stdout.txt; echo "FAIL: see ${run}/stdout.txt"; exit 1; }
grep -E "^Loop time|^Performance:|MPI processor grid" stdout.txt
[[ -f procmap.txt ]] && grep -v '^#' procmap.txt
echo "Result: $(grep -o '[0-9.]* Matom-step/s' stdout.txt | tail -1), in ${run}"
