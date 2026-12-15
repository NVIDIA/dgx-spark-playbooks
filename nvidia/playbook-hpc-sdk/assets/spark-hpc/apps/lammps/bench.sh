#!/usr/bin/env bash
# bench.sh: measure one LAMMPS case with a warm-up run and several repeats, sampling every GPU in use.
#
# Usage: bench.sh lj|tersoff NODES [STEPS=1000] [REPEATS=5]
# Env:   GPU_AWARE, COMM, COLL, SIZE, LMP, SRC as for run.sh
#        BENCH_ROOT  output root (default $RING_SHARED/results/bench-<date>)
#
# Output: one directory per case with run-0 (warm-up, not counted), run-1 to run-N, gpu-<node>.csv
# (one nvidia-smi sample per second: utilization, SM clock, temperature, power) and summary.txt.
# On the testbed the spread between repeats was 0.01 to 0.35 percent.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
bench=${1:?usage: bench.sh lj|tersoff NODES [STEPS] [REPEATS]}
nodes=${2:?usage: bench.sh lj|tersoff NODES [STEPS] [REPEATS]}
steps=${3:-1000}
repeats=${4:-5}
[[ "${nodes}" =~ ^(1|2|4)$ && "${repeats}" =~ ^[0-9]{1,6}$ ]] || { echo "Invalid nodes or repeats" >&2; exit 2; }
((repeats >= 1)) || { echo "repeats must be at least 1" >&2; exit 2; }
shared=${RING_SHARED:-/srv/hpc-shared}
label="${bench}-${nodes}n-${COMM:-device}-aware-${GPU_AWARE:-on}${COLL:+-coll-${COLL}}"
root=${BENCH_ROOT:-${shared}/results/bench-$(date +%Y%m%d)}/${label}
mkdir -p "$(dirname "${root}")" && mkdir "${root}" || exit 1

# The first NODES entries of the ring hostfile are the nodes mpirun uses.
mapfile -t hosts < <(head -n "${nodes}" "${RING_HOSTFILE:-${shared}/ring/hostfile}")
[[ ${#hosts[@]} -eq ${nodes} ]] || { echo "Incomplete hostfile" >&2; exit 1; }
samplers=()
for h in "${hosts[@]}"; do
    (
        while true; do
            ssh -o BatchMode=yes -o ConnectTimeout=10 "${h}" "timeout 10 nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,temperature.gpu,power.draw \
                --format=csv,noheader,nounits" >> "${root}/gpu-${h}.csv" 2>> "${root}/gpu-${h}.err" || {
                touch "${root}/gpu-${h}.failed"; exit 1;
            }
            sleep 1
        done
    ) &
    samplers+=("$!")
done
cleanup() {
    if ((${#samplers[@]})); then
        kill "${samplers[@]}" 2>/dev/null || true
        wait "${samplers[@]}" 2>/dev/null || true
        samplers=()
    fi
}
trap cleanup EXIT

foms=()
for r in $(seq 0 "${repeats}"); do
    if ! OUT="${root}/run-${r}" "${HERE}/run.sh" "${bench}" "${nodes}" "${steps}" > "${root}/run-${r}.txt" 2>&1; then
        echo "FAIL: run ${r}, see ${root}/run-${r}.txt"
        exit 1
    fi
    fom=$(grep -o '[0-9.]* Matom-step/s' "${root}/run-${r}/stdout.txt" | tail -1 | cut -d' ' -f1)
    [[ -n "${fom}" ]] || { echo "FAIL: no Matom-step/s in ${root}/run-${r}/stdout.txt" >&2; exit 1; }
    echo "run ${r}$( ((r == 0)) && echo ' (warm-up)'): ${fom} Matom-step/s"
    ((r > 0)) && foms+=("${fom}")
done

for h in "${hosts[@]}"; do
    if [[ -f "${root}/gpu-${h}.failed" ]] || ! awk -F', *' '
        NF == 5 && $2 ~ /^[0-9.]+$/ && $3 ~ /^[0-9.]+$/ && $4 ~ /^[0-9.]+$/ && $5 ~ /^[0-9.]+$/ {valid++}
        END {exit !valid}' "${root}/gpu-${h}.csv"; then
        echo "FAIL: GPU sampling incomplete for ${h}; see ${root}/gpu-${h}.err" >&2
        exit 1
    fi
done
cleanup

{
    echo "case: ${label}, ${steps} steps, ${repeats} repeats after one warm-up"
    printf '%s\n' "${foms[@]}" | awk 'NR == 1 {lo = $1; hi = $1} {s += $1; q += $1 * $1; n++
            if ($1 < lo) lo = $1; if ($1 > hi) hi = $1}
        END {m = s / n; sd = (n > 1) ? sqrt((q - n * m * m) / (n - 1)) : 0
             printf "Matom-step/s: mean %.2f, sd %.2f (%.2f %%), min %.2f, max %.2f\n", m, sd, 100 * sd / m, lo, hi}'
    for h in "${hosts[@]}"; do
        awk -F', *' -v h="${h}" '$2 >= 90 {n++; c += $3; if (min == "" || $3 < min) min = $3; if ($4 > t) t = $4}
            END {if (n) printf "%s: busy samples %d, mean SM clock %.0f MHz, lowest %d MHz, peak %d C\n", h, n, c / n, min, t}' \
            "${root}/gpu-${h}.csv"
    done
} | tee "${root}/summary.txt"
