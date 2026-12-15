#!/usr/bin/env bash
# build.sh: build LAMMPS with the KOKKOS package for the GB10 GPU, in mixed precision, against the
# HPC SDK MPI. Took 6 min 19 s on one Spark with 16 jobs, plus the time to clone the source.
#
# Usage: build.sh [SRC_DIR] [INSTALL_DIR]
# Env:   LAMMPS_TAG (default stable_30Sep2026_update1), BUILD_JOBS (default 16), KOKKOS_PREC (mixed)
#
# Validated on 2026-11-12 with HPC SDK 26.9, HPC-X 2.50, GCC 13.3.0 and Kokkos 5.2.1.
set -eo pipefail
# shellcheck disable=SC1091
. "${RING_SHARED:-/srv/hpc-shared}/ring/ring-env.sh"
SRC=${1:-${RING_SHARED}/lammps/src}
INSTALL=${2:-${RING_SHARED}/lammps/kokkos-${KOKKOS_PREC:-mixed}}
BUILD=${BUILD_DIR:-${INSTALL}-build}
TAG=${LAMMPS_TAG:-stable_30Sep2026_update1}

# LAMMPS builds its CUDA code with nvcc_wrapper around the system g++, so the MPI wrappers use GCC too.
export OMPI_CC=gcc OMPI_CXX=g++
export PATH=/usr/local/cuda/bin:${PATH}

if [[ ! -d "${SRC}" ]]; then
    git clone --depth 1 --branch "${TAG}" https://github.com/lammps/lammps "${SRC}"
fi
# Kokkos_ARCH_BLACKWELL121 needs the September 30, 2026 release or later. Older releases fail here.
# PKG_MANYBODY covers Tersoff and EAM. Only LJ, Tersoff and EAM were tested. Add other packages with
# -D PKG_NAME=yes, for example -D PKG_ML-SNAP=yes for SNAP potentials.
cmake -S "${SRC}/cmake" -B "${BUILD}" \
    -D CMAKE_INSTALL_PREFIX="${INSTALL}" \
    -D CMAKE_BUILD_TYPE=Release \
    -D BUILD_MPI=yes \
    -D BUILD_OPENMP=no \
    -D BUILD_SHARED_LIBS=OFF \
    -D PKG_KOKKOS=yes \
    -D PKG_MANYBODY=yes \
    -D Kokkos_ENABLE_CUDA=yes \
    -D Kokkos_ENABLE_SERIAL=yes \
    -D Kokkos_ARCH_BLACKWELL121=ON \
    -D KOKKOS_PREC="${KOKKOS_PREC:-mixed}" \
    -D CMAKE_NO_SYSTEM_FROM_IMPORTED=ON \
    -D CMAKE_CXX_COMPILER="${SRC}/lib/kokkos/bin/nvcc_wrapper" \
    -D MPI_C_COMPILER="$(command -v mpicc)" \
    -D MPI_CXX_COMPILER="$(command -v mpicxx)"
cmake --build "${BUILD}" -j "${BUILD_JOBS:-16}" --target install
# lmp -h prints a blank line after "Installed packages:", then the package names. Read all of the
# output, so that lmp does not get SIGPIPE under pipefail.
pkgs=$("${INSTALL}/bin/lmp" -h | awk '/^Installed packages/ {f = 1; next} f && NF {print; n++; next} f && n {f = 0}')
echo "Installed packages:" ${pkgs}
for p in KOKKOS MANYBODY; do
    grep -qw "${p}" <<<"${pkgs}" || { echo "FAIL: package ${p} missing in ${INSTALL}/bin/lmp" >&2; exit 1; }
done
echo "PASS: ${INSTALL}/bin/lmp"
