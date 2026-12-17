#!/usr/bin/env bash
# Shared environment setup for A6000 server (tindd@10.161.52.130)
set -euo pipefail

export BASE_ROOT="${BASE_ROOT:-/media/RAID5Array/backup_home/tindd4/Alo_SimGCD}"
export OUT_ROOT="${OUT_ROOT:-${BASE_ROOT}/sowf_a6000_outputs}"
export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Activate server virtualenv if available
if [[ -f "${BASE_ROOT}/venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${BASE_ROOT}/venv/bin/activate"
fi

# Dataset roots (all overridable via env vars)
export SIMGCD_IMAGENET_ROOT="${SIMGCD_IMAGENET_ROOT:-${BASE_ROOT}/imagenet100}"
export SIMGCD_CIFAR100_ROOT="${SIMGCD_CIFAR100_ROOT:-${BASE_ROOT}/cifar100}"
# CUB expects PARENT directory of CUB_200_2011/
export SIMGCD_CUB_ROOT="${SIMGCD_CUB_ROOT:-${BASE_ROOT}}"

# Stanford Cars
if [[ -z "${SIMGCD_SCARS_ROOT:-}" ]]; then
    if [[ -d "${BASE_ROOT}/car/devkit" || -f "${BASE_ROOT}/car/anno_train.csv" ]]; then
        export SIMGCD_SCARS_ROOT="${BASE_ROOT}/car"
    elif [[ -d "${BASE_ROOT}/car/car" ]]; then
        export SIMGCD_SCARS_ROOT="${BASE_ROOT}/car/car"
    else
        export SIMGCD_SCARS_ROOT="${BASE_ROOT}/car"
    fi
fi

# FGVC-Aircraft (expects root/data/images)
if [[ -z "${SIMGCD_AIRCRAFT_ROOT:-}" ]]; then
    if [[ -d "${BASE_ROOT}/fgvc_aircraft/data/images" ]]; then
        export SIMGCD_AIRCRAFT_ROOT="${BASE_ROOT}/fgvc_aircraft"
    elif [[ -d "${BASE_ROOT}/fgvc_aircraft/fgvc-aircraft-2013b/data/images" ]]; then
        export SIMGCD_AIRCRAFT_ROOT="${BASE_ROOT}/fgvc_aircraft/fgvc-aircraft-2013b"
    else
        export SIMGCD_AIRCRAFT_ROOT="${BASE_ROOT}/fgvc_aircraft"
    fi
fi

# Herbarium-19: check DONE: path in herb_logs/download_herb19.log first
if [[ -z "${SIMGCD_HERBARIUM_ROOT:-}" ]]; then
    HERB_LOG="${BASE_ROOT}/herb_logs/download_herb19.log"
    HERB_DETECTED=""
    if [[ -f "${HERB_LOG}" ]]; then
        HERB_DETECTED="$(grep -E 'DONE:' "${HERB_LOG}" | tail -n 1 | sed -E 's/.*DONE:[[:space:]]*//' | tr -d '\r')"
    fi
    if [[ -n "${HERB_DETECTED}" && -d "${HERB_DETECTED}" ]]; then
        export SIMGCD_HERBARIUM_ROOT="${HERB_DETECTED}"
    else
        export SIMGCD_HERBARIUM_ROOT="${BASE_ROOT}/herbarium19"
    fi
fi

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

mkdir -p "${OUT_ROOT}/logs"

echo "[ENV] REPO_ROOT=${REPO_ROOT}"
echo "[ENV] OUT_ROOT=${OUT_ROOT}"
echo "[ENV] PYTHON=$(which python)"
echo "[ENV] IMAGENET=${SIMGCD_IMAGENET_ROOT}"
echo "[ENV] CIFAR100=${SIMGCD_CIFAR100_ROOT}"
echo "[ENV] HERBARIUM=${SIMGCD_HERBARIUM_ROOT}"
echo "[ENV] SCARS=${SIMGCD_SCARS_ROOT}"
echo "[ENV] AIRCRAFT=${SIMGCD_AIRCRAFT_ROOT}"
