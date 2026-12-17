#!/usr/bin/env bash
# Master 3-GPU parallel launcher for A6000 server (GPU 0, GPU 1, GPU 2)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

echo "=== GPU Status Before Launch ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

LOG0="${OUT_ROOT}/logs/gpu0_aircraft_200ep.log"
LOG1="${OUT_ROOT}/logs/gpu1_in100_killtest.log"
LOG2="${OUT_ROOT}/logs/gpu2_herb_cifar_cars.log"

nohup bash "${SCRIPT_DIR}/run_gpu0_aircraft_200ep.sh" > "${LOG0}" 2>&1 &
PID0=$!
nohup bash "${SCRIPT_DIR}/run_gpu1_in100_killtest.sh" > "${LOG1}" 2>&1 &
PID1=$!
nohup bash "${SCRIPT_DIR}/run_gpu2_herb_cifar_cars.sh" > "${LOG2}" 2>&1 &
PID2=$!

echo ""
echo "Launched 3 parallel A6000 workers:"
echo "  GPU 0 (Aircraft 200ep, 2 seeds):   PID=${PID0} | log=${LOG0}"
echo "  GPU 1 (IN100 Kill-Test + 200ep):   PID=${PID1} | log=${LOG1}"
echo "  GPU 2 (Herb19/CIFAR100 + Cars200): PID=${PID2} | log=${LOG2}"
echo ""
echo "Monitor live:"
echo "  tail -f ${LOG0} ${LOG1} ${LOG2}"
echo "Check summary table anytime:"
echo "  source ${BASE_ROOT}/venv/bin/activate && python ${SCRIPT_DIR}/summarize_a6000.py"
