#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
: "${1:?usage: run-train.sh run-name [official train.py arguments]}"
r0_run_name="$1"
shift
export R0_RUN="$R0_ROOT/runs/$r0_run_name"
mkdir "$R0_RUN"
cd "$R0_RUN"
export WANDB_MODE=offline WANDB_DIR="$R0_RUN"
export CUDA_VISIBLE_DEVICES="${SUPER_MIMIC_GPU:-0}"
export PYTHONUNBUFFERED=1
nvidia-smi > gpu-before.txt
nvidia-smi --query-gpu=timestamp,index,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap --format=csv,nounits -lms 1000 > gpu-device.csv &
r0_gpu_pid=$!
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory --format=csv,nounits -lms 1000 > gpu-process.csv &
r0_process_pid=$!
trap 'kill "$r0_gpu_pid" "$r0_process_pid" 2>/dev/null || true' EXIT
printf '%q ' uv run --locked --project "$R0_ROOT/upstream/supermimic" python "$R0_ROOT/scripts/record_train.py" SuperMimic-GenCoord-G1 --device cuda:0 --env.seed 0 --runner.run-name "$r0_run_name" "$@" > command.txt
printf '\n' >> command.txt
r0_status=0
/usr/bin/time -v -o wall.txt uv run --locked --project "$R0_ROOT/upstream/supermimic" python "$R0_ROOT/scripts/record_train.py" SuperMimic-GenCoord-G1 --device cuda:0 --env.seed 0 --runner.run-name "$r0_run_name" "$@" > train.log 2>&1 || r0_status=$?
nvidia-smi > gpu-after.txt
if [[ -d checkpoints ]]; then
  LC_ALL=C find checkpoints -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > checkpoint-sha256.txt
fi
exit "$r0_status"
