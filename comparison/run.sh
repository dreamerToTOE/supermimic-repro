#!/usr/bin/env bash
set -euo pipefail
usage() {
    cat <<'EOF'
Usage: bash comparison/run.sh A|B|C|D-pool|D-PPO|D-BPTT RUN [locked train.py arguments]

Supply --motion-file with absolute paths (or a quoted absolute glob) and --num-envs.
Training device defaults to CUDA. R1_DEVICE=cpu selects the locked local CPU environment.
Set R1_LIMIT_SECONDS to stop at a completed learner boundary.
For D, supply absolute R1_WM_CHECKPOINT and R1_START_POOL paths; D-pool creates the pool.
R1_POOL_SEED (default 0) controls shared start-index sampling; R1_POOL_STEPS
(default 16) sets the number of independent physical collection ticks for D-pool.
EOF
}
if [[ $# == 0 || "${1:-}" == --help ]]; then
    usage
    exit 0
fi
case "$1" in
    A|B|C|D-pool|D-PPO|D-BPTT) export R1_METHOD="$1" ;;
    *) usage >&2; exit 2 ;;
esac
: "${2:?Specify a unique run name}"
run="$2"
shift 2
if [[ ! "$run" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
    printf '%s\n' 'Run name must use letters, digits, hyphens, underscores, or periods.' >&2
    exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/environment.sh"
if [[ "${R1_DEVICE:-cuda}" == cuda ]]; then
    # The flock parent owns the lock. Samplers must not inherit its descriptor.
    exec flock --nonblock --conflict-exit-code 75 --close "$R0_ROOT/runs/.r1-gpu.lock" +        bash -euc '
            pids="$(nvidia-smi --id="${SUPER_MIMIC_GPU:-0}" --query-compute-apps=pid --format=csv,noheader,nounits)"
            if [[ -n "$pids" ]]; then
                printf "%s\n" "GPU reports existing compute processes. The run did not start." >&2
                exit 75
            fi
            exec "$@"
        ' r1-gpu "$R0_ROOT/scripts/run-train.sh" "$run" "$@"
fi
if [[ "${R1_DEVICE}" != cpu ]]; then
    printf '%s\n' 'R1_DEVICE must be cuda or cpu.' >&2
    exit 2
fi

export R0_RUN="$R0_ROOT/runs/$run" CUDA_VISIBLE_DEVICES= WANDB_MODE=offline PYTHONUNBUFFERED=1
export WANDB_DIR="$R0_RUN"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir "$R0_RUN"
cd "$R0_RUN"
command=(
    "$R0_ROOT/upstream/supermimic/.venv/bin/python" "$R0_ROOT/scripts/record_train.py"
    SuperMimic-GenCoord-G1 --env.seed 0 --runner.run-name "$run" "$@" --device cpu
)
printf '%q ' "${command[@]}" > command.txt
printf '\n' >> command.txt
result=0
/usr/bin/time -v -o wall.txt "${command[@]}" > train.log 2>&1 || result=$?
if [[ -d checkpoints ]]; then
    LC_ALL=C find checkpoints -name '*.partial' -prune -o -type f -print0 |
        LC_ALL=C sort -z | xargs -r -0 sha256sum > checkpoint-sha256.txt
fi
exit "$result"
