#!/usr/bin/env bash
# One independent three-clip C source, capture, and matched D pair on the approved GPU.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
seed="${1:?Supply training seed 1 or 2}"
[[ "$seed" =~ ^[12]$ ]]
: "${R1_CUTOFF_UTC:?Supply the approved UTC stop time including a backup reserve}"
cutoff="$(date -u -d "$R1_CUTOFF_UTC" +%s)"
export SUPER_MIMIC_GPU=0 UV_OFFLINE=1 MUJOCO_GL=disable
export R1_LIMIT_SECONDS=3600 R1_POOL_SEED="$seed" R1_POOL_STEPS=64
unset R1_SAVE_WALL_SECONDS R1_DEVICE R0_DIAGNOSTIC R0_DIAGNOSTIC_EAGER_INDEX
prefix="r1-s4-d$seed"
source_run="$prefix-c-source-seed$seed"
export R1_START_POOL="$PWD/runs/$prefix-shared-seed$seed.pt"
for role in c-source d-pool d-ppo d-bptt; do test ! -e "runs/$prefix-$role-seed$seed"; done
test ! -e "$R1_START_POOL" && test ! -e "$R1_START_POOL.json" || exit 73
motion="$PWD/data/npz/walk1_subject1.npz,$PWD/data/npz/run1_subject5.npz,$PWD/data/npz/sprint1_subject2.npz"
common=(--num-envs 256 --env.seed "$seed" --motion-file "$motion")
sha256sum -c --strict <<'SUMS'
74eb49166d24907e831b35835cbf5e36c71d3ab0da96b8a98e4dadfae6b0b609  data-manifest.csv
45585f94e0a47bc8ccb996c3a2fa0b6cbed8c4c503d023cb6247b10107aea242  data/npz/walk1_subject1.npz
c7d4fb078b129cbdbc05198c9dcafde4df02df1a02612e1289583a77884850a1  data/npz/run1_subject5.npz
abb4f589315409c18d669057440537a7d294aaff28dcb20f9a0cadae66ae1b4a  data/npz/sprint1_subject2.npz
SUMS
check_remaining() {
    local workload="$1" required="$2" available seconds pids
    seconds=$((cutoff-$(date +%s)))
    available="$(df -B1 --output=avail . | tail -n 1)"
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
    printf '%s time_left_s=%s required_s=%s available_B=%s required_B=%s\n' \
        "$(date -u -Is)" "$seconds" "$((workload+6000))" "$available" "$required"
    [[ "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" = 'NVIDIA GeForce RTX 4090, 580.105.08' ]]
    [[ -z "$pids" ]] && (( seconds >= workload+6000 && available >= required )) || return 75
}
run_stage() {
    local method="$1" name="$2"
    shift 2
    printf '%s begin %s\n' "$(date -u -Is)" "$name"
    bash comparison/run.sh "$method" "$name" "${common[@]}" "$@"
    if [[ "$method" != D-pool ]]; then
        (cd "runs/$name" && sha256sum -c --strict checkpoint-sha256.txt)
    fi
    upstream/supermimic/.venv/bin/python -B comparison/check_frozen_source.py \
        "runs/$name" "$method" "$seed" "$motion"
    printf '%s complete %s\n' "$(date -u -Is)" "$name"
}
check_remaining 12000 5368709120
R0_STEADY_START=1000 R0_STEADY_WINDOW=400 run_stage C "$source_run" \
    --runner.max-iterations 40001 --runner.save-interval 8000 --runner.log-interval 20
R1_WM_CHECKPOINT="$(upstream/supermimic/.venv/bin/python -B comparison/check_frozen_source.py \
    "runs/$source_run" C "$seed" "$motion")"
export R1_WM_CHECKPOINT
check_remaining 8220 4400000000
run_stage D-pool "$prefix-d-pool-seed$seed" --runner.sampling-mode uniform
check_remaining 7800 4400000000
run_stage D-PPO "$prefix-d-ppo-seed$seed" --runner.max-iterations 1000 --runner.save-interval 50
check_remaining 3900 3250000000
run_stage D-BPTT "$prefix-d-bptt-seed$seed" --runner.max-iterations 1000 --runner.save-interval 50
