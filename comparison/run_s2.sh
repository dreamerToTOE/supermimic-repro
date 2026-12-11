#!/usr/bin/env bash
# Execute one eligible S2 job serially on the assigned R1 instance.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

walk="$PWD/data/npz/walk1_subject1.npz"
motion="$walk,$PWD/data/npz/run1_subject5.npz,$PWD/data/npz/sprint1_subject2.npz"
printf '%s\n' \
    "45585f94e0a47bc8ccb996c3a2fa0b6cbed8c4c503d023cb6247b10107aea242  $walk" \
    "c7d4fb078b129cbdbc05198c9dcafde4df02df1a02612e1289583a77884850a1  $PWD/data/npz/run1_subject5.npz" \
    "abb4f589315409c18d669057440537a7d294aaff28dcb20f9a0cadae66ae1b4a  $PWD/data/npz/sprint1_subject2.npz" |
    sha256sum -c -

export SUPER_MIMIC_GPU="${SUPER_MIMIC_GPU:-0}"
export R1_LIMIT_SECONDS=3600
args=(--num-envs 256 --env.seed 0 --motion-file "$motion")
method="${1:?Usage: bash comparison/run_s2.sh A|B|C|D-pool|D-PPO|D-BPTT|M [output name]}"
name="${2:-r1-s2-${method,,}-seed0}"
case "$method" in
    A|B|C)
        iterations=40001
        if [[ "$method" == A ]]; then iterations=40000; fi
        export R0_STEADY_START=1000 R0_STEADY_WINDOW=400
        exec bash comparison/run.sh "$method" "$name" "${args[@]}" \
            --runner.max-iterations "$iterations" --runner.save-interval 8000 --runner.log-interval 20
        ;;
    D-pool|D-PPO|D-BPTT|M)
        : "${R1_WM_CHECKPOINT:?Set the pre-specified C endpoint, or its wall-cap checkpoint}"
        for file in actor.pt critic.pt world_model.pt effective-config.json; do
            test -s "$R1_WM_CHECKPOINT/$file"
        done
        ;;
    *)
        printf 'Unknown S2 method %s\n' "$method" >&2
        exit 2
        ;;
esac

export R1_START_POOL="${R1_START_POOL:-$PWD/runs/r1-s2-d-shared-seed0.pt}"
export R1_POOL_SEED=0 R1_POOL_STEPS=64
case "$method" in
    D-pool)
        exec bash comparison/run.sh "$method" "$name" "${args[@]}" --runner.sampling-mode uniform
        ;;
    D-PPO|D-BPTT)
        test -s "$R1_START_POOL" && test -s "$R1_START_POOL.json"
        exec bash comparison/run.sh "$method" "$name" "${args[@]}" \
            --runner.max-iterations 1000 --runner.save-interval 50
        ;;
    M)
        source scripts/environment.sh
        exec flock --nonblock --conflict-exit-code 75 --close "$R0_ROOT/runs/.r1-gpu.lock" \
            bash -euc '
                pids="$(nvidia-smi --id="${SUPER_MIMIC_GPU:-0}" --query-compute-apps=pid --format=csv,noheader,nounits)"
                if [[ -n "$pids" ]]; then exit 75; fi
                export CUDA_VISIBLE_DEVICES="$SUPER_MIMIC_GPU"
                exec "$@"
            ' r1-s2-m upstream/supermimic/.venv/bin/python -B comparison/benchmark_forward.py \
            --checkpoint "$R1_WM_CHECKPOINT" --motion-file "$motion" --out-dir "runs/$name"
        ;;
esac
