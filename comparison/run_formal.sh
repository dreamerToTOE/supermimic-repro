#!/usr/bin/env bash
# Launch one complete A/B/C component after the formal budget is frozen.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
method="${1:?Usage: bash comparison/run_formal.sh A|B|C SEED COMMON_OUTER_LIMIT [run-name]}"
seed="${2:?A formal run requires seed 0, 1 or 2.}"
outer="${3:?Supply the pre-registered common outer collection budget.}"
if [[ ! "$method" =~ ^[ABC]$ || ! "$seed" =~ ^[012]$ || ! "$outer" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' 'Invalid formal method, seed, or outer collection budget.' >&2
    exit 2
fi
if (( outer > 240000 || outer < 40000 || outer % 40000 != 0 )); then
    printf '%s\n' 'Formal budgets use the pre-registered 40,000-tick grid through 240,000.' >&2
    exit 2
fi
stage=s3
if [[ "$seed" != 0 ]]; then stage=s4; fi
name="${4:-r1-$stage-${method,,}-seed$seed}"
if [[ "$method" != A ]]; then outer=$((outer + 1)); fi
export R1_SAVE_WALL_SECONDS=1200 R1_LIMIT_SECONDS=7200
export R0_STEADY_START=1000 R0_STEADY_WINDOW=400
exec bash comparison/run.sh "$method" "$name" --env.seed "$seed" --num-envs 256 \
    --motion-file "$PWD/data/npz/*.npz" --runner.max-iterations "$outer" \
    --runner.save-interval 40000 --runner.log-interval 20
