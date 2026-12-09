#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
: "${1:?usage: sweep-point.sh num-envs [unique-run-name]}"
r0_envs="$1"
r0_name="${2:-r0-full-$r0_envs}"
r0_budget="${R0_STEADY_CONTROL_STEPS:-81920}"
if (( r0_envs < 1 || r0_budget % r0_envs != 0 )); then
  echo 'Choose a positive env count that divides R0_STEADY_CONTROL_STEPS.' >&2
  exit 2
fi
if [[ "$(find "$R0_ROOT/data/npz" -maxdepth 1 -name '*.npz' -type f | wc -l)" != 40 ]]; then
  echo 'The full dataset must contain 40 converted clips.' >&2
  exit 2
fi
export R0_STEADY_WINDOW="$((r0_budget / r0_envs))"
# Retain the 1,000-row-per-env replay capacity and two equal windows after filling it.
r0_capture_ready=$(((40960 + r0_envs - 1) / r0_envs + 21))
export R0_STEADY_START=1000
if (( r0_capture_ready > R0_STEADY_START )); then
  R0_STEADY_START="$r0_capture_ready"
fi
r0_last=$((R0_STEADY_START + 2 * R0_STEADY_WINDOW))
exec "$R0_ROOT/scripts/run-train.sh" "$r0_name" \
  --motion-file "$R0_ROOT/data/npz/*.npz" --num-envs "$r0_envs" \
  --runner.max-iterations "$((r0_last + 1))" --runner.log-interval 20 --runner.save-interval "$r0_last"
