#!/usr/bin/env bash
set -euo pipefail

# Run on the assigned RTX 4090 from the repro root after installing the locked environment.
if (($# != 3)); then
    printf 'Usage: bash %s OUTPUT_DIR ACTOR_PT EFFECTIVE_CONFIG\n' "$0" >&2
    exit 2
fi
out="$(realpath -m -- "$1")"
actor="$(realpath -- "$2")"
runner_cfg="$(realpath -- "$3")"
test -f data/npz/run1_subject5.npz
test ! -e "$out"
mkdir -p "$out"

source scripts/environment.sh
python="$PWD/upstream/supermimic/.venv/bin/python"
motion="$PWD/data/npz/run1_subject5.npz"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
TIMEFORMAT='wall_seconds=%3R'

date -u '+start_utc=%Y-%m-%dT%H:%M:%SZ'
nvidia-smi --query-gpu=name,utilization.gpu,memory.free --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader \
    | tee "$out/compute-before.log"
if test -s "$out/compute-before.log"; then
    printf 'Visible GPU compute work exists; probes skipped.\n' >&2
    exit 3
fi

probe() {
    local stage="$1"
    shift
    date -u "+$stage begin %Y-%m-%dT%H:%M:%SZ"
    { time "$@"; } 2>&1 | tee "$out/$stage.log"
    date -u "+$stage end %Y-%m-%dT%H:%M:%SZ"
}

probe imports "$python" scripts/probe.py imports
probe torch "$python" scripts/probe.py torch
probe bf16 "$python" - <<'PY'
import torch

assert torch.cuda.is_bf16_supported()
x = torch.ones((128, 128), device="cuda:0", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
assert y.dtype == torch.bfloat16 and (y == 128).all().item()
print(f"CUDA BF16 matmul passed, runtime {torch.version.cuda}")
PY
for stage in warp inductor graph; do
    probe "$stage" "$python" scripts/probe.py "$stage"
done
probe g1 "$python" scripts/probe.py g1 "$motion"
probe cpu-eval env CUDA_VISIBLE_DEVICES= "$python" scripts/evaluate.py \
    --motion-file "$motion" --expected-clips 1 --device cpu --seed 0 \
    --checkpoint "$actor" --runner-config "$runner_cfg" --out-dir "$out/cpu-evaluation"
nvidia-smi --query-gpu=name,utilization.gpu,memory.free --format=csv,noheader
date -u '+end_utc=%Y-%m-%dT%H:%M:%SZ'
