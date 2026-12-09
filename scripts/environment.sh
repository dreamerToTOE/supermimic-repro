#!/usr/bin/env bash
# Source this file with bash before uv or an R0 run.
R0_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export R0_ROOT
export UV_CACHE_DIR="$R0_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$R0_ROOT/.cache/python"
export TORCHINDUCTOR_CACHE_DIR="$R0_ROOT/.cache/torchinductor"
export TRITON_CACHE_DIR="$R0_ROOT/.cache/triton"
export WARP_CACHE_PATH="$R0_ROOT/.cache/warp"
export CUDA_CACHE_PATH="$R0_ROOT/.cache/cuda"
export WANDB_CACHE_DIR="$R0_ROOT/.cache/wandb"
export WANDB_CONFIG_DIR="$R0_ROOT/.cache/wandb-config"
export WANDB_DATA_DIR="$R0_ROOT/.cache/wandb-data"
mkdir -p "$R0_ROOT/evidence/setup" "$R0_ROOT/runs" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"
